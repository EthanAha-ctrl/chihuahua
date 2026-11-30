#!/usr/bin/env python3
"""Whole-body beam FEM of one MuJoCo snapshot, solved as a static load case.

b writes a snapshot per selected instant of an episode: node positions and accelerations,
ground forces and joint torques (`src.components.b_mujoco_sim.fem_snapshot`). This module
turns one snapshot into an OpenCourant deck:

- the rod graph is placed in the snapshot's pose;
- the ground forces act on the nodes that take them;
- every mass carries its inertial load, mass times (gravity minus its own acceleration),
  so the load set is the D'Alembert equilibrium of that instant;
- joint torques are not applied. The rod graph is rigid at its joints, so the loads above
  already put the transmitted joint torque into the joint sections; the snapshot's joint
  torques are only compared against that, as a check of the whole mapping;
- one trunk node is clamped. With a balanced load set its reaction is zero; what it does
  carry is the imbalance of the mapping and is reported.

The loads are ramped up, held, and damped by dynamic relaxation; results are read
from the final, settled state.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import yaml

from src.components.z_common.dog_description import DEFAULT_DESCRIPTION_PATH, load_dog_description
from src.components.z_common import mass_model as basic_motion
from src.components.c_fem import opencourant_deck as beam_deck
from src.components.c_fem import opencourant_plot as plot
from src.components.c_fem import opencourant_results as results
from src.components.c_fem import opencourant_solver as solver
from src.components.z_common import rod_geometry
from src.components.z_common.structure_geometry import STEP_SUFFIX, Section
from src.components.c_fem import rod_model as rods

RUN_NAME = "fem_snapshot"
SNAPSHOT_SCHEMA = "chihuahua-fem-snapshot/1"
DEFAULT_OUT_ROOT = Path("artifacts/fem/snapshot")
SNAPSHOT_COPY_NAME = "snapshot.json"
GEOMETRY_COPY_NAME = "geometry"
CASE_FILE_NAME = "opencourant_snapshot_case.yaml"
LOADS_FILE_NAME = "snapshot_nodal_loads.csv"
RESULTS_FILE_NAME = "opencourant_snapshot_results.yaml"
CRITERIA = ("peak_actuator_torque", "peak_contact_force")
CLAMP_NODE = "waist_yaw"
TH_CLAMP_GROUP = "rod_clamp_reaction"
# Solver units are kg, mm, ms: force in kN, moment in kN·mm (= N·m), acceleration in mm/ms².
N_TO_SOLVER_FORCE = 1.0 / results.RADIOSS_FORCE_UNIT_TO_N
DEFAULT_ELEMENT_LENGTH_MM = 8.0
DEFAULT_RAMP_MS = 10.0
DEFAULT_DURATION_MS = 60.0
# Explicit time step as a fraction of the nodal stability limit. At 0.9 a held static state
# slowly gains energy and diverges after 60 to 150 ms; 0.67 with the damping below stayed
# settled over 300 ms on 8 mm and 16 mm meshes.
TIME_STEP_SCALE = 0.67
# Dynamic relaxation (/DYREL): velocity damping 2 * beta / period. Kinetic energy relaxation
# (/KEREL) leaves the settled state undamped and let the divergence above through.
DYREL_BETA = 1.0
DYREL_PERIOD_MS = 5.0
# Rigid links: a rod member must keep its reference length in the snapshot pose.
MEMBER_LENGTH_TOLERANCE_M = 1.0e-6
MASS_TOLERANCE_KG = 1.0e-9
# Settled when the peak fibre strain moves less than this over the last tenth of the run.
SETTLED_RELATIVE_CHANGE = 0.01


@dataclass(frozen=True)
class NodalLoad:
    """Load on one solver node: force in N and moment in N·m, world axes."""

    node: str
    force_n: np.ndarray
    moment_nm: np.ndarray


@dataclass(frozen=True)
class LoadPart:
    """One contribution to a node's load: the inertial load of a member's mass (`member`), of a
    lumped mass (`lumped`), or a ground contact (`contact`); `owner` names that member, mass or
    contact surface."""

    kind: str
    owner: str
    node: str
    force_n: np.ndarray
    moment_nm: np.ndarray


@dataclass(frozen=True)
class JointCheck:
    """A joint's transmitted torque: MuJoCo's value against the moment of the FEM load set."""

    joint: str
    mujoco_nm: float
    load_set_nm: float
    actuator_nm: float


@dataclass(frozen=True)
class MaterialStrength:
    """Strengths of the structural material from the material table, in MPa.

    `yield_mpa` is the table's yield_strength_pa (for wood: compression parallel to grain),
    `ultimate_mpa` its ultimate_strength_pa (for wood: modulus of rupture in bending),
    `shear_mpa` its shear_strength_pa (for wood: shear parallel to grain).
    """

    material: str
    yield_mpa: float
    ultimate_mpa: float
    shear_mpa: float


def material_strength(catalog: basic_motion.PhysicalCatalog) -> MaterialStrength:
    material = catalog.materials[catalog.structural_material]
    label = f"material {material.name}"
    return MaterialStrength(
        material=material.name,
        **{f"{name}_mpa": basic_motion.required_float(material.properties, f"{name}_strength_pa", label) * 1.0e-6
           for name in ("yield", "ultimate", "shear")},
    )


@dataclass(frozen=True)
class SnapshotCase:
    deck: beam_deck.BeamDeck
    sections: dict[str, Section]
    geometry_dir: Path
    strength: MaterialStrength
    snapshot: dict
    snapshot_path: Path
    load_parts: tuple[LoadPart, ...]
    loads: tuple[NodalLoad, ...]
    contact_loads: tuple[NodalLoad, ...]
    joint_checks: tuple[JointCheck, ...]
    ramp_ms: float
    duration_ms: float
    loads_csv_path: Path
    case_path: Path
    results_path: Path
    result_gif_path: Path
    result_poster_path: Path
    result_3d_gif_path: Path
    result_3d_poster_path: Path


def real20(value: float) -> str:
    return f"{value:20.12E}"


def sanitize_title(value: str, limit: int = 80) -> str:
    return beam_deck.sanitize_title(value, limit)


# -- snapshot -> rod model in the snapshot pose ------------------------------------------------


def load_snapshot(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(
            f"snapshot not found: {path}; write the jump snapshots with "
            "`uv run python -m src.components.b_mujoco_sim.fem_snapshot`"
        )
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    if snapshot.get("schema") != SNAPSHOT_SCHEMA:
        raise ValueError(f"{path}: schema {snapshot.get('schema')!r}, expected {SNAPSHOT_SCHEMA!r}")
    if snapshot["internal_contacts"]:
        pairs = ", ".join(f"{item['geom_a']}/{item['geom_b']} {item['force_n']:.3g} N"
                          for item in snapshot["internal_contacts"])
        raise ValueError(f"{path}: contacts between robot parts are not mapped to FEM loads: {pairs}")
    return snapshot


def posed_rod_model(reference: rods.RodModel, snapshot: Mapping[str, Any]) -> rods.RodModel:
    """The reference rod model with every node moved to its snapshot position."""
    nodes = snapshot["nodes"]
    names = {node.name for node in reference.nodes}
    if names != set(nodes):
        raise ValueError(f"snapshot nodes differ from the rod graph: {sorted(names ^ set(nodes))}")
    posed = [dataclasses.replace(node, xyz_m=np.array(nodes[node.name]["xyz_m"], dtype=float))
             for node in reference.nodes]
    reference_xyz = {node.name: node.xyz_m for node in reference.nodes}
    posed_xyz = {node.name: node.xyz_m for node in posed}
    for member in reference.members:
        before = float(np.linalg.norm(reference_xyz[member.node_b] - reference_xyz[member.node_a]))
        after = float(np.linalg.norm(posed_xyz[member.node_b] - posed_xyz[member.node_a]))
        if abs(after - before) > MEMBER_LENGTH_TOLERANCE_M:
            raise ValueError(f"member {member.name} is {before * 1000:.4f} mm long in the rod graph "
                             f"but {after * 1000:.4f} mm in the snapshot")
    lumped = {item["name"]: item for item in snapshot["lumped_masses"]}
    if {mass.name for mass in reference.lumped_masses} != set(lumped):
        raise ValueError("snapshot lumped masses differ from the rod graph: "
                         f"{sorted({mass.name for mass in reference.lumped_masses} ^ set(lumped))}")
    moved = []
    for mass in reference.lumped_masses:
        item = lumped[mass.name]
        if abs(item["mass_kg"] - mass.mass_kg) > MASS_TOLERANCE_KG:
            raise ValueError(f"lumped mass {mass.name}: {mass.mass_kg} kg in the rod graph, "
                             f"{item['mass_kg']} kg in the snapshot")
        moved.append(dataclasses.replace(mass, xyz_m=np.array(item["xyz_m"], dtype=float)))
    return dataclasses.replace(reference, nodes=posed, lumped_masses=moved)


# -- load set ----------------------------------------------------------------------------------


def node_proper_accelerations(deck: beam_deck.BeamDeck, snapshot: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Proper acceleration of every solver node. A mesh node inside a member moves with that
    rigid member, whose acceleration field is linear between its two end nodes."""
    rod = {name: np.array(item["proper_acceleration_m_s2"], dtype=float) for name, item in snapshot["nodes"].items()}
    result = {}
    for name in deck.node_ids:
        node_a, node_b, t = deck.node_interpolations[name]
        result[name] = (1.0 - t) * rod[node_a] + t * rod[node_b]
    return result


def build_load_parts(deck: beam_deck.BeamDeck, snapshot: Mapping[str, Any]) -> tuple[LoadPart, ...]:
    """Every contribution to the snapshot's load set.

    Masses are the rod graph's own, which are MuJoCo's: the loads do not depend on the beam
    sections chosen for the deck. A member's mass is spread evenly over its elements and
    lumped half onto each element node.
    """
    parts: list[LoadPart] = []
    acceleration = node_proper_accelerations(deck, snapshot)
    for item in deck.members:
        for node in (item.node_a_name, item.node_b_name):
            parts.append(LoadPart("member", item.member.name, node,
                                  -0.5 * item.source_mass_kg * acceleration[node], np.zeros(3)))
    lumped = {item["name"]: item for item in snapshot["lumped_masses"]}
    for mass in deck.rod_model.lumped_masses:
        item = lumped[mass.name]
        force = -mass.mass_kg * np.array(item["proper_acceleration_m_s2"], dtype=float)
        node = mass.attached_node
        # The mass sits off its node; carrying its force to the node keeps the moment.
        offset = np.array(item["xyz_m"], dtype=float) - deck.node_xyz_m[node]
        parts.append(LoadPart("lumped", mass.name, node, force, np.cross(offset, force)))
    for contact in snapshot["contacts"]:
        if contact["node"] not in deck.node_ids:
            raise ValueError(f"contact surface {contact['surface']} loads unknown node {contact['node']}")
        parts.append(LoadPart("contact", contact["surface"], contact["node"],
                              np.array(contact["force_n"], dtype=float),
                              np.array(contact["moment_about_node_nm"], dtype=float)))
    return tuple(parts)


def nodal_loads(deck: beam_deck.BeamDeck, parts: Iterable[LoadPart]) -> tuple[NodalLoad, ...]:
    """Load parts summed per solver node, one entry per node of the deck."""
    forces = {name: np.zeros(3) for name in deck.node_ids}
    moments = {name: np.zeros(3) for name in deck.node_ids}
    for part in parts:
        forces[part.node] = forces[part.node] + part.force_n
        moments[part.node] = moments[part.node] + part.moment_nm
    return tuple(NodalLoad(name, forces[name], moments[name]) for name in deck.node_ids)


def load_resultant(deck: beam_deck.BeamDeck, loads: Iterable[NodalLoad | LoadPart], about_node: str) -> tuple[np.ndarray, np.ndarray]:
    """Total force (N) and total moment about a node (N·m) of a load set."""
    origin = deck.node_xyz_m[about_node]
    force = np.zeros(3)
    moment = np.zeros(3)
    for load in loads:
        force += load.force_n
        moment += load.moment_nm + np.cross(deck.node_xyz_m[load.node] - origin, load.force_n)
    return force, moment


def build_joint_checks(deck: beam_deck.BeamDeck, snapshot: Mapping[str, Any], parts: Iterable[LoadPart]) -> tuple[JointCheck, ...]:
    """For every driven joint: the moment about its axis of all loads on its child side.

    A load part is on the child side when what it belongs to is: a member running between
    child-side nodes (the joint's own node may be one end), a lumped mass riding on a
    child-side body, or a contact on a child-side node.
    """
    parts = tuple(parts)
    member_ends = {member.name: {member.node_a, member.node_b} for member in deck.rod_model.members}
    checks = []
    for name, joint in snapshot["joints"].items():
        anchor = np.array(joint["anchor_xyz_m"], dtype=float)
        axis = np.array(joint["axis"], dtype=float)
        distal = set(joint["distal_nodes"])
        distal_lumped = set(joint["distal_lumped_masses"])
        at_anchor = {node for node, item in snapshot["nodes"].items()
                     if float(np.linalg.norm(np.array(item["xyz_m"]) - anchor)) <= MEMBER_LENGTH_TOLERANCE_M}
        moment = np.zeros(3)
        for part in parts:
            if part.kind == "member":
                ends = member_ends[part.owner]
                beyond = ends <= distal | at_anchor and bool(ends & distal)
            elif part.kind == "lumped":
                beyond = part.owner in distal_lumped
            else:
                beyond = part.node in distal
            if beyond:
                moment += part.moment_nm + np.cross(deck.node_xyz_m[part.node] - anchor, part.force_n)
        checks.append(JointCheck(
            joint=name,
            mujoco_nm=float(joint["transmitted_torque_nm"]),
            # The joint holds its child side in equilibrium against these loads.
            load_set_nm=float(-moment @ axis),
            actuator_nm=float(joint["actuator_torque_nm"]),
        ))
    return tuple(checks)


def write_loads_csv(case: SnapshotCase) -> None:
    fields = ["node", "x_mm", "y_mm", "z_mm", "force_x_n", "force_y_n", "force_z_n",
              "moment_x_nm", "moment_y_nm", "moment_z_nm", "contact"]
    contact_nodes = {part.node for part in case.load_parts if part.kind == "contact"}
    with case.loads_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for load in case.loads:
            x, y, z = case.deck.node_xyz_m[load.node] * beam_deck.RADIOSS_LENGTH_SCALE
            writer.writerow({
                "node": load.node, "x_mm": f"{x:.6f}", "y_mm": f"{y:.6f}", "z_mm": f"{z:.6f}",
                **{f"force_{axis}_n": f"{load.force_n[idx]:.9g}" for idx, axis in enumerate("xyz")},
                **{f"moment_{axis}_nm": f"{load.moment_nm[idx]:.9g}" for idx, axis in enumerate("xyz")},
                "contact": "yes" if load.node in contact_nodes else "no",
            })


# -- deck cards --------------------------------------------------------------------------------


def function_card(function_id: int, title: str, times_ms: Iterable[float], values: Iterable[float]) -> list[str]:
    lines = [f"/FUNCT/{function_id}", sanitize_title(title)]
    for time_ms, value in zip(times_ms, values):
        lines.append(f"{real20(float(time_ms))}{real20(float(value))}")
    return lines


def group_card(group_id: int, title: str, node_id: int) -> list[str]:
    return [f"/GRNOD/NODE/{group_id}", sanitize_title(title), f"{node_id:10d}"]


def cload_card(cload_id: int, title: str, function_id: int, direction: str, group_id: int, scale: float) -> list[str]:
    return [
        f"/CLOAD/{cload_id}",
        sanitize_title(title),
        f"{function_id:10d}{direction:>10}{0:10d}{0:10d}{group_id:10d}{'':10s}{real20(1.0)}{real20(scale)}",
    ]


def clamp_card(bcs_id: int, title: str, group_id: int) -> list[str]:
    # Translations and rotations all fixed, in the global frame.
    return [f"/BCS/{bcs_id}", sanitize_title(title), f"   111 111{0:10d}{group_id:10d}"]


def th_node_card(group_id: int, title: str, var_line: str, node_ids: Iterable[int]) -> list[str]:
    lines = [f"/TH/NODE/{group_id}", sanitize_title(title), var_line]
    for node_id in node_ids:
        lines.append(f"{node_id:10d}{0:10d}")
    return lines


def th_beam_card(group_id: int, title: str, var_line: str, members: Iterable[beam_deck.BeamDeckMember]) -> list[str]:
    lines = [f"/TH/BEAM/{group_id}", sanitize_title(title), var_line]
    for item in members:
        lines.append(f"{item.beam_id:10d}          {sanitize_title(results.beam_element_key(item))}")
    return lines


def append_snapshot_cards(case: SnapshotCase) -> None:
    starter = case.deck.starter_path.read_text(encoding="utf-8").splitlines()
    while starter and starter[-1] == "":
        starter.pop()
    if starter[-1] != "/END":
        raise ValueError(f"{case.deck.starter_path} does not end with /END")
    starter.pop()
    topology_note = "# Topology-only: no gravity, no fixed feet, no support reaction, no load case."
    if topology_note not in starter:
        raise ValueError(f"{case.deck.starter_path}: expected the beam deck header")
    starter[starter.index(topology_note)] = (
        f"# Static load case of MuJoCo snapshot {case.snapshot['motion']} at t = {case.snapshot['time_s']:.3f} s."
    )

    ramp_function = 1001
    group_base = 2001
    lines: list[str] = [
        "##",
        "## Snapshot load set: ground contact forces plus the inertial load of every mass,",
        "## -m * (acceleration - gravity). Joint torques are not applied; the rigid joints carry them.",
        *function_card(ramp_function, "load_ramp_then_hold",
                       (0.0, case.ramp_ms, case.duration_ms), (0.0, 1.0, 1.0)),
    ]
    node_items = sorted(case.deck.node_ids.items(), key=lambda item: item[1])
    group_ids = {name: group_base + idx for idx, (name, _node_id) in enumerate(node_items)}
    for name, node_id in node_items:
        lines.extend(group_card(group_ids[name], f"load_node_{name}", node_id))
    cload_id = 3001
    for load in case.loads:
        components = (
            *zip(("X", "Y", "Z"), load.force_n * N_TO_SOLVER_FORCE),
            *zip(("XX", "YY", "ZZ"), load.moment_nm),
        )
        for direction, value in components:
            if value == 0.0:
                continue
            lines.extend(cload_card(cload_id, f"{load.node}_{direction}", ramp_function, direction,
                                    group_ids[load.node], float(value)))
            cload_id += 1
    node_ids = [node_id for _name, node_id in node_items]
    lines.extend(
        [
            "##",
            "## One trunk node clamped; its reaction is the imbalance of the load set.",
            *clamp_card(1, f"clamp_{CLAMP_NODE}", group_ids[CLAMP_NODE]),
            "##",
            "## Time history: displacements, reactions, beam section resultants",
            *th_node_card(2, results.TH_DISP_GROUP, "D", node_ids),
            *th_node_card(3, results.TH_REAC_GROUP, "REACX     REACY     REACZ", node_ids),
            *th_beam_card(4, results.TH_BEAM_GROUP, "".join(f"{name:<10}" for name in results.BEAM_RESULTANTS).rstrip(),
                          case.deck.members),
            *th_node_card(5, TH_CLAMP_GROUP, "REACX     REACY     REACZ     REACXX    REACYY    REACZZ",
                          [case.deck.node_ids[CLAMP_NODE]]),
            "/END",
            "",
        ]
    )
    case.deck.starter_path.write_text("\n".join([*starter, *lines]), encoding="utf-8")


def write_snapshot_engine(case: SnapshotCase, anim_frames: int = 20) -> None:
    anim_dt = case.duration_ms / max(anim_frames - 1, 1)
    tfile_dt = case.duration_ms / 200.0
    lines = [
        "#RADIOSS ENGINE",
        "/VERS/2026",
        f"/RUN/{case.deck.run_name}/1/",
        beam_deck.fmt(case.duration_ms),
        "/ANIM/DT",
        f"{beam_deck.fmt(0.0)} {beam_deck.fmt(anim_dt)} {beam_deck.fmt(case.duration_ms)}",
        "/ANIM/VECT/DISP",
        "/ANIM/VECT/FREAC",
        "/H3D/NODA/VEL",
        "/H3D/DT",
        f"{beam_deck.fmt(0.0)} {beam_deck.fmt(anim_dt)}",
        "/TFILE/0",
        beam_deck.fmt(tfile_dt),
        "/PRINT/-100",
        "/MON/ON",
        "/DT/NODA/CST/0",
        f"{beam_deck.fmt(TIME_STEP_SCALE)} {beam_deck.fmt(0.0)}",
        "/DYREL",
        f"{beam_deck.fmt(DYREL_BETA)} {beam_deck.fmt(DYREL_PERIOD_MS)}",
        "",
    ]
    case.deck.engine_path.write_text("\n".join(lines), encoding="utf-8")


# -- case --------------------------------------------------------------------------------------


def case_summary(case: SnapshotCase) -> dict[str, Any]:
    snapshot = case.snapshot
    force, moment = load_resultant(case.deck, case.loads, CLAMP_NODE)
    contact_force, _contact_moment = load_resultant(case.deck, case.contact_loads, CLAMP_NODE)
    members = {member.name: member for member in case.deck.rod_model.members}
    return {
        "snapshot": {
            "file": str(case.snapshot_path),
            "motion": snapshot["motion"],
            "time_s": float(snapshot["time_s"]),
            "criteria": snapshot["criteria"],
        },
        "deck": {
            "run_name": case.deck.run_name,
            "solver_nodes": len(case.deck.node_ids),
            "beam_elements": len(case.deck.members),
            "target_element_length_mm": case.deck.target_element_length_mm,
            # Mass behind the inertial loads: the rod graph's members and lumped masses.
            "loaded_mass_kg": float(case.deck.rod_model.total_mass_kg),
            "mujoco_mass_kg": float(snapshot["total_mass_kg"]),
            "clamp_node": CLAMP_NODE,
            "material": dataclasses.asdict(case.deck.material),
            "ramp_ms": case.ramp_ms,
            "duration_ms": case.duration_ms,
        },
        "geometry": {
            # The STEP rods the sections were measured from. The mass model takes the members'
            # masses from the same solids, so loads and sections share one source.
            "source": str(case.geometry_dir),
            "structural_mass_kg": float(sum(member.mass_kg for member in members.values())),
            "members": [
                {"member": name, "outer_radius_mm": section.outer_radius_mm,
                 "inner_radius_mm": section.inner_radius_mm, "mass_kg": float(members[name].mass_kg)}
                for name, section in case.sections.items()
            ],
        },
        "loads": {
            "contact_surfaces": [
                {"surface": item["surface"], "node": item["node"],
                 "force_n": [float(v) for v in item["force_n"]],
                 "force_magnitude_n": float(np.linalg.norm(item["force_n"]))}
                for item in snapshot["contacts"]
            ],
            "contact_force_sum_n": [float(v) for v in contact_force],
            # What the clamp has to carry: zero for a perfectly balanced load set.
            "residual_force_n": [float(v) for v in force],
            "residual_force_magnitude_n": float(np.linalg.norm(force)),
            "residual_moment_about_clamp_nm": [float(v) for v in moment],
            "residual_moment_magnitude_nm": float(np.linalg.norm(moment)),
            "residual_force_over_contact_force": float(
                np.linalg.norm(force) / max(float(np.linalg.norm(contact_force)), 1.0e-12)),
        },
        "joint_torque_check": [
            {"joint": check.joint, "mujoco_transmitted_nm": check.mujoco_nm,
             "fem_load_set_nm": check.load_set_nm, "difference_nm": check.load_set_nm - check.mujoco_nm,
             "actuator_nm": check.actuator_nm}
            for check in case.joint_checks
        ],
    }


def build_snapshot_case(
    description: Any,
    catalog: basic_motion.PhysicalCatalog,
    snapshot_path: Path,
    out_dir: Path,
    run_name: str = RUN_NAME,
    target_element_length_mm: float = DEFAULT_ELEMENT_LENGTH_MM,
    ramp_ms: float = DEFAULT_RAMP_MS,
    duration_ms: float = DEFAULT_DURATION_MS,
    geometry_copy: Path | None = None,
) -> SnapshotCase:
    """One snapshot as a load case on the body description's structure geometry.

    `geometry_copy` is for reloading a written run only: it reads the sections from the STEP
    rods that run kept, which are the ones its results belong to.
    """
    if not 0.0 < ramp_ms < duration_ms:
        raise ValueError(f"need 0 < ramp ({ramp_ms} ms) < duration ({duration_ms} ms)")
    snapshot = load_snapshot(snapshot_path)
    reference = rods.build_whole_body_rod_model(
        rods.build_basic_motion_model(description, catalog, f"fem_snapshot_{snapshot['motion']}"))
    geometry_dir = description.build.structure_geometry_dir if geometry_copy is None else geometry_copy
    sections = rod_geometry.read_sections(description, geometry_dir)
    deck = beam_deck.build_beam_deck(
        posed_rod_model(reference, snapshot),
        out_dir,
        run_name,
        target_element_length_mm=target_element_length_mm,
        material=beam_deck.structural_material(catalog),
        sections=sections,
    )
    # The inertial load of every mass is applied as an explicit force, so the static solution
    # does not depend on the deck's own masses. Leaving the lumped masses out of the deck
    # raises its lowest frequencies and lets the relaxation settle sooner.
    deck = dataclasses.replace(deck, admas_node_masses_kg={})
    parts = build_load_parts(deck, snapshot)
    return SnapshotCase(
        deck=deck,
        sections=sections,
        geometry_dir=geometry_dir,
        strength=material_strength(catalog),
        snapshot=snapshot,
        snapshot_path=snapshot_path,
        load_parts=parts,
        loads=nodal_loads(deck, parts),
        contact_loads=nodal_loads(deck, (part for part in parts if part.kind == "contact")),
        joint_checks=build_joint_checks(deck, snapshot, parts),
        ramp_ms=ramp_ms,
        duration_ms=duration_ms,
        loads_csv_path=out_dir / LOADS_FILE_NAME,
        case_path=out_dir / CASE_FILE_NAME,
        results_path=out_dir / RESULTS_FILE_NAME,
        result_gif_path=out_dir / "opencourant_snapshot.gif",
        result_poster_path=out_dir / "opencourant_snapshot_poster.png",
        result_3d_gif_path=out_dir / "opencourant_snapshot_3d.gif",
        result_3d_poster_path=out_dir / "opencourant_snapshot_3d_poster.png",
    )


def write_case(case: SnapshotCase) -> None:
    beam_deck.write_starter(case.deck)
    append_snapshot_cards(case)
    write_snapshot_engine(case)
    write_loads_csv(case)
    out_dir = case.deck.starter_path.parent
    # The run directory carries its own snapshot and geometry, so results can be reloaded from it alone.
    (out_dir / SNAPSHOT_COPY_NAME).write_text(json.dumps(case.snapshot, indent=1), encoding="utf-8")
    geometry_copy = out_dir / GEOMETRY_COPY_NAME
    if case.geometry_dir.resolve() != geometry_copy.resolve():
        if geometry_copy.exists():
            shutil.rmtree(geometry_copy)
        geometry_copy.mkdir(parents=True)
        for name in case.sections:
            shutil.copy2(case.geometry_dir / f"{name}{STEP_SUFFIX}", geometry_copy / f"{name}{STEP_SUFFIX}")
    case.case_path.write_text(yaml.safe_dump(case_summary(case), sort_keys=False), encoding="utf-8")


def load_case_from_run_dir(
    run_dir: Path,
    description: Any,
    catalog: basic_motion.PhysicalCatalog,
) -> SnapshotCase:
    """Rebuild the case of a written run directory from its own snapshot, geometry and case file."""
    case_path = run_dir / CASE_FILE_NAME
    if not case_path.is_file():
        raise FileNotFoundError(
            f"{case_path} not found; write and solve a case with "
            "`uv run python -m src.components.c_fem.opencourant_snapshot --solve`"
        )
    deck = yaml.safe_load(case_path.read_text(encoding="utf-8"))["deck"]
    # The loads come from the mass model, which reads the body description's geometry. A run
    # whose kept rods differ from it was computed for another structure.
    geometry_copy = run_dir / GEOMETRY_COPY_NAME
    current = description.build.structure_geometry_dir
    changed = sorted(path.name for path in geometry_copy.glob(f"*{STEP_SUFFIX}")
                     if not (current / path.name).is_file()
                     or (current / path.name).read_bytes() != path.read_bytes())
    if changed:
        raise ValueError(f"{run_dir}: the structure geometry has changed since this run ({', '.join(changed)}); "
                         "solve the case again")
    return build_snapshot_case(
        description,
        catalog,
        run_dir / SNAPSHOT_COPY_NAME,
        run_dir,
        run_name=deck["run_name"],
        target_element_length_mm=deck["target_element_length_mm"],
        ramp_ms=deck["ramp_ms"],
        duration_ms=deck["duration_ms"],
        geometry_copy=geometry_copy,
    )




# -- results -----------------------------------------------------------------------------------


def strength_check(case: SnapshotCase, normal_mpa: Mapping[str, float], shear_mpa: Mapping[str, float]) -> dict[str, Any]:
    """Peak section stresses of the settled state against the material strengths."""
    strength = case.strength
    normal_element = max(normal_mpa, key=lambda name: abs(normal_mpa[name]))
    shear_element = max(shear_mpa, key=lambda name: shear_mpa[name])
    normal, shear = abs(normal_mpa[normal_element]), shear_mpa[shear_element]
    return {
        "material": strength.material,
        "max_normal_stress_mpa": normal,
        "max_normal_stress_element": normal_element,
        "yield_strength_mpa": strength.yield_mpa,
        "normal_stress_over_yield_strength": normal / strength.yield_mpa,
        "ultimate_strength_mpa": strength.ultimate_mpa,
        "normal_stress_over_ultimate_strength": normal / strength.ultimate_mpa,
        "max_shear_stress_mpa": shear,
        "max_shear_stress_element": shear_element,
        "shear_strength_mpa": strength.shear_mpa,
        "shear_stress_over_shear_strength": shear / strength.shear_mpa,
    }


def by_member(case: SnapshotCase, element_values: Mapping[str, float]) -> dict[str, float]:
    """Largest magnitude per rod member of a per-element quantity, largest member first."""
    values: dict[str, float] = {}
    for item in case.deck.members:
        value = abs(element_values[results.beam_element_key(item)])
        values[item.member.name] = max(values.get(item.member.name, 0.0), value)
    return dict(sorted(values.items(), key=lambda item: -item[1]))


def summarize_results(case: SnapshotCase, t01_csv: Path) -> dict[str, Any]:
    """The settled state of a solved case: stresses, displacements, clamp reaction, convergence."""
    global_history, displacements, _reactions = results.parse_displacement_history(t01_csv, case.deck.node_ids)
    resultants = results.parse_beam_resultant_history(t01_csv, case.deck)
    stresses_mpa = results.normal_stress_history(case.deck, resultants)
    shear_mpa = results.shear_stress_history(case.deck, resultants)
    youngs_mpa = case.deck.material.youngs_modulus_pa * 1.0e-6
    time_ms = global_history["time"]
    peak_strain = np.abs(np.array(list(stresses_mpa.values()))).max(axis=0) / youngs_mpa
    tail = time_ms >= 0.9 * time_ms[-1]
    settled_change = float(np.abs(peak_strain[tail] - peak_strain[-1]).max() / max(peak_strain[-1], 1.0e-30))

    final_stress = {name: float(values[-1]) for name, values in stresses_mpa.items()}
    final_shear = {name: float(values[-1]) for name, values in shear_mpa.items()}
    hottest = max(final_stress, key=lambda name: abs(final_stress[name]))

    headers, rows = results.read_t01_csv(t01_csv)
    clamp_columns = results.columns_for_node(headers, TH_CLAMP_GROUP, case.deck.node_ids[CLAMP_NODE], 6)
    # The solver's REAC history is the time integral of the reaction; its slope over the settled
    # tail is the reaction itself, in solver units (kN, kN·mm).
    clamp_history = np.array([[float(row[column]) for column in clamp_columns] for row in rows])[tail]
    clamp = (clamp_history[-1] - clamp_history[0]) / (time_ms[tail][-1] - time_ms[tail][0])
    # The clamp holds everything loaded on the other nodes; a load on the clamped node itself
    # goes straight into the support and never enters the structure.
    elsewhere = [load for load in case.loads if load.node != CLAMP_NODE]
    held_force, held_moment = load_resultant(case.deck, elsewhere, CLAMP_NODE)
    # The solver balances the structure where it has deflected to: each force keeps its direction
    # and moves with its node, so its lever arm about the clamp grows by the node's displacement.
    deflection_moment = np.zeros(3)
    for load in elsewhere:
        deflection_moment += np.cross(displacements[load.node][-1] * 1.0e-3, load.force_n)
    return {
        "settled": settled_change <= SETTLED_RELATIVE_CHANGE,
        "peak_strain_change_over_last_tenth": settled_change,
        "final_time_ms": float(time_ms[-1]),
        "kinetic_energy_over_internal_energy": float(
            global_history["KINETIC ENERGY"][-1] / max(global_history["INTERNAL ENERGY"][-1], 1.0e-30)),
        "max_displacement_mm": float(max(np.linalg.norm(values[-1]) for values in displacements.values())),
        "max_abs_outer_fiber_stress_mpa": abs(final_stress[hottest]),
        "max_abs_outer_fiber_strain": abs(final_stress[hottest]) / youngs_mpa,
        "hottest_element": hottest,
        "strength": strength_check(case, final_stress, final_shear),
        "max_abs_outer_fiber_stress_by_member_mpa": by_member(case, final_stress),
        "max_shear_stress_by_member_mpa": by_member(case, final_shear),
        "clamp_reaction": {
            "force_n": [float(v) for v in clamp[:3] * results.RADIOSS_FORCE_UNIT_TO_N],
            "moment_nm": [float(v) for v in clamp[3:]],
            # Statics: minus the resultant of the loads on the other nodes, the moment taken
            # about the clamp in the deflected shape. The snapshot-pose moment is kept beside it;
            # their difference is what the deflection does to the moment balance.
            "expected_force_n": [float(v) for v in -held_force],
            "expected_moment_nm": [float(v) for v in -(held_moment + deflection_moment)],
            "snapshot_pose_moment_nm": [float(v) for v in -held_moment],
        },
    }


def solve_case(case: SnapshotCase, opencourant_path: Path | None) -> dict[str, Any]:
    """Run OpenCourant on a written case and write its settled-state results."""
    solved = solver.solve(case.deck.starter_path.parent, case.deck.run_name, opencourant_path)
    summary = {"engine_cycles": solved.engine_cycles, **summarize_results(case, solved.result_csv)}
    case.results_path.write_text(yaml.safe_dump(summary, sort_keys=False), encoding="utf-8")
    return summary


def print_case(case: SnapshotCase) -> None:
    summary = case_summary(case)
    snapshot, deck, loads = summary["snapshot"], summary["deck"], summary["loads"]
    criteria = "; ".join(f"{item['criterion']} {item['value']:.4g} {item['unit']} at {item['where']}"
                         for item in snapshot["criteria"])
    print(f"snapshot: {snapshot['motion']} at t = {snapshot['time_s']:.3f} s ({criteria})")
    print(f"deck: {deck['solver_nodes']} nodes, {deck['beam_elements']} beam elements, "
          f"loads from {deck['loaded_mass_kg']:.4f} kg (MuJoCo {deck['mujoco_mass_kg']:.4f} kg)")
    geometry = summary["geometry"]
    print(f"geometry: {geometry['source']}, structural mass {geometry['structural_mass_kg']:.4f} kg")
    for item in loads["contact_surfaces"]:
        print(f"  ground force on {item['node']}: {item['force_magnitude_n']:.1f} N")
    print(f"load imbalance carried by the clamp at {CLAMP_NODE}: {loads['residual_force_magnitude_n']:.3g} N "
          f"({100 * loads['residual_force_over_contact_force']:.2g}% of the ground force), "
          f"{loads['residual_moment_magnitude_nm']:.3g} N·m")
    worst = max(case.joint_checks, key=lambda check: abs(check.load_set_nm - check.mujoco_nm))
    print(f"joint torque check, largest difference: {worst.joint} "
          f"MuJoCo {worst.mujoco_nm:.3f} N·m, FEM load set {worst.load_set_nm:.3f} N·m")


def print_results(summary: Mapping[str, Any]) -> None:
    strength = summary["strength"]
    print(f"OpenCourant: NORMAL TERMINATION, {summary['engine_cycles']} cycles")
    print(f"max displacement: {summary['max_displacement_mm']:.4g} mm")
    print(f"max normal stress: {strength['max_normal_stress_mpa']:.4g} MPa at {strength['max_normal_stress_element']} "
          f"= {strength['normal_stress_over_yield_strength']:.2f} of yield strength {strength['yield_strength_mpa']:.4g} MPa, "
          f"{strength['normal_stress_over_ultimate_strength']:.2f} of ultimate strength "
          f"{strength['ultimate_strength_mpa']:.4g} MPa ({strength['material']})")
    print(f"max shear stress: {strength['max_shear_stress_mpa']:.4g} MPa at {strength['max_shear_stress_element']} "
          f"= {strength['shear_stress_over_shear_strength']:.2f} of shear strength {strength['shear_strength_mpa']:.4g} MPa")
    clamp = summary["clamp_reaction"]
    print(f"clamp reaction: {np.linalg.norm(clamp['force_n']):.3g} N, {np.linalg.norm(clamp['moment_nm']):.3g} N·m "
          f"(expected {np.linalg.norm(clamp['expected_force_n']):.3g} N, "
          f"{np.linalg.norm(clamp['expected_moment_nm']):.3g} N·m; "
          f"{np.linalg.norm(clamp['snapshot_pose_moment_nm']):.3g} N·m in the undeflected pose)")
    print(f"peak strain change over the last tenth of the run: "
          f"{100 * summary['peak_strain_change_over_last_tenth']:.3g}%")


def load_inputs(args: argparse.Namespace) -> tuple[Any, basic_motion.PhysicalCatalog]:
    description = load_dog_description(args.description)
    catalog = basic_motion.load_catalog(args.materials, args.actuators, args.batteries, **description.catalog_selection())
    return description, catalog


def jump_snapshot_paths(criterion: str) -> list[Path]:
    """Simulate the jump in b and return the snapshot files of the requested criteria."""
    from src.components.b_mujoco_sim import fem_snapshot

    paths = fem_snapshot.export_jump_snapshots()
    wanted = CRITERIA if criterion == "both" else (criterion,)
    selected = [path for path in paths
                if any(item["criterion"] in wanted
                       for item in json.loads(path.read_text(encoding="utf-8"))["criteria"])]
    if not selected:
        raise RuntimeError(f"the jump produced no snapshot for {criterion}")
    return selected


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", type=Path, action="append", default=None,
                        help="Snapshot file written by b; repeatable. Default: simulate the jump and use its snapshots.")
    parser.add_argument("--criterion", choices=(*CRITERIA, "both"), default="both",
                        help="Without --snapshot: which of the jump's snapshots to analyse.")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT,
                        help="One run directory per snapshot is written below this.")
    parser.add_argument("--run-name", default=RUN_NAME)
    parser.add_argument("--description", type=Path, default=DEFAULT_DESCRIPTION_PATH)
    parser.add_argument("--materials", type=Path, default=basic_motion.DEFAULT_MATERIALS_PATH)
    parser.add_argument("--actuators", type=Path, default=basic_motion.DEFAULT_ACTUATORS_PATH)
    parser.add_argument("--batteries", type=Path, default=basic_motion.DEFAULT_BATTERIES_PATH)
    parser.add_argument("--target-element-length-mm", type=float, default=DEFAULT_ELEMENT_LENGTH_MM)
    parser.add_argument("--ramp-ms", type=float, default=DEFAULT_RAMP_MS, help="Time over which the loads rise.")
    parser.add_argument("--duration-ms", type=float, default=DEFAULT_DURATION_MS, help="Solver end time.")
    parser.add_argument("--result-view", choices=("map", "3d", "both", "none"), default="map",
                        help="With --solve: render the side/top stress map, the 3D cylinder view, both, or nothing.")
    parser.add_argument("--result-frames", type=int, default=12)
    parser.add_argument("--result-duration-ms", type=int, default=120)
    solver.add_solver_arguments(parser)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    # Fail before writing anything when --solve cannot find a usable solver.
    opencourant_path = solver.opencourant_path(args.opencourant_path) if args.solve else None
    description, catalog = load_inputs(args)
    snapshot_paths = args.snapshot if args.snapshot else jump_snapshot_paths(args.criterion)
    unsettled = []
    for snapshot_path in snapshot_paths:
        out_dir = args.out_root / snapshot_path.stem
        case = build_snapshot_case(
            description,
            catalog,
            snapshot_path,
            out_dir,
            run_name=args.run_name,
            target_element_length_mm=args.target_element_length_mm,
            ramp_ms=args.ramp_ms,
            duration_ms=args.duration_ms,
        )
        write_case(case)
        print(f"== {out_dir}")
        print_case(case)
        if not args.solve:
            print("deck written; rerun with --solve to run OpenCourant")
            continue
        summary = solve_case(case, opencourant_path)
        print_results(summary)
        result_csv = out_dir / f"{args.run_name}T01.csv"
        if args.result_view in {"map", "both"}:
            plot.make_result_gif(case.deck, result_csv, case.result_gif_path, case.result_poster_path,
                                 frames=args.result_frames, duration_ms=args.result_duration_ms)
            print(f"result poster: {case.result_poster_path}")
        if args.result_view in {"3d", "both"}:
            plot.make_result_3d_gif(case.deck, result_csv, case.result_3d_gif_path, case.result_3d_poster_path,
                                    frames=args.result_frames, duration_ms=args.result_duration_ms)
            print(f"result 3d poster: {case.result_3d_poster_path}")
        if not summary["settled"]:
            unsettled.append(out_dir)
    if unsettled:
        raise RuntimeError(
            "the static solution has not settled (peak strain still moving more than "
            f"{100 * SETTLED_RELATIVE_CHANGE:g}% over the last tenth of the run) in: "
            f"{', '.join(str(path) for path in unsettled)}; rerun with a larger --duration-ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
