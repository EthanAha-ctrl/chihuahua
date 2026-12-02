#!/usr/bin/env python3
"""MuJoCo/contact first-light export and load feedback.

This stage creates a MuJoCo-ready rough model from the existing Basic motion/2/3
scaffolds and writes a contact/support load table that can be fed back into
future FEM load-case generation. The default path is intentionally light:
it does not require the Python ``mujoco`` package. If ``--run-mujoco`` is used
and the package is installed, a short smoke simulation is attempted.
"""

from __future__ import annotations

import argparse
import csv
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import yaml

from src.components.z_common.dog_description import DEFAULT_DESCRIPTION_PATH, DogDescription, load_dog_description
from src.components.z_common.endpoint_geometry import LEG_ORDER
from src.components.z_common import mass_model as basic_motion
from src.components.z_common.knee_spring import FIELDS as KNEE_SPRING_FIELDS, KneeSpring, knee_bend_rad
from src.components.z_common import rod_graph as rods
from src.components.a_basic_motion import ik_control as ik
DEFAULT_OUT_DIR = Path("artifacts/mujoco/mujoco_contact")
GRAVITY_M_S2 = 9.80665
DEFAULT_FOOT_FRICTION = 0.90
DEFAULT_FOOT_RADIUS_M = 0.012
# Joint position hold: torque = kp * (target - q) - kd * qdot, clipped to each actuator's force range.
# Chosen by sweep on the default stand model: stiffer gains (kp >= 40) chatter against the torque limits.
DEFAULT_HOLD_KP_NM_PER_RAD = 40.0
DEFAULT_HOLD_KD_NM_S_PER_RAD = 0.4
STATIC_RESIDUAL_FRACTION = 0.01


@dataclass(frozen=True)
class MujocoJointSpec:
    name: str
    joint_type: str
    position_m: np.ndarray
    axis: np.ndarray
    min_deg: float
    max_deg: float
    continuous_torque_nm: float
    max_torque_nm: float
    max_speed_rad_s: float


@dataclass(frozen=True)
class MujocoHingeExport:
    name: str
    driver_name: str
    coefficient: float
    axis: np.ndarray
    min_deg: float
    max_deg: float


@dataclass(frozen=True)
class ContactLoadRow:
    frame_index: int
    time_s: float
    primitive: str
    leg: str
    support_state: str
    foot_position_m: np.ndarray
    normal_force_n: float
    tangential_force_n: float
    friction_coeff: float
    friction_utilization: float
    static_solvable: bool
    support_polygon_margin_m: float
    equilibrium_residual_n: float


@dataclass(frozen=True)
class MujocoSmokeResult:
    attempted: bool
    mujoco_available: bool
    completed: bool
    steps: int = 0
    final_time_s: float = 0.0
    max_contacts: int = 0
    min_root_z_m: float | None = None
    error: str = ""


@dataclass(frozen=True)
class PositionHoldResult:
    duration_s: float
    root_height_change_m: float
    max_joint_error_rad: float
    ground_contact_geoms: tuple[str, ...]
    ground_normal_force_n: float
    weight_n: float
    rms_torque_nm: dict[str, float]
    peak_torque_nm: dict[str, float]
    knee_bend_rad: dict[str, float]
    knee_spring_torque_nm: dict[str, float]


@dataclass(frozen=True)
class MujocoContactCsvResult:
    attempted: bool
    mujoco_available: bool
    completed: bool
    steps: int = 0
    rows: int = 0
    max_contacts: int = 0
    error: str = ""


@dataclass(frozen=True)
class MujocoCase:
    primitive: str
    ik_case: ik.IkCase
    rod_model: rods.RodModel
    joint_specs: tuple[MujocoJointSpec, ...]
    contact_rows: tuple[ContactLoadRow, ...]
    out_dir: Path
    xml_path: Path
    mjcf_path: Path
    contact_csv_path: Path
    contact_proxy_csv_path: Path
    fem_feedback_csv_path: Path
    summary_path: Path
    mujoco_smoke_csv_path: Path
    contact_csv_result: MujocoContactCsvResult
    smoke_result: MujocoSmokeResult


@dataclass(frozen=True)
class MujocoGeomSpec:
    name: str
    geom_type: str
    size: str
    material: str
    pos_m: np.ndarray | None = None
    fromto_m: tuple[float, ...] | None = None
    friction: str | None = None
    contype: str = "1"
    conaffinity: str = "1"


@dataclass(frozen=True)
class MujocoBodySpec:
    name: str
    pos_m: np.ndarray
    inertial_body_name: str | None = None
    joints: tuple[MujocoHingeExport, ...] = ()
    geoms: tuple[MujocoGeomSpec, ...] = ()
    children: tuple["MujocoBodySpec", ...] = ()


@dataclass(frozen=True)
class MujocoTopologySpec:
    root_geoms: tuple[MujocoGeomSpec, ...]
    root_children: tuple[MujocoBodySpec, ...]


def fmt(value: float | None) -> str:
    if value is None:
        return ""
    if not math.isfinite(value):
        return str(value)
    return f"{value:.9g}"


def xml_float(value: float) -> str:
    return f"{value:.10g}"


def xml_vec(values: Iterable[float]) -> str:
    return " ".join(xml_float(float(value)) for value in values)


def normalized(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1.0e-12:
        return np.zeros(3)
    return np.array(vector, dtype=float) / norm


def make_joint_spec(
    description: DogDescription,
    catalog: basic_motion.PhysicalCatalog,
    name: str,
    joint_type: str,
    position_m: np.ndarray,
    axis: np.ndarray,
    current_deg: float = 0.0,
) -> MujocoJointSpec:
    spec = description.joint_ranges[joint_type]
    actuator = basic_motion.actuator_for_joint(catalog, name)
    speed = basic_motion.required_float(actuator.properties, "max_speed_rad_s", f"actuators.{actuator.name}")
    return MujocoJointSpec(
        name=name,
        joint_type=joint_type,
        position_m=np.array(position_m, dtype=float),
        axis=normalized(axis),
        min_deg=float(spec.min_deg - current_deg),
        max_deg=float(spec.max_deg - current_deg),
        continuous_torque_nm=float(actuator.continuous_torque_nm),
        max_torque_nm=float(actuator.max_torque_nm),
        max_speed_rad_s=speed,
    )


def hinge_export_from_joint(
    spec: MujocoJointSpec,
    *,
    name: str | None = None,
    axis: np.ndarray | None = None,
    coefficient: float = 1.0,
) -> MujocoHingeExport:
    low = coefficient * spec.min_deg
    high = coefficient * spec.max_deg
    return MujocoHingeExport(
        name=spec.name if name is None else name,
        driver_name=spec.name,
        coefficient=float(coefficient),
        axis=normalized(spec.axis if axis is None else axis),
        min_deg=min(low, high),
        max_deg=max(low, high),
    )


def add_hinge_joint(body: ET.Element, hinge: MujocoHingeExport) -> None:
    ET.SubElement(
        body,
        "joint",
        name=hinge.name,
        type="hinge",
        axis=xml_vec(hinge.axis),
        range=f"{xml_float(hinge.min_deg)} {xml_float(hinge.max_deg)}",
    )


def is_following_hinge(hinge: MujocoHingeExport) -> bool:
    return hinge.name != hinge.driver_name or abs(hinge.coefficient - 1.0) > 1.0e-12


def add_joint_follower_equalities(root: ET.Element, hinges: Iterable[MujocoHingeExport]) -> None:
    followers = [hinge for hinge in hinges if is_following_hinge(hinge)]
    if not followers:
        return
    equality = ensure_xml_section(root, "equality")
    for hinge in followers:
        ET.SubElement(
            equality,
            "joint",
            name=f"{hinge.name}_follows_{hinge.driver_name}",
            joint1=hinge.driver_name,
            joint2=hinge.name,
            polycoef=f"0 {xml_float(hinge.coefficient)} 0 0 0",
            solref="0.01 1",
            solimp="0.95 0.99 0.001",
        )


def build_joint_specs(
    description: DogDescription,
    catalog: basic_motion.PhysicalCatalog,
    frame: ik.TrajectoryFrame,
) -> tuple[MujocoJointSpec, ...]:
    model = frame.model
    ranges = description.joint_ranges
    specs: list[MujocoJointSpec] = [
        make_joint_spec(
            description,
            catalog,
            "waist_yaw",
            "waist_yaw",
            model.pose.yaw_joint,
            np.array([0.0, 0.0, 1.0]),
            frame.waist_yaw_deg,
        ),
        make_joint_spec(
            description,
            catalog,
            "waist_pitch",
            "waist_pitch",
            model.pose.pitch_joint,
            model.pose.front_left,
            frame.waist_pitch_deg,
        ),
    ]
    for leg_name in LEG_ORDER:
        chain = model.legs[leg_name]
        hip_ab_axis, pitch_axis = basic_motion.leg_joint_axes(model.pose, leg_name)
        angles = frame.ik_solutions[leg_name].angles_rad
        specs.extend(
            [
                make_joint_spec(
                    description,
                    catalog,
                    f"{leg_name}_hip_ab",
                    "hip_ab",
                    chain.hip,
                    hip_ab_axis,
                    math.degrees(angles["hip_ab"]),
                ),
                make_joint_spec(
                    description,
                    catalog,
                    f"{leg_name}_hip_pitch",
                    "hip_pitch",
                    chain.hip,
                    pitch_axis,
                    math.degrees(angles["hip_pitch"]),
                ),
                make_joint_spec(
                    description,
                    catalog,
                    f"{leg_name}_knee_bend",
                    "knee_bend",
                    chain.knee,
                    pitch_axis,
                    math.degrees(angles["knee_bend"]),
                ),
                make_joint_spec(
                    description,
                    catalog,
                    f"{leg_name}_toe_bend",
                    "toe_bend",
                    chain.toe_joint,
                    pitch_axis,
                    math.degrees(angles["toe_bend"]),
                ),
            ]
        )
    specs.extend(
        [
            make_joint_spec(
                description,
                catalog,
                "neck_yaw",
                "neck_yaw",
                model.head.neck_origin,
                model.pose.front_up,
                ranges["neck_yaw"].bias_deg,
            ),
            make_joint_spec(
                description,
                catalog,
                "neck_pitch",
                "neck_pitch",
                model.head.neck_origin,
                model.pose.front_left,
                ranges["neck_pitch"].bias_deg,
            ),
            make_joint_spec(
                description,
                catalog,
                "head_claw",
                "head_claw",
                model.head.hinge,
                model.pose.front_left,
                ranges["head_claw"].bias_deg,
            ),
        ]
    )
    return tuple(specs)


def solve_nonnegative_support_forces(
    com_xy: np.ndarray,
    support_points_xy: dict[str, np.ndarray],
    total_force_n: float,
) -> tuple[dict[str, float], float]:
    names = list(support_points_xy)
    if not names:
        return {}, float(total_force_n)

    active = names[:]
    solution = {name: 0.0 for name in names}
    target = np.array(
        [
            total_force_n,
            total_force_n * float(com_xy[0]),
            total_force_n * float(com_xy[1]),
        ],
        dtype=float,
    )

    while active:
        matrix = np.array(
            [
                [1.0 for _name in active],
                [float(support_points_xy[name][0]) for name in active],
                [float(support_points_xy[name][1]) for name in active],
            ],
            dtype=float,
        )
        values, *_unused = np.linalg.lstsq(matrix, target, rcond=None)
        min_index = int(np.argmin(values))
        if values[min_index] >= -1.0e-8 or len(active) == 1:
            for name, value in zip(active, values):
                solution[name] = max(0.0, float(value))
            break
        active.pop(min_index)

    full_matrix = np.array(
        [
            [1.0 for _name in names],
            [float(support_points_xy[name][0]) for name in names],
            [float(support_points_xy[name][1]) for name in names],
        ],
        dtype=float,
    )
    vector = np.array([solution[name] for name in names], dtype=float)
    residual = float(np.linalg.norm(full_matrix @ vector - target))
    return solution, residual


def contact_rows_for_frame(
    frame: ik.TrajectoryFrame,
    friction_coeff: float,
) -> tuple[ContactLoadRow, ...]:
    support_legs = set(frame.support_legs)
    total_weight = frame.model.total_mass_kg * GRAVITY_M_S2
    support_points = {
        leg: frame.ik_solutions[leg].chain.toe_endpoint[:2]
        for leg in frame.support_legs
    }
    support_forces, residual = solve_nonnegative_support_forces(frame.model.com_m[:2], support_points, total_weight)
    residual_limit = max(1.0e-6, STATIC_RESIDUAL_FRACTION * total_weight)
    static_solvable = frame.safety.support_polygon_margin_m >= 0.0 and residual <= residual_limit

    rows = []
    for leg in LEG_ORDER:
        solution = frame.ik_solutions[leg]
        normal_force = support_forces.get(leg, 0.0) if leg in support_legs else 0.0
        tangential_force = 0.0
        friction_capacity = max(friction_coeff * normal_force, 1.0e-12)
        rows.append(
            ContactLoadRow(
                frame_index=frame.frame_index,
                time_s=frame.time_s,
                primitive=frame.primitive,
                leg=leg,
                support_state="support" if leg in support_legs else "swing",
                foot_position_m=np.array(solution.chain.toe_endpoint, dtype=float),
                normal_force_n=float(normal_force),
                tangential_force_n=tangential_force,
                friction_coeff=friction_coeff,
                friction_utilization=abs(tangential_force) / friction_capacity,
                static_solvable=static_solvable,
                support_polygon_margin_m=frame.safety.support_polygon_margin_m,
                equilibrium_residual_n=residual,
            )
        )
    return tuple(rows)


def build_contact_rows(case: ik.IkCase, friction_coeff: float) -> tuple[ContactLoadRow, ...]:
    rows: list[ContactLoadRow] = []
    for frame in case.frames:
        rows.extend(contact_rows_for_frame(frame, friction_coeff))
    return tuple(rows)


def mass_element_body_name(element: basic_motion.MassElement) -> str:
    if element.leg is not None:
        leg = element.leg
        # Each actuator rides on the link before its joint: hip abduction in the trunk, hip
        # pitch on the abduction link, knee on the thigh, toe on the shank.
        if element.name.endswith("_hip_ab_actuator"):
            return "waist_pitch_body" if leg.startswith("front") else "robot_free_root"
        if element.name.endswith("_hip_pitch_actuator"):
            return f"{leg}_hip_ab_body"
        if element.name.endswith("_upper_link") or element.name.endswith("_knee_bend_actuator"):
            return f"{leg}_hip_pitch_body"
        if element.name.endswith("_lower_link") or element.name.endswith("_toe_bend_actuator"):
            return f"{leg}_knee_body"
        if element.name.endswith("_toe_link") or element.name.endswith("_foot_pad"):
            return f"{leg}_toe_body"
        raise ValueError(f"unmapped leg mass element: {element.name}")

    fixed_body_names = {
        "rear_body_shell": "robot_free_root",
        "front_body_shell": "waist_pitch_body",
        "waist_link_shell": "waist_yaw_body",
        "waist_yaw_actuator": "waist_yaw_body",
        "waist_pitch_actuator": "waist_pitch_body",
        "neck_yaw_actuator": "waist_pitch_body",
        "neck_link": "neck_pitch_body",
        "neck_pitch_actuator": "neck_yaw_body",
        "head_claw_actuator": "waist_pitch_body",
        "upper_claw_jaw": "head_upper_jaw_body",
        "lower_claw_jaw": "head_lower_jaw_body",
        # The hinge mounts are fixed to the neck link; head_hinge_body is a massless frame on it.
        "head_upper_hinge_mount": "neck_pitch_body",
        "head_lower_hinge_mount": "neck_pitch_body",
        # The hip cross-links are part of the trunk halves.
        "front_left_hip_cross": "waist_pitch_body",
        "front_right_hip_cross": "waist_pitch_body",
        "rear_left_hip_cross": "robot_free_root",
        "rear_right_hip_cross": "robot_free_root",
    }
    if element.name in fixed_body_names:
        return fixed_body_names[element.name]

    if element.kind in {"battery", "electronics"}:
        mount = element.notes.split(" mounted ", 1)[0]
        if mount == "rear":
            return "robot_free_root"
        if mount == "front":
            return "waist_pitch_body"
        if mount == "waist":
            return "waist_yaw_body"
        if mount == "head":
            # Fixed to the neck link, like the hinge mounts.
            return "neck_pitch_body"

    raise ValueError(f"unmapped mass element: {element.name}")


def mujoco_body_mass_assignments(model: basic_motion.MassModel) -> dict[str, tuple[basic_motion.MassElement, ...]]:
    assignments: dict[str, list[basic_motion.MassElement]] = {}
    for element in model.elements:
        assignments.setdefault(mass_element_body_name(element), []).append(element)
    return {name: tuple(elements) for name, elements in assignments.items()}


def mujoco_body_origins(model: basic_motion.MassModel) -> dict[str, np.ndarray]:
    origins = {
        "robot_free_root": np.zeros(3),
        "waist_yaw_body": model.pose.yaw_joint,
        "waist_pitch_body": model.pose.pitch_joint,
        "neck_yaw_body": model.head.neck_origin,
        "neck_pitch_body": model.head.neck_origin,
        "head_hinge_body": model.head.hinge,
        "head_upper_jaw_body": model.head.upper_hinge,
        "head_lower_jaw_body": model.head.lower_hinge,
    }
    for leg, chain in model.legs.items():
        origins[f"{leg}_hip_ab_body"] = chain.hip
        origins[f"{leg}_hip_pitch_body"] = chain.hip
        origins[f"{leg}_knee_body"] = chain.knee
        origins[f"{leg}_toe_body"] = chain.toe_joint
    return origins


def mass_element_inertial_values(
    elements: tuple[basic_motion.MassElement, ...],
    body_origin_m: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray]:
    if not elements:
        raise ValueError("cannot create a MuJoCo inertial from an empty mass element set")

    total_mass = sum(element.mass_kg for element in elements)
    if total_mass <= 0.0:
        raise ValueError("MuJoCo inertial mass must be positive")

    origin = np.array(body_origin_m, dtype=float)
    local_com = sum(
        (element.mass_kg * (element.com_m - origin) for element in elements),
        start=np.zeros(3),
    ) / total_mass

    inertia = np.zeros((3, 3), dtype=float)
    for element in elements:
        r = element.com_m - origin - local_com
        inertia += element.mass_kg * (float(np.dot(r, r)) * np.eye(3) - np.outer(r, r))
        if element.inertia_kg_m2 is not None:
            # A structural part's own inertia, from its solid; the body frame is world-aligned here.
            inertia += element.inertia_kg_m2
    # Point masses in one plane give Iyy == Ixx + Izz exactly, and one on a line gives a zero
    # axis; rounding in the XML then violates MuJoCo's A + B >= C check. Each element has
    # finite extent, so a 1 mm radius of gyration is added on every axis.
    floor = max(total_mass * 1.0e-6, 1.0e-9)
    return local_com, float(total_mass), np.diag(inertia) + floor


def add_mass_element_inertial(
    body: ET.Element,
    elements: tuple[basic_motion.MassElement, ...],
    body_origin_m: np.ndarray,
) -> None:
    local_com, total_mass, inertia_diag = mass_element_inertial_values(elements, body_origin_m)
    ET.SubElement(
        body,
        "inertial",
        pos=xml_vec(local_com),
        mass=xml_float(total_mass),
        diaginertia=xml_vec(inertia_diag),
    )


def add_body_inertial(
    body: ET.Element,
    body_name: str,
    mass_assignments: dict[str, tuple[basic_motion.MassElement, ...]] | None,
    body_origins: dict[str, np.ndarray] | None,
) -> None:
    if mass_assignments is None or body_origins is None:
        ET.SubElement(body, "inertial", pos="0 0 0", mass="1e-5", diaginertia="1e-8 1e-8 1e-8")
        return
    add_mass_element_inertial(body, mass_assignments.get(body_name, ()), body_origins[body_name])


def geom_xml_attributes(spec: MujocoGeomSpec) -> dict[str, str]:
    attrs = {
        "name": spec.name,
        "type": spec.geom_type,
        "size": spec.size,
        "material": spec.material,
        "contype": spec.contype,
        "conaffinity": spec.conaffinity,
    }
    if spec.pos_m is not None:
        attrs["pos"] = xml_vec(spec.pos_m)
    if spec.fromto_m is not None:
        attrs["fromto"] = xml_vec(spec.fromto_m)
    if spec.friction is not None:
        attrs["friction"] = spec.friction
    return attrs


def emit_mujoco_geom_specs(parent: ET.Element, specs: tuple[MujocoGeomSpec, ...]) -> None:
    for spec in specs:
        ET.SubElement(parent, "geom", **geom_xml_attributes(spec))


def emit_mujoco_body_spec(
    parent: ET.Element,
    spec: MujocoBodySpec,
    mass_assignments: dict[str, tuple[basic_motion.MassElement, ...]] | None,
    body_origins: dict[str, np.ndarray] | None,
) -> tuple[MujocoHingeExport, ...]:
    body = ET.SubElement(parent, "body", name=spec.name, pos=xml_vec(spec.pos_m))
    if spec.inertial_body_name is not None:
        add_body_inertial(body, spec.inertial_body_name, mass_assignments, body_origins)

    hinges: list[MujocoHingeExport] = []
    for hinge in spec.joints:
        add_hinge_joint(body, hinge)
        hinges.append(hinge)
    emit_mujoco_geom_specs(body, spec.geoms)
    for child in spec.children:
        hinges.extend(emit_mujoco_body_spec(body, child, mass_assignments, body_origins))
    return tuple(hinges)


def emit_mujoco_topology_spec(
    root_body: ET.Element,
    topology: MujocoTopologySpec,
    mass_assignments: dict[str, tuple[basic_motion.MassElement, ...]] | None,
    body_origins: dict[str, np.ndarray] | None,
) -> tuple[MujocoHingeExport, ...]:
    emit_mujoco_geom_specs(root_body, topology.root_geoms)
    hinges: list[MujocoHingeExport] = []
    for child in topology.root_children:
        hinges.extend(emit_mujoco_body_spec(root_body, child, mass_assignments, body_origins))
    return tuple(hinges)


def count_topology_bodies(topology: MujocoTopologySpec) -> int:
    def count_body(spec: MujocoBodySpec) -> int:
        return 1 + sum(count_body(child) for child in spec.children)

    return sum(count_body(child) for child in topology.root_children)


def add_mujoco_assets(root: ET.Element) -> None:
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "material", name="structure", rgba="0.58 0.63 0.70 1")
    ET.SubElement(asset, "material", name="foot", rgba="0.95 0.45 0.14 1")
    ET.SubElement(asset, "material", name="payload", rgba="0.98 0.72 0.18 1")
    ET.SubElement(asset, "material", name="actuator_envelope", rgba="0.20 0.62 0.95 0.55")
    ET.SubElement(asset, "material", name="payload_envelope", rgba="0.98 0.72 0.18 0.60")
    ET.SubElement(asset, "material", name="joint_stub", rgba="0.95 0.33 0.45 1")
    ET.SubElement(asset, "material", name="ground", rgba="0.22 0.24 0.27 1")


def add_default(root: ET.Element, friction_coeff: float) -> None:
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "joint", damping="0.025", armature="0.0005", limited="true")
    ET.SubElement(
        default,
        "geom",
        density="0",
        friction=f"{friction_coeff:.6g} 0.02 0.001",
        condim="3",
        # Contact time constant 5 ms (the step is 2 ms). With MuJoCo's default 20 ms a standing
        # foot sinks several millimetres into the ground, enough for the toe link to touch too.
        solref="0.005 1",
        solimp="0.9 0.95 0.001",
    )
    ET.SubElement(default, "motor", ctrllimited="true")


def rod_geom_specs_for_members(
    rod_model: rods.RodModel,
    include_member: Any,
    origin_m: np.ndarray | None = None,
) -> tuple[MujocoGeomSpec, ...]:
    origin = np.zeros(3) if origin_m is None else np.array(origin_m, dtype=float)
    node_positions = {node.name: node.xyz_m for node in rod_model.nodes}
    specs: list[MujocoGeomSpec] = []
    for member in rod_model.members:
        if not include_member(member):
            continue
        a = node_positions[member.node_a] - origin
        b = node_positions[member.node_b] - origin
        radius = max(0.0025, float(member.nominal_radius_m))
        specs.append(
            MujocoGeomSpec(
                name=member.name,
                geom_type="capsule",
                fromto_m=tuple(float(value) for value in (*a, *b)),
                size=xml_float(radius),
                material="structure",
                contype="1",
                conaffinity="1",
            )
        )
    return tuple(specs)


def leg_chain_body_specs(
    model: basic_motion.MassModel,
    joint_specs: tuple[MujocoJointSpec, ...],
    foot_radius_m: float,
    friction_coeff: float,
    show_auxiliary_geoms: bool,
    add_contact_feet: bool,
    leg_names: Iterable[str] = LEG_ORDER,
    origin_m: np.ndarray | None = None,
) -> tuple[MujocoBodySpec, ...]:
    specs_by_name = {spec.name: spec for spec in joint_specs}
    origin = np.zeros(3) if origin_m is None else np.array(origin_m, dtype=float)
    body_specs: list[MujocoBodySpec] = []

    for leg in leg_names:
        chain = model.legs[leg]
        upper_vec = chain.knee - chain.hip
        lower_vec = chain.toe_joint - chain.knee
        toe_vec = chain.toe_endpoint - chain.toe_joint

        # Joint axes come from the same definition the leg kinematics use, so a positive MuJoCo
        # joint angle means the same thing as a positive joint command.
        hip_ab_hinge = hinge_export_from_joint(specs_by_name[f"{leg}_hip_ab"])
        hip_pitch_hinge = hinge_export_from_joint(specs_by_name[f"{leg}_hip_pitch"])
        knee_hinge = hinge_export_from_joint(specs_by_name[f"{leg}_knee_bend"])
        toe_hinge = hinge_export_from_joint(specs_by_name[f"{leg}_toe_bend"])

        hip_ab_geoms: tuple[MujocoGeomSpec, ...] = ()
        if show_auxiliary_geoms:
            hip_ab_geoms = (
                MujocoGeomSpec(
                    name=f"{leg}_hip_ab_marker",
                    geom_type="sphere",
                    pos_m=np.zeros(3),
                    size="0.006",
                    material="joint_stub",
                    contype="0",
                    conaffinity="0",
                ),
            )

        hip_pitch_geoms = (
            MujocoGeomSpec(
                name=f"{leg}_upper_link_live",
                geom_type="capsule",
                fromto_m=tuple(float(value) for value in (0.0, 0.0, 0.0, *upper_vec)),
                size="0.006",
                material="structure",
                contype="1",
                conaffinity="1",
            ),
        )

        knee_geoms = [
            MujocoGeomSpec(
                name=f"{leg}_lower_link_live",
                geom_type="capsule",
                fromto_m=tuple(float(value) for value in (0.0, 0.0, 0.0, *lower_vec)),
                size="0.0055",
                material="structure",
                contype="1",
                conaffinity="1",
            )
        ]
        if show_auxiliary_geoms:
            knee_geoms.insert(
                0,
                MujocoGeomSpec(
                    name=f"{leg}_knee_marker",
                    geom_type="sphere",
                    pos_m=np.zeros(3),
                    size="0.006",
                    material="joint_stub",
                    contype="0",
                    conaffinity="0",
                ),
            )

        toe_geoms = [
            MujocoGeomSpec(
                name=f"{leg}_toe_link_live",
                geom_type="capsule",
                fromto_m=tuple(float(value) for value in (0.0, 0.0, 0.0, *toe_vec)),
                size="0.0045",
                material="structure",
                contype="1",
                conaffinity="1",
            )
        ]
        if show_auxiliary_geoms:
            toe_geoms.insert(
                0,
                MujocoGeomSpec(
                    name=f"{leg}_toe_joint_marker",
                    geom_type="sphere",
                    pos_m=np.zeros(3),
                    size="0.0055",
                    material="joint_stub",
                    contype="0",
                    conaffinity="0",
                ),
            )
        if add_contact_feet:
            toe_geoms.append(
                MujocoGeomSpec(
                    name=f"{leg}_foot_contact",
                    geom_type="sphere",
                    pos_m=np.array(toe_vec, dtype=float),
                    size=xml_float(foot_radius_m),
                    material="foot",
                    friction=f"{friction_coeff:.6g} 0.02 0.001",
                    contype="1",
                    conaffinity="1",
                )
            )

        body_specs.append(
            MujocoBodySpec(
                name=f"{leg}_hip_ab_body",
                pos_m=np.array(chain.hip - origin, dtype=float),
                inertial_body_name=f"{leg}_hip_ab_body",
                joints=(hip_ab_hinge,),
                geoms=hip_ab_geoms,
                children=(
                    MujocoBodySpec(
                        name=f"{leg}_hip_pitch_body",
                        pos_m=np.zeros(3),
                        inertial_body_name=f"{leg}_hip_pitch_body",
                        joints=(hip_pitch_hinge,),
                        geoms=hip_pitch_geoms,
                        children=(
                            MujocoBodySpec(
                                name=f"{leg}_knee_body",
                                pos_m=np.array(upper_vec, dtype=float),
                                inertial_body_name=f"{leg}_knee_body",
                                joints=(knee_hinge,),
                                geoms=tuple(knee_geoms),
                                children=(
                                    MujocoBodySpec(
                                        name=f"{leg}_toe_body",
                                        pos_m=np.array(lower_vec, dtype=float),
                                        inertial_body_name=f"{leg}_toe_body",
                                        joints=(toe_hinge,),
                                        geoms=tuple(toe_geoms),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            )
        )

    return tuple(body_specs)


def head_chain_body_specs(
    model: basic_motion.MassModel,
    joint_specs: tuple[MujocoJointSpec, ...],
    origin_m: np.ndarray | None = None,
) -> tuple[MujocoBodySpec, ...]:
    specs_by_name = {spec.name: spec for spec in joint_specs}
    required = {"neck_yaw", "neck_pitch", "head_claw"}
    if not required.issubset(specs_by_name):
        return ()
    origin = np.zeros(3) if origin_m is None else np.array(origin_m, dtype=float)

    head = model.head
    pose = model.pose
    neck_vec = head.hinge - head.neck_origin
    upper_mount = head.upper_hinge - head.hinge
    lower_mount = head.lower_hinge - head.hinge
    upper_jaw = head.upper_tip - head.upper_hinge
    lower_jaw = head.lower_tip - head.lower_hinge

    neck_yaw_hinge = hinge_export_from_joint(specs_by_name["neck_yaw"], axis=pose.front_up)
    neck_pitch_hinge = hinge_export_from_joint(specs_by_name["neck_pitch"], axis=pose.front_left)
    claw_axis = -pose.front_left
    head_claw_driver = hinge_export_from_joint(specs_by_name["head_claw"], axis=claw_axis)
    lower_claw_follower = hinge_export_from_joint(
        specs_by_name["head_claw"],
        name="head_claw_lower",
        axis=claw_axis,
        coefficient=-1.0,
    )

    return (
        MujocoBodySpec(
            name="neck_yaw_body",
            pos_m=np.array(head.neck_origin - origin, dtype=float),
            inertial_body_name="neck_yaw_body",
            joints=(neck_yaw_hinge,),
            children=(
                MujocoBodySpec(
                    name="neck_pitch_body",
                    pos_m=np.zeros(3),
                    inertial_body_name="neck_pitch_body",
                    joints=(neck_pitch_hinge,),
                    geoms=(
                        MujocoGeomSpec(
                            name="head_neck_live",
                            geom_type="capsule",
                            fromto_m=tuple(float(value) for value in (0.0, 0.0, 0.0, *neck_vec)),
                            size="0.0045",
                            material="structure",
                            contype="1",
                            conaffinity="1",
                        ),
                    ),
                    children=(
                        MujocoBodySpec(
                            name="head_hinge_body",
                            pos_m=np.array(neck_vec, dtype=float),
                            # Fixed to the neck and carries no mass element: the claw actuator
                            # is in the front trunk (tendon drive).
                            inertial_body_name=None,
                            geoms=(
                                MujocoGeomSpec(
                                    name="head_upper_hinge_mount_live",
                                    geom_type="capsule",
                                    fromto_m=tuple(float(value) for value in (0.0, 0.0, 0.0, *upper_mount)),
                                    size="0.003",
                                    material="structure",
                                    contype="1",
                                    conaffinity="1",
                                ),
                                MujocoGeomSpec(
                                    name="head_lower_hinge_mount_live",
                                    geom_type="capsule",
                                    fromto_m=tuple(float(value) for value in (0.0, 0.0, 0.0, *lower_mount)),
                                    size="0.003",
                                    material="structure",
                                    contype="1",
                                    conaffinity="1",
                                ),
                            ),
                            children=(
                                MujocoBodySpec(
                                    name="head_upper_jaw_body",
                                    pos_m=np.array(upper_mount, dtype=float),
                                    inertial_body_name="head_upper_jaw_body",
                                    joints=(head_claw_driver,),
                                    geoms=(
                                        MujocoGeomSpec(
                                            name="head_upper_jaw_live",
                                            geom_type="capsule",
                                            fromto_m=tuple(float(value) for value in (0.0, 0.0, 0.0, *upper_jaw)),
                                            size="0.004",
                                            material="structure",
                                            contype="1",
                                            conaffinity="1",
                                        ),
                                    ),
                                ),
                                MujocoBodySpec(
                                    name="head_lower_jaw_body",
                                    pos_m=np.array(lower_mount, dtype=float),
                                    inertial_body_name="head_lower_jaw_body",
                                    joints=(lower_claw_follower,),
                                    geoms=(
                                        MujocoGeomSpec(
                                            name="head_lower_jaw_live",
                                            geom_type="capsule",
                                            fromto_m=tuple(float(value) for value in (0.0, 0.0, 0.0, *lower_jaw)),
                                            size="0.004",
                                            material="structure",
                                            contype="1",
                                            conaffinity="1",
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )


def ensure_xml_section(root: ET.Element, section_name: str) -> ET.Element:
    section = root.find(f"./{section_name}")
    if section is None:
        section = ET.SubElement(root, section_name)
    return section


def viewer_safe_topology_spec(
    case: MujocoCase,
    model: basic_motion.MassModel,
    joint_specs: tuple[MujocoJointSpec, ...],
    foot_radius_m: float,
    friction_coeff: float,
) -> MujocoTopologySpec:
    specs_by_name = {spec.name: spec for spec in joint_specs}

    pose = model.pose
    yaw_origin = pose.yaw_joint
    pitch_origin = pose.pitch_joint
    rear_root_geoms = rod_geom_specs_for_members(
        case.rod_model,
        lambda member: member.name == "rear_body_spine" or member.name.startswith("rear_") and member.group == "hip_cross",
    )

    rear_leg_specs = leg_chain_body_specs(
            model,
            joint_specs,
            foot_radius_m,
            friction_coeff,
            show_auxiliary_geoms=False,
            add_contact_feet=True,
            leg_names=("rear_left", "rear_right"),
    )

    waist_yaw_hinge = hinge_export_from_joint(specs_by_name["waist_yaw"])
    waist_pitch_hinge = hinge_export_from_joint(specs_by_name["waist_pitch"])
    waist_yaw_geoms = rod_geom_specs_for_members(
        case.rod_model,
        lambda member: member.name == "waist_yaw_pitch",
        origin_m=yaw_origin,
    )
    waist_pitch_geoms = rod_geom_specs_for_members(
        case.rod_model,
        lambda member: member.name == "front_body_spine" or member.name.startswith("front_") and member.group == "hip_cross",
        origin_m=pitch_origin,
    )
    front_leg_specs = leg_chain_body_specs(
            model,
            joint_specs,
            foot_radius_m,
            friction_coeff,
            show_auxiliary_geoms=False,
            add_contact_feet=True,
            leg_names=("front_left", "front_right"),
            origin_m=pitch_origin,
    )
    head_specs = head_chain_body_specs(model, joint_specs, origin_m=pitch_origin)

    waist_pitch_spec = MujocoBodySpec(
        name="waist_pitch_body",
        pos_m=np.array(pitch_origin - yaw_origin, dtype=float),
        inertial_body_name="waist_pitch_body",
        joints=(waist_pitch_hinge,),
        geoms=waist_pitch_geoms,
        children=(*front_leg_specs, *head_specs),
    )
    waist_yaw_spec = MujocoBodySpec(
        name="waist_yaw_body",
        pos_m=np.array(yaw_origin, dtype=float),
        inertial_body_name="waist_yaw_body",
        joints=(waist_yaw_hinge,),
        geoms=waist_yaw_geoms,
        children=(waist_pitch_spec,),
    )
    return MujocoTopologySpec(
        root_geoms=rear_root_geoms,
        root_children=(*rear_leg_specs, waist_yaw_spec),
    )


def add_viewer_safe_articulated_body_tree(
    root_body: ET.Element,
    case: MujocoCase,
    model: basic_motion.MassModel,
    joint_specs: tuple[MujocoJointSpec, ...],
    foot_radius_m: float,
    friction_coeff: float,
    mass_assignments: dict[str, tuple[basic_motion.MassElement, ...]],
    body_origins: dict[str, np.ndarray],
) -> tuple[MujocoHingeExport, ...]:
    topology = viewer_safe_topology_spec(case, model, joint_specs, foot_radius_m, friction_coeff)
    return emit_mujoco_topology_spec(root_body, topology, mass_assignments, body_origins)


def viewer_exported_joint_specs(joint_specs: tuple[MujocoJointSpec, ...]) -> tuple[MujocoJointSpec, ...]:
    return joint_specs


def exported_joint_specs(case: MujocoCase) -> tuple[MujocoJointSpec, ...]:
    return viewer_exported_joint_specs(case.joint_specs)


def mujoco_xml_tree(
    case: MujocoCase,
    description: DogDescription,
    catalog: basic_motion.PhysicalCatalog,
    friction_coeff: float,
    foot_radius_m: float,
) -> ET.ElementTree:
    first_model = case.ik_case.frames[0].model
    active_joint_specs = exported_joint_specs(case)
    model_name = "chihuahua_mujoco"
    root = ET.Element("mujoco", model=model_name)
    ET.SubElement(root, "compiler", angle="degree", coordinate="local", autolimits="true")
    # Each motor carries its actuator's no-load speed (rad/s) as user data, for the torque-speed limit.
    ET.SubElement(root, "size", nuser_actuator="1")
    ET.SubElement(root, "option", timestep="0.002", integrator="RK4", gravity=f"0 0 {-GRAVITY_M_S2:.6g}")
    add_default(root, friction_coeff)
    add_mujoco_assets(root)

    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", name="key", pos="0 -1 1.2", dir="0 1 -1", diffuse="0.8 0.8 0.8")
    ET.SubElement(
        world,
        "geom",
        name="ground",
        type="plane",
        pos=f"0 0 {-foot_radius_m:.10g}",
        size="2.0 2.0 0.02",
        material="ground",
        friction=f"{friction_coeff:.6g} 0.02 0.001",
    )
    root_body = ET.SubElement(world, "body", name="robot_free_root", pos="0 0 0")
    ET.SubElement(root_body, "freejoint", name="root_free")
    # One model only: every joint is a live hinge in a full articulated body tree, with the mass
    # model's elements distributed over the bodies that carry them.
    mass_assignments = mujoco_body_mass_assignments(first_model)
    body_origins = mujoco_body_origins(first_model)
    add_body_inertial(root_body, "robot_free_root", mass_assignments, body_origins)
    live_hinges = add_viewer_safe_articulated_body_tree(
        root_body,
        case,
        first_model,
        active_joint_specs,
        foot_radius_m,
        friction_coeff,
        mass_assignments,
        body_origins,
    )
    add_joint_follower_equalities(root, live_hinges)

    # The control of every motor is the actuator's own torque. Direct-drive joints take it as is.
    # Cable-driven joints go through a fixed tendon whose coefficient is the joint pulley radius;
    # the motor pulls the cable with tension = torque / spool radius, in either direction (loop).
    actuator = ET.SubElement(root, "actuator")
    tendon_section: ET.Element | None = None
    for spec in active_joint_specs:
        torque_range = f"{xml_float(-spec.max_torque_nm)} {xml_float(spec.max_torque_nm)}"
        joint_type = basic_motion.joint_type_for_name(spec.name)
        cable = catalog.tendons.get(joint_type)
        source = basic_motion.actuator_for_joint(catalog, spec.name)
        try:
            no_load_speed = float(source.properties["max_speed_rad_s"])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{source.name}: max_speed_rad_s is required for the torque-speed limit") from exc
        if no_load_speed <= 0.0:
            raise ValueError(f"{source.name}: max_speed_rad_s must be > 0")
        speed = xml_float(no_load_speed)
        if cable is None:
            ET.SubElement(actuator, "motor", name=f"{spec.name}_motor", joint=spec.name, gear="1",
                          ctrlrange=torque_range, forcerange=torque_range, user=speed)
            continue
        if tendon_section is None:
            tendon_section = ET.SubElement(root, "tendon")
        fixed = ET.SubElement(tendon_section, "fixed", name=f"{spec.name}_cable")
        ET.SubElement(fixed, "joint", joint=spec.name, coef=xml_float(cable.joint_pulley_radius_m))
        # MuJoCo's actuator force is the motor output before the gear, i.e. the actuator torque;
        # the gear (1 / spool radius) turns it into cable tension.
        ET.SubElement(actuator, "motor", name=f"{spec.name}_motor", tendon=f"{spec.name}_cable",
                      gear=xml_float(1.0 / cable.spool_radius_m), ctrlrange=torque_range,
                      forcerange=torque_range, user=speed)

    ET.SubElement(root, "sensor")
    # Parallel knee springs: parameters travel with the model; the torque itself is a nonlinear
    # function of knee bend (elliptical cam) and is applied by KneeSpringField during simulation.
    custom = ET.SubElement(root, "custom")
    for side in ("front", "rear"):
        values = description.build.knee_springs[side]
        ET.SubElement(custom, "numeric", name=f"knee_spring_{side}",
                      data=" ".join(xml_float(float(values[name])) for name in KNEE_SPRING_FIELDS))
    add_actuator_envelope_geoms(world, first_model, catalog, body_origins)
    add_colocated_joint_contact_excludes(root, world)
    return ET.ElementTree(root)


def actuator_envelopes(
    model: basic_motion.MassModel,
    catalog: basic_motion.PhysicalCatalog,
) -> tuple[tuple[basic_motion.ActuatorPlacement, str], ...]:
    """Each actuator's placement (from the mass model's rule) with the MuJoCo body that carries it."""
    elements = {element.name: element for element in model.elements}
    placements = basic_motion.actuator_placements(catalog, model.pose, model.legs, model.head)
    result = []
    for joint, placement in placements.items():
        element = elements.get(f"{joint}_actuator")
        if element is None:
            raise ValueError(f"mass model has no element for actuator {joint}")
        result.append((placement, mass_element_body_name(element)))
    return tuple(result)


def add_actuator_envelope_geoms(
    world: ET.Element,
    model: basic_motion.MassModel,
    catalog: basic_motion.PhysicalCatalog,
    body_origins: Mapping[str, np.ndarray],
) -> None:
    """Draw the actuator envelopes. They are visual only: no contact, no mass."""
    bodies = {body.get("name"): body for body in world.iter("body")}
    for envelope, body_name in actuator_envelopes(model, catalog):
        if body_name not in bodies or body_name not in body_origins:
            raise ValueError(f"actuator envelope {envelope.joint}: body {body_name!r} is not in the model")
        local = envelope.center_m - np.array(body_origins[body_name], dtype=float)
        common = dict(name=f"{envelope.joint}_envelope", material="actuator_envelope",
                      contype="0", conaffinity="0", group="2", mass="0")
        if envelope.shape == "cylinder":
            half = envelope.long_axis * (0.5 * envelope.size_m[1])
            ET.SubElement(bodies[body_name], "geom", type="cylinder",
                          fromto=xml_vec([*(local - half), *(local + half)]),
                          size=xml_float(0.5 * envelope.size_m[0]), **common)
        else:
            side = normalized(envelope.side_axis - envelope.long_axis * float(envelope.side_axis @ envelope.long_axis))
            ET.SubElement(bodies[body_name], "geom", type="box", pos=xml_vec(local),
                          xyaxes=xml_vec([*envelope.long_axis, *side]),
                          size=xml_vec([0.5 * value for value in envelope.size_m]), **common)
    add_payload_envelope_geoms(bodies, model, catalog, body_origins)


def payload_envelopes(
    model: basic_motion.MassModel,
    catalog: basic_motion.PhysicalCatalog,
) -> tuple[tuple[str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...]:
    """Battery and electronics that have dimensions in their lists, as boxes.

    Each entry: name, body, centre (world), size (x, y, z in the mount frame), and the mount
    frame's forward and left axes. The centre is the mass element's position, so the box sits
    where its mass is. Items without all three dimensions have no envelope.
    """
    pose = model.pose
    waist_forward = normalized(pose.pitch_joint - pose.yaw_joint)
    frames = {
        "robot_free_root": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
        "waist_pitch_body": (pose.front_forward, pose.front_left),
        "waist_yaw_body": (waist_forward, normalized(np.cross(np.array([0.0, 0.0, 1.0]), waist_forward))),
    }
    head_basis = basic_motion.head_frame(model.head)
    frames["neck_pitch_body"] = (head_basis[:, 0], head_basis[:, 1])
    elements = {element.name: element for element in model.elements}
    sources = [(f"battery_{battery.slot}", f"battery_{battery.slot}", battery.properties)
               for battery in catalog.batteries]
    sources += [(item.name, f"electronics_{item.name}", item.properties) for item in catalog.electronics]
    result = []
    for name, element_name, properties in sources:
        raw = [str(properties.get(f"dimensions_m.{axis}", "")).strip() for axis in "xyz"]
        if any(value in {"", "—", "-"} for value in raw):
            continue
        try:
            size = np.array([float(value) for value in raw])
        except ValueError as exc:
            raise ValueError(f"{name}: dimensions_m {raw!r} are not numeric") from exc
        if (size <= 0.0).any():
            raise ValueError(f"{name}: dimensions_m must be > 0")
        element = elements.get(element_name)
        if element is None:
            raise ValueError(f"mass model has no element {element_name}")
        body = mass_element_body_name(element)
        forward, left = frames[body]
        result.append((name, body, np.array(element.com_m, dtype=float), size, forward, left))
    return tuple(result)


def add_payload_envelope_geoms(
    bodies: Mapping[str, ET.Element],
    model: basic_motion.MassModel,
    catalog: basic_motion.PhysicalCatalog,
    body_origins: Mapping[str, np.ndarray],
) -> None:
    """Draw the battery and the boards. Like the actuator envelopes: no contact, no mass, but
    part of the interference checks."""
    for name, body, centre, size, forward, left in payload_envelopes(model, catalog):
        if body not in bodies or body not in body_origins:
            raise ValueError(f"payload envelope {name}: body {body!r} is not in the model")
        ET.SubElement(
            bodies[body], "geom", type="box", name=f"{name}_envelope", material="payload_envelope",
            pos=xml_vec(centre - np.array(body_origins[body], dtype=float)),
            xyaxes=xml_vec([*forward, *left]), size=xml_vec(0.5 * size),
            contype="0", conaffinity="0", group="2", mass="0",
        )


def add_colocated_joint_contact_excludes(root: ET.Element, world: ET.Element) -> None:
    """Exclude contacts between a body and its grandparent when two joints share one point.

    MuJoCo already ignores parent-child contacts. Where a body sits at its parent's origin
    (hip abduction + hip pitch, neck yaw + neck pitch), its link starts inside the
    grandparent's geometry, which would otherwise produce large spurious contact forces.
    """
    pairs: list[tuple[str, str]] = []

    def visit(body: ET.Element, parent: ET.Element | None, grandparent: ET.Element | None) -> None:
        offset = [float(value) for value in body.get("pos", "0 0 0").split()]
        if parent is not None and grandparent is not None and not any(offset):
            pairs.append((grandparent.get("name", ""), body.get("name", "")))
        for child in body.findall("body"):
            visit(child, body, parent)

    for body in world.findall("body"):
        visit(body, None, None)
    if not pairs:
        return
    contact = ET.SubElement(root, "contact")
    for body1, body2 in pairs:
        ET.SubElement(contact, "exclude", body1=body1, body2=body2)


def write_mujoco_xml(
    case: MujocoCase,
    description: DogDescription,
    catalog: basic_motion.PhysicalCatalog,
    friction_coeff: float,
    foot_radius_m: float,
) -> None:
    case.xml_path.parent.mkdir(parents=True, exist_ok=True)
    tree = mujoco_xml_tree(case, description, catalog, friction_coeff, foot_radius_m)
    ET.indent(tree, space="  ")
    tree.write(case.xml_path, encoding="utf-8", xml_declaration=True)
    text = case.xml_path.read_text(encoding="utf-8")
    case.mjcf_path.write_text(text, encoding="utf-8")
    stale_mjsd_alias = case.out_dir / "mujoco_model.mjsd"
    if stale_mjsd_alias.exists():
        stale_mjsd_alias.unlink()


def write_contact_csv(rows: tuple[ContactLoadRow, ...], path: Path) -> None:
    fields = [
        "frame_index",
        "time_s",
        "primitive",
        "leg",
        "support_state",
        "foot_x_m",
        "foot_y_m",
        "foot_z_m",
        "normal_force_n",
        "tangential_force_n",
        "friction_coeff",
        "friction_utilization",
        "static_solvable",
        "support_polygon_margin_m",
        "equilibrium_residual_n",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "frame_index": row.frame_index,
                    "time_s": fmt(row.time_s),
                    "primitive": row.primitive,
                    "leg": row.leg,
                    "support_state": row.support_state,
                    "foot_x_m": fmt(float(row.foot_position_m[0])),
                    "foot_y_m": fmt(float(row.foot_position_m[1])),
                    "foot_z_m": fmt(float(row.foot_position_m[2])),
                    "normal_force_n": fmt(row.normal_force_n),
                    "tangential_force_n": fmt(row.tangential_force_n),
                    "friction_coeff": fmt(row.friction_coeff),
                    "friction_utilization": fmt(row.friction_utilization),
                    "static_solvable": "yes" if row.static_solvable else "no",
                    "support_polygon_margin_m": fmt(row.support_polygon_margin_m),
                    "equilibrium_residual_n": fmt(row.equilibrium_residual_n),
                }
            )


def write_fem_feedback_csv(rows: tuple[ContactLoadRow, ...], path: Path) -> None:
    fields = [
        "load_case",
        "frame_index",
        "time_s",
        "source",
        "fem_node",
        "leg",
        "force_x_n",
        "force_y_n",
        "force_z_n",
        "static_solvable",
        "notes",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            if row.normal_force_n <= 1.0e-9:
                continue
            writer.writerow(
                {
                    "load_case": f"{row.primitive}_{row.frame_index:03d}_{row.leg}_ground_reaction",
                    "frame_index": row.frame_index,
                    "time_s": fmt(row.time_s),
                    "source": "mujoco_quasi_static_contact_proxy",
                    "fem_node": f"{row.leg}_toe_endpoint",
                    "leg": row.leg,
                    "force_x_n": fmt(0.0),
                    "force_y_n": fmt(0.0),
                    "force_z_n": fmt(row.normal_force_n),
                    "static_solvable": "yes" if row.static_solvable else "no",
                    "notes": "ground reaction candidate for later FEM no-gravity structural replay",
                }
            )


def write_mujoco_contact_csv(
    xml_path: Path,
    output_csv: Path,
    duration_s: float,
) -> MujocoContactCsvResult:
    import mujoco  # type: ignore[import-not-found]

    fields = [
        "step",
        "time_s",
        "source",
        "contact_index",
        "geom1",
        "geom2",
        "body1",
        "body2",
        "contact_x_m",
        "contact_y_m",
        "contact_z_m",
        "normal_x",
        "normal_y",
        "normal_z",
        "normal_force_n",
        "tangent_force_1_n",
        "tangent_force_2_n",
        "tangential_force_n",
        "torsional_friction_n_m",
        "rolling_friction_1_n_m",
        "rolling_friction_2_n_m",
        "friction_coeff",
    ]

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    steps = max(1, int(math.ceil(duration_s / model.opt.timestep)))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0
    max_contacts = 0
    force = np.zeros(6, dtype=float)
    hold = StandingHold(model, data)

    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for step_idx in range(steps):
            hold.apply(model, data)
            mujoco.mj_step(model, data)
            max_contacts = max(max_contacts, int(data.ncon))
            for contact_idx in range(data.ncon):
                contact = data.contact[contact_idx]
                mujoco.mj_contactForce(model, data, contact_idx, force)
                geom1 = int(contact.geom1)
                geom2 = int(contact.geom2)
                body1 = int(model.geom_bodyid[geom1])
                body2 = int(model.geom_bodyid[geom2])
                normal = np.array(contact.frame[:3], dtype=float)
                tangential_force = float(np.linalg.norm(force[1:3]))
                writer.writerow(
                    {
                        "step": step_idx,
                        "time_s": fmt(float(data.time)),
                        "source": "mujoco_contact_force",
                        "contact_index": contact_idx,
                        "geom1": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom1) or "",
                        "geom2": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom2) or "",
                        "body1": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body1) or "",
                        "body2": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body2) or "",
                        "contact_x_m": fmt(float(contact.pos[0])),
                        "contact_y_m": fmt(float(contact.pos[1])),
                        "contact_z_m": fmt(float(contact.pos[2])),
                        "normal_x": fmt(float(normal[0])),
                        "normal_y": fmt(float(normal[1])),
                        "normal_z": fmt(float(normal[2])),
                        "normal_force_n": fmt(float(force[0])),
                        "tangent_force_1_n": fmt(float(force[1])),
                        "tangent_force_2_n": fmt(float(force[2])),
                        "tangential_force_n": fmt(tangential_force),
                        "torsional_friction_n_m": fmt(float(force[3])),
                        "rolling_friction_1_n_m": fmt(float(force[4])),
                        "rolling_friction_2_n_m": fmt(float(force[5])),
                        "friction_coeff": fmt(float(contact.friction[0])),
                    }
                )
                row_count += 1

    return MujocoContactCsvResult(
        attempted=True,
        mujoco_available=True,
        completed=True,
        steps=steps,
        rows=row_count,
        max_contacts=max_contacts,
    )


class KneeSpringField:
    """Applies the parallel knee springs stored in the model's custom numerics.

    The knee bend angle is measured from the hip, knee and toe-joint body origins, so it does
    not depend on the joint's zero offset. The spring extends the knee: its generalized force on
    the knee joint is -torque * d(bend)/dq.
    """

    def __init__(self, model: Any) -> None:
        import mujoco

        self.legs: list[tuple[str, KneeSpring, int, int, int, int, float]] = []
        scratch = mujoco.MjData(model)
        mujoco.mj_forward(model, scratch)
        for leg in LEG_ORDER:
            side = "front" if leg.startswith("front") else "rear"
            numeric_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, f"knee_spring_{side}")
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_knee_bend")
            bodies = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_{part}_body")
                      for part in ("hip_pitch", "knee", "toe")]
            if numeric_id < 0 or joint_id < 0 or min(bodies) < 0:
                raise ValueError(f"model has no knee spring data or knee chain for {leg}")
            start = model.numeric_adr[numeric_id]
            spring = KneeSpring(*(float(v) for v in model.numeric_data[start:start + len(KNEE_SPRING_FIELDS)]))
            qpos_adr = int(model.jnt_qposadr[joint_id])
            before = self._bend(scratch, bodies)
            scratch.qpos[qpos_adr] += 1e-4
            mujoco.mj_kinematics(model, scratch)
            slope = (self._bend(scratch, bodies) - before) / 1e-4
            scratch.qpos[qpos_adr] -= 1e-4
            # The three body origins need not lie exactly in the plane normal to the joint axis,
            # so the slope is close to, but not exactly, +/-1. It is the virtual-work factor below.
            if abs(abs(slope) - 1.0) > 0.1:
                raise ValueError(f"{leg}: knee joint does not drive the knee bend (d bend / dq = {slope:.4f})")
            self.legs.append((leg, spring, int(model.jnt_dofadr[joint_id]), *bodies, float(slope)))

    @staticmethod
    def _bend(data: Any, bodies: Iterable[int]) -> float:
        hip, knee, toe = (data.xpos[body] for body in bodies)
        return knee_bend_rad(hip, knee, toe)

    def state(self, data: Any) -> dict[str, tuple[float, float]]:
        """Per leg: (knee bend in rad, spring torque in N·m)."""
        result = {}
        for leg, spring, _dof, hip, knee, toe, _slope in self.legs:
            bend = self._bend(data, (hip, knee, toe))
            result[leg] = (bend, spring.torque_nm(bend))
        return result

    def apply(self, data: Any) -> None:
        """Write the spring torques into qfrc_applied for the knee joints."""
        for leg, spring, dof, hip, knee, toe, slope in self.legs:
            bend = self._bend(data, (hip, knee, toe))
            data.qfrc_applied[dof] = -slope * spring.torque_nm(bend)


def actuator_transmissions(model: Any) -> tuple[np.ndarray, np.ndarray]:
    """Per actuator: the joint it drives and the joint torque produced by one unit of control.

    Direct drive: the gear. Cable drive: gear (1 / spool radius) times the tendon coefficient
    (joint pulley radius).
    """
    import mujoco

    joint_ids = np.zeros(model.nu, dtype=int)
    torque_per_ctrl = np.zeros(model.nu)
    for index in range(model.nu):
        target = int(model.actuator_trnid[index, 0])
        gear = float(model.actuator_gear[index, 0])
        if model.actuator_trntype[index] == mujoco.mjtTrn.mjTRN_JOINT:
            joint_ids[index], torque_per_ctrl[index] = target, gear
        elif model.actuator_trntype[index] == mujoco.mjtTrn.mjTRN_TENDON:
            if int(model.tendon_num[target]) != 1:
                raise ValueError("cable tendons are expected to wrap exactly one joint")
            wrap = int(model.tendon_adr[target])
            joint_ids[index] = int(model.wrap_objid[wrap])
            torque_per_ctrl[index] = gear * float(model.wrap_prm[wrap])
        else:
            raise ValueError(f"actuator {index}: unsupported transmission type")
    return joint_ids, torque_per_ctrl


def actuated_joint_addresses(model: Any) -> tuple[np.ndarray, np.ndarray]:
    """qpos and dof addresses of the joint driven by each actuator, in actuator order."""
    joint_ids, _torque_per_ctrl = actuator_transmissions(model)
    return model.jnt_qposadr[joint_ids], model.jnt_dofadr[joint_ids]


def position_hold_torques(
    model: Any,
    data: Any,
    target_qpos: np.ndarray,
    kp_nm_per_rad: float = DEFAULT_HOLD_KP_NM_PER_RAD,
    kd_nm_s_per_rad: float = DEFAULT_HOLD_KD_NM_S_PER_RAD,
    speed_limited: bool = True,
    transmissions: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Actuator torques that hold each actuated joint at `target_qpos` with a joint-space PD law,
    clipped to what the actuator can give.

    `transmissions` is the result of `actuator_transmissions(model)`; pass it when calling every
    step, since it does not change during a simulation.

    With `speed_limited`, the limit is the linear torque-speed line of a DC motor: stall torque at
    rest, falling to zero at the no-load speed. Past the no-load speed the line goes negative,
    so an actuator driven faster than it can turn brakes the joint.
    """
    joint_ids, torque_per_ctrl = transmissions if transmissions is not None else actuator_transmissions(model)
    qpos_adr, dof_adr = model.jnt_qposadr[joint_ids], model.jnt_dofadr[joint_ids]
    joint_torques = kp_nm_per_rad * (target_qpos - data.qpos[qpos_adr]) - kd_nm_s_per_rad * data.qvel[dof_adr]
    lower, upper = actuator_torque_bounds(model, data, speed_limited, (joint_ids, torque_per_ctrl))
    return np.clip(joint_torques / torque_per_ctrl, lower, upper)


def actuator_torque_bounds(
    model: Any,
    data: Any,
    speed_limited: bool = True,
    transmissions: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Lowest and highest torque each actuator can give at its current speed."""
    stall = model.actuator_ctrlrange[:, 1]
    if not speed_limited:
        return -stall, stall.copy()
    joint_ids, torque_per_ctrl = transmissions if transmissions is not None else actuator_transmissions(model)
    # Actuator speed = joint speed times the transmission ratio.
    relative_speed = data.qvel[model.jnt_dofadr[joint_ids]] * torque_per_ctrl / model.actuator_user[:, 0]
    return -stall * (1.0 + relative_speed), stall * (1.0 - relative_speed)


class StandingHold:
    """Holds the exported pose: PD torques on every actuator plus the parallel knee springs."""

    def __init__(self, model: Any, data: Any, knee_springs: bool = True) -> None:
        import mujoco

        mujoco.mj_forward(model, data)
        qpos_adr, _dof_adr = actuated_joint_addresses(model)
        self.target_qpos = data.qpos[qpos_adr].copy()
        self.springs = KneeSpringField(model) if knee_springs else None
        self.transmissions = actuator_transmissions(model)

    def apply(
        self,
        model: Any,
        data: Any,
        kp_nm_per_rad: float = DEFAULT_HOLD_KP_NM_PER_RAD,
        kd_nm_s_per_rad: float = DEFAULT_HOLD_KD_NM_S_PER_RAD,
        speed_limited: bool = True,
    ) -> None:
        data.ctrl[:] = position_hold_torques(
            model, data, self.target_qpos, kp_nm_per_rad, kd_nm_s_per_rad, speed_limited, self.transmissions)
        if self.springs is not None:
            self.springs.apply(data)


@dataclass(frozen=True)
class TrajectoryTrackingResult:
    duration_s: float
    root_displacement_m: np.ndarray
    planned_displacement_m: np.ndarray
    min_root_height_m: float
    initial_root_height_m: float
    max_tilt_deg: float
    max_joint_error_rad: float
    non_foot_ground_contacts: tuple[str, ...]
    peak_torque_nm: dict[str, float]
    rms_torque_nm: dict[str, float]
    peak_cable_tension_n: dict[str, float]


@dataclass(frozen=True)
class JumpResult:
    crouch_drop_m: float
    took_off: bool
    standing_com_height_m: float
    # Centre-of-mass rise above its standing height: the jump height.
    apex_com_rise_m: float
    # Of that, the part gained in the air after the last foot left the ground.
    flight_com_rise_m: float
    max_foot_clearance_m: float
    takeoff_speed_m_s: float
    airborne_time_s: float
    crouch_reach_error_m: float
    extend_reach_error_m: float
    peak_torque_nm: dict[str, float]
    non_foot_ground_contacts: tuple[str, ...]


def leg_joint_targets(model: Any, solutions: Mapping[str, ik.LegIKSolution],
                      reference: Mapping[str, ik.LegIKSolution]) -> np.ndarray:
    """Per-actuator joint targets for a leg pose, relative to the pose the model was exported in."""
    import mujoco

    joint_ids, _torque_per_ctrl = actuator_transmissions(model)
    targets = np.zeros(model.nu)
    for column, joint_id in enumerate(joint_ids):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(joint_id))
        for leg in LEG_ORDER:
            if name.startswith(f"{leg}_"):
                joint = name[len(leg) + 1:]
                targets[column] = solutions[leg].angles_rad[joint] - reference[leg].angles_rad[joint]
    return targets


def cable_tensions_n(model: Any, data: Any) -> dict[str, float]:
    """Tension in each cable: actuator torque times the gear (1 / spool radius)."""
    import mujoco

    return {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TENDON, int(model.actuator_trnid[index, 0])):
            float(data.actuator_force[index] * model.actuator_gear[index, 0])
        for index in range(model.nu)
        if model.actuator_trntype[index] == mujoco.mjtTrn.mjTRN_TENDON
    }


def trajectory_joint_targets(model: Any, frames: list[ik.TrajectoryFrame]) -> tuple[np.ndarray, np.ndarray]:
    """Frame times and, per frame, the target position of each actuated joint.

    The exported model has every joint at zero in the pose of `frames[0]`, so a leg joint's target
    is its IK angle minus its angle in that frame. Joints the trajectory does not move stay at zero.
    """
    import mujoco

    joint_ids, _torque_per_ctrl = actuator_transmissions(model)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(joint_id)) for joint_id in joint_ids]
    reference = frames[0]
    targets = np.zeros((len(frames), model.nu))
    for row, frame in enumerate(frames):
        for column, name in enumerate(names):
            for leg in LEG_ORDER:
                if name.startswith(f"{leg}_"):
                    joint = name[len(leg) + 1:]
                    targets[row, column] = (
                        frame.ik_solutions[leg].angles_rad[joint] - reference.ik_solutions[leg].angles_rad[joint]
                    )
    return np.array([frame.time_s for frame in frames]), targets


def simulate_trajectory(
    xml_path: Path,
    frames: list[ik.TrajectoryFrame],
    settle_s: float = 0.5,
    kp_nm_per_rad: float = DEFAULT_HOLD_KP_NM_PER_RAD,
    kd_nm_s_per_rad: float = DEFAULT_HOLD_KD_NM_S_PER_RAD,
    on_step: Any = None,
) -> TrajectoryTrackingResult:
    """Track an IK trajectory open loop: joint-space PD toward the interpolated frame targets,
    with the knee springs acting. The model must have been exported in the pose of `frames[0]`.
    There is no balance feedback; the trajectory itself has to be statically stable.
    """
    import mujoco

    if len(frames) < 2:
        raise ValueError("a trajectory needs at least two frames")
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    hold = StandingHold(model, data)
    times, targets = trajectory_joint_targets(model, frames)
    joint_ids, _torque_per_ctrl = actuator_transmissions(model)
    qpos_adr = model.jnt_qposadr[joint_ids]
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, index) for index in range(model.nu)]
    ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")

    # Let the body settle on its feet first, then start the clock of the trajectory.
    while data.time < settle_s:
        hold.apply(model, data, kp_nm_per_rad, kd_nm_s_per_rad)
        mujoco.mj_step(model, data)
    start_xyz = data.qpos[:3].copy()
    min_height = float(data.qpos[2])
    max_tilt = 0.0
    max_error = 0.0
    squared = np.zeros(model.nu)
    peak = np.zeros(model.nu)
    peak_tension: dict[str, float] = {}
    stray: set[str] = set()
    samples = 0
    duration = float(times[-1])
    while data.time - settle_s < duration:
        clock = data.time - settle_s
        target = np.array([np.interp(clock, times, targets[:, column]) for column in range(model.nu)])
        hold.target_qpos = target
        hold.apply(model, data, kp_nm_per_rad, kd_nm_s_per_rad)
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all():
            raise RuntimeError(f"trajectory tracking diverged at t={clock:.3f} s")
        min_height = min(min_height, float(data.qpos[2]))
        # Tilt of the body's vertical axis away from world up.
        up_z = float(data.xmat[1].reshape(3, 3)[2, 2])
        max_tilt = max(max_tilt, math.degrees(math.acos(max(-1.0, min(1.0, up_z)))))
        max_error = max(max_error, float(np.abs(target - data.qpos[qpos_adr]).max()))
        squared += data.actuator_force ** 2
        peak = np.maximum(peak, np.abs(data.actuator_force))
        for cable, tension in cable_tensions_n(model, data).items():
            peak_tension[cable] = max(peak_tension.get(cable, 0.0), abs(tension))
        for index in range(data.ncon):
            contact = data.contact[index]
            if ground in (contact.geom1, contact.geom2):
                other = contact.geom2 if contact.geom1 == ground else contact.geom1
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other) or ""
                if not name.endswith("_foot_contact"):
                    stray.add(name)
        samples += 1
        if on_step is not None:
            on_step(model, data)
    last = frames[-1]
    return TrajectoryTrackingResult(
        duration_s=duration,
        root_displacement_m=data.qpos[:3] - start_xyz,
        planned_displacement_m=np.array([last.body_xy_m[0], last.body_xy_m[1], 0.0]),
        min_root_height_m=min_height,
        initial_root_height_m=float(start_xyz[2]),
        max_tilt_deg=max_tilt,
        max_joint_error_rad=max_error,
        non_foot_ground_contacts=tuple(sorted(stray)),
        peak_torque_nm={name: float(value) for name, value in zip(names, peak)},
        rms_torque_nm={name: float(value) for name, value in zip(names, np.sqrt(squared / samples))},
        peak_cable_tension_n=peak_tension,
    )


def simulate_position_hold(
    xml_path: Path,
    duration_s: float,
    kp_nm_per_rad: float = DEFAULT_HOLD_KP_NM_PER_RAD,
    kd_nm_s_per_rad: float = DEFAULT_HOLD_KD_NM_S_PER_RAD,
    knee_springs: bool = True,
) -> PositionHoldResult:
    """Hold the exported pose under gravity and report how well the body stands.

    Torque statistics cover the second half of the run, after the body has settled. With
    `knee_springs`, the parallel knee springs stored in the model act on the knee joints.
    """
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    hold = StandingHold(model, data, knee_springs)
    springs = hold.springs
    root_z0 = float(data.qpos[2])
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, index) for index in range(model.nu)]
    squared = np.zeros(model.nu)
    peak = np.zeros(model.nu)
    samples = 0
    while data.time < duration_s:
        hold.apply(model, data, kp_nm_per_rad, kd_nm_s_per_rad)
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all():
            raise RuntimeError(f"position hold diverged at t={data.time:.3f} s")
        if data.time >= duration_s / 2.0:
            squared += data.actuator_force ** 2
            peak = np.maximum(peak, np.abs(data.actuator_force))
            samples += 1
    if samples == 0:
        raise ValueError("duration_s is too short to collect torque statistics")

    ground_geoms: set[str] = set()
    normal_force = 0.0
    wrench = np.zeros(6)
    for index in range(data.ncon):
        contact = data.contact[index]
        pair = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or "" for geom in (contact.geom1, contact.geom2)]
        if "ground" not in pair:
            continue
        mujoco.mj_contactForce(model, data, index, wrench)
        normal_force += float(wrench[0])
        ground_geoms.add(pair[1] if pair[0] == "ground" else pair[0])
    weight = float(model.body_mass.sum()) * float(np.linalg.norm(model.opt.gravity))
    knee_state = (springs or KneeSpringField(model)).state(data)
    return PositionHoldResult(
        duration_s=float(data.time),
        root_height_change_m=float(data.qpos[2]) - root_z0,
        max_joint_error_rad=float(np.abs(hold.target_qpos - data.qpos[actuated_joint_addresses(model)[0]]).max()),
        ground_contact_geoms=tuple(sorted(ground_geoms)),
        ground_normal_force_n=normal_force,
        weight_n=weight,
        rms_torque_nm={name: float(value) for name, value in zip(names, np.sqrt(squared / samples))},
        peak_torque_nm={name: float(value) for name, value in zip(names, peak)},
        knee_bend_rad={leg: bend for leg, (bend, _torque) in knee_state.items()},
        knee_spring_torque_nm={leg: (torque if springs is not None else 0.0) for leg, (_bend, torque) in knee_state.items()},
    )


@dataclass(frozen=True)
class InterferencePair:
    """Two actuator envelopes that overlap somewhere in the joint ranges."""

    first: str
    second: str
    max_depth_m: float
    pose_fraction: float
    worst_pose_deg: dict[str, float]


@dataclass(frozen=True)
class InterferenceSweep:
    poses: int
    stance_pairs: tuple[InterferencePair, ...]
    pairs: tuple[InterferencePair, ...]


def interference_model(xml_path: Path) -> Any:
    """The exported model with only the actuator envelopes able to touch, and every pair of
    them checked: also parent-child bodies and the pairs excluded from physical contact."""
    import mujoco

    root = ET.parse(xml_path).getroot()
    for contact in root.findall("contact"):
        root.remove(contact)
    option = root.find("option")
    if option is None:
        raise ValueError(f"{xml_path}: no <option> element")
    ET.SubElement(option, "flag", filterparent="disable")
    envelopes = 0
    for geom in root.iter("geom"):
        is_envelope = geom.get("name", "").endswith("_envelope")
        envelopes += is_envelope
        geom.set("contype", "1" if is_envelope else "0")
        geom.set("conaffinity", "1" if is_envelope else "0")
    if envelopes == 0:
        raise ValueError(f"{xml_path}: the model has no actuator envelopes")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def sweep_actuator_interference(
    xml_path: Path,
    poses: int = 20000,
    seed: int = 0,
    tolerance_m: float = 2.0e-4,
) -> InterferenceSweep:
    """Look for actuator envelopes that run into each other anywhere in the joint ranges.

    Every actuated joint is drawn uniformly inside its limits, `poses` times; the pose the model
    was exported in is checked first. Envelopes fixed to the same body cannot move against each
    other, so one check covers them, and MuJoCo leaves them out: they are checked separately with
    a distance query. Overlaps shallower than `tolerance_m` count as touching, not interfering.
    """
    import mujoco

    model = interference_model(xml_path)
    data = mujoco.MjData(model)
    hinges = [index for index in range(model.njnt) if model.jnt_type[index] == mujoco.mjtJoint.mjJNT_HINGE]
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index) for index in hinges]
    address = model.jnt_qposadr[hinges]
    low, high = model.jnt_range[hinges, 0], model.jnt_range[hinges, 1]
    # A follower joint (the lower jaw) copies its driver; it carries no actuator and stays put.
    driven = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{name}_motor") >= 0 for name in names])
    geom_name = lambda geom: (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geom)) or "").removesuffix("_envelope")

    def overlaps() -> dict[tuple[str, str], float]:
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        found: dict[tuple[str, str], float] = {}
        for index in range(data.ncon):
            contact = data.contact[index]
            if contact.dist < -tolerance_m:
                pair = tuple(sorted((geom_name(contact.geom1), geom_name(contact.geom2))))
                found[pair] = max(found.get(pair, 0.0), -float(contact.dist))
        return found

    def same_body_overlaps() -> dict[tuple[str, str], float]:
        found: dict[tuple[str, str], float] = {}
        envelopes = [g for g in range(model.ngeom) if int(model.geom_contype[g]) == 1]
        fromto = np.zeros(6)
        for i, first in enumerate(envelopes):
            for second in envelopes[i + 1:]:
                if model.geom_bodyid[first] == model.geom_bodyid[second]:
                    distance = mujoco.mj_geomDistance(model, data, first, second, 0.05, fromto)
                    if distance < -tolerance_m:
                        found[tuple(sorted((geom_name(first), geom_name(second))))] = -float(distance)
        return found

    mujoco.mj_forward(model, data)
    reference = data.qpos.copy()
    stance = {**overlaps(), **same_body_overlaps()}
    stance_pairs = tuple(InterferencePair(a, b, depth, 1.0, {}) for (a, b), depth in sorted(stance.items()))

    rng = np.random.default_rng(seed)
    worst: dict[tuple[str, str], tuple[float, np.ndarray]] = {}
    hits: dict[tuple[str, str], int] = {}
    for _ in range(poses):
        sample = rng.uniform(low, high)
        data.qpos[:] = reference
        data.qpos[address[driven]] = sample[driven]
        for pair, depth in overlaps().items():
            hits[pair] = hits.get(pair, 0) + 1
            if pair not in worst or depth > worst[pair][0]:
                worst[pair] = (depth, sample.copy())
    pairs = []
    for pair, (depth, sample) in sorted(worst.items(), key=lambda item: -item[1][0]):
        # Report only the joints of the two actuators' own chains, to keep the pose readable.
        relevant = {name: float(np.degrees(value)) for name, value, moves in zip(names, sample, driven) if moves}
        pairs.append(InterferencePair(pair[0], pair[1], depth, hits[pair] / poses, relevant))
    return InterferenceSweep(poses=poses, stance_pairs=stance_pairs, pairs=tuple(pairs))


class InterferenceMonitor:
    """Checks a simulated motion for actuator envelopes running into each other.

    Use it as the `on_step` callback of a simulation (it can be chained after another callback).
    Every `every_s` of simulated time it copies the pose into the interference model and records
    the overlapping pairs with their deepest overlap.
    """

    def __init__(self, xml_path: Path, every_s: float = 0.004, tolerance_m: float = 2.0e-4, then: Any = None) -> None:
        import mujoco

        self._model = interference_model(xml_path)
        self._data = mujoco.MjData(self._model)
        self._every_s = every_s
        self._tolerance_m = tolerance_m
        self._next_time_s = 0.0
        self._then = then
        self.checked_poses = 0
        self.pairs: dict[tuple[str, str], float] = {}

    def __call__(self, model: Any, data: Any) -> None:
        import mujoco

        if self._then is not None:
            self._then(model, data)
        if data.time < self._next_time_s:
            return
        self._next_time_s = float(data.time) + self._every_s
        self._data.qpos[:] = data.qpos
        mujoco.mj_kinematics(self._model, self._data)
        mujoco.mj_collision(self._model, self._data)
        self.checked_poses += 1
        for index in range(self._data.ncon):
            contact = self._data.contact[index]
            if contact.dist < -self._tolerance_m:
                names = [(mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_GEOM, int(geom)) or "").removesuffix("_envelope")
                         for geom in (contact.geom1, contact.geom2)]
                pair = tuple(sorted(names))
                self.pairs[pair] = max(self.pairs.get(pair, 0.0), -float(contact.dist))


class PowerRecorder:
    """Electrical power drawn by the actuators during a simulated motion.

    Use it as the `on_step` callback of a simulation (it can be chained after another callback).
    Per actuator the power is the winding loss plus the mechanical power it delivers, never
    negative (nothing is fed back to the battery), plus its idle draw when the joint list has one.
    """

    def __init__(self, catalog: basic_motion.PhysicalCatalog, then: Any = None) -> None:
        self._catalog = catalog
        self._then = then
        self._ready = False
        self.duration_s = 0.0
        self.energy_j = 0.0
        self.peak_power_w = 0.0
        self.energy_by_joint_j: dict[str, float] = {}
        # Energy per supply rail: the actuators' nominal voltage, as in the joint list.
        self.energy_by_voltage_j: dict[float, float] = {}
        self.without_idle_figure: tuple[str, ...] = ()
        # The same energy split three ways: mechanical work delivered (positive part only),
        # idle draw, and the rest (winding loss, less what braking gives back to the windings).
        self.mechanical_energy_j = 0.0
        self.idle_energy_j = 0.0

    def _prepare(self, model: Any) -> None:
        import mujoco

        self._joints = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i).removesuffix("_motor")
                        for i in range(model.nu)]
        self._electrical = [basic_motion.actuator_electrical(basic_motion.actuator_for_joint(self._catalog, joint))
                            for joint in self._joints]
        joint_ids, self._ratio = actuator_transmissions(model)
        self._dof = model.jnt_dofadr[joint_ids]
        self.energy_by_joint_j = {joint: 0.0 for joint in self._joints}
        self.energy_by_voltage_j = {e.nominal_voltage_v: 0.0 for e in self._electrical}
        self.without_idle_figure = tuple(sorted({e.name for e in self._electrical if e.idle_current_a is None}))
        self._ready = True

    def __call__(self, model: Any, data: Any) -> None:
        if self._then is not None:
            self._then(model, data)
        if not self._ready:
            self._prepare(model)
        step = float(model.opt.timestep)
        speeds = data.qvel[self._dof] * self._ratio
        total = 0.0
        for joint, electrical, torque, speed in zip(self._joints, self._electrical, data.actuator_force, speeds):
            power = electrical.power_w(float(torque), float(speed))
            self.energy_by_joint_j[joint] += power * step
            self.energy_by_voltage_j[electrical.nominal_voltage_v] += power * step
            total += power
            self.mechanical_energy_j += max(float(torque) * float(speed), 0.0) * step
            self.idle_energy_j += electrical.nominal_voltage_v * (electrical.idle_current_a or 0.0) * step
        self.energy_j += total * step
        self.duration_s += step
        self.peak_power_w = max(self.peak_power_w, total)

    @property
    def mean_power_w(self) -> float:
        if self.duration_s <= 0.0:
            raise ValueError("nothing was recorded")
        return self.energy_j / self.duration_s

    @property
    def mean_power_by_voltage_w(self) -> dict[float, float]:
        if self.duration_s <= 0.0:
            raise ValueError("nothing was recorded")
        return {voltage: energy / self.duration_s for voltage, energy in self.energy_by_voltage_j.items()}


class PeakLoadRecorder:
    """Collects the peak loads of a simulated motion, for the structural analysis.

    Use it as the `on_step` callback of a simulation. Per foot it keeps the ground reaction at
    the instant its magnitude peaks (a force on the foot, in world axes); per actuator the peak
    torque; per cable the peak tension.
    """

    def __init__(self) -> None:
        self.foot_force_n: dict[str, np.ndarray] = {}
        self.foot_force_time_s: dict[str, float] = {}
        self.actuator_torque_nm: dict[str, float] = {}
        self.cable_tension_n: dict[str, float] = {}
        self._ready = False

    def _prepare(self, model: Any) -> None:
        import mujoco

        self._ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        self._feet = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_foot_contact"): leg for leg in LEG_ORDER
        }
        self._actuators = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]
        self.foot_force_n = {leg: np.zeros(3) for leg in LEG_ORDER}
        self.foot_force_time_s = {leg: 0.0 for leg in LEG_ORDER}
        self.actuator_torque_nm = {name: 0.0 for name in self._actuators}
        self._wrench = np.zeros(6)
        self._ready = True

    def __call__(self, model: Any, data: Any) -> None:
        import mujoco

        if not self._ready:
            self._prepare(model)
        forces = {leg: np.zeros(3) for leg in LEG_ORDER}
        for index in range(data.ncon):
            contact = data.contact[index]
            if self._ground not in (contact.geom1, contact.geom2):
                continue
            foot = int(contact.geom2 if contact.geom1 == self._ground else contact.geom1)
            if foot not in self._feet:
                continue
            mujoco.mj_contactForce(model, data, index, self._wrench)
            # The contact frame's rows are its axes; the force is the one on the second geom.
            world = contact.frame.reshape(3, 3).T @ self._wrench[:3]
            forces[self._feet[foot]] += world if contact.geom1 == self._ground else -world
        for leg, force in forces.items():
            if float(np.linalg.norm(force)) > float(np.linalg.norm(self.foot_force_n[leg])):
                self.foot_force_n[leg] = force
                self.foot_force_time_s[leg] = float(data.time)
        for name, torque in zip(self._actuators, np.abs(data.actuator_force)):
            self.actuator_torque_nm[name] = max(self.actuator_torque_nm[name], float(torque))
        for cable, tension in cable_tensions_n(model, data).items():
            self.cable_tension_n[cable] = max(self.cable_tension_n.get(cable, 0.0), abs(tension))


def write_motion_loads(
    recorders: Mapping[str, PeakLoadRecorder],
    weight_n: float,
    foot_loads_path: Path,
    actuator_loads_path: Path,
) -> None:
    """Write the peak loads of several motions: ground reactions as load cases for the structure
    (same columns as the quasi-static feedback file, plus magnitude), and actuator / cable loads."""
    foot_fields = ["load_case", "motion", "time_s", "source", "fem_node", "leg",
                   "force_x_n", "force_y_n", "force_z_n", "force_n", "body_weights"]
    foot_loads_path.parent.mkdir(parents=True, exist_ok=True)
    with foot_loads_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=foot_fields)
        writer.writeheader()
        for motion, recorder in recorders.items():
            for leg in LEG_ORDER:
                force = recorder.foot_force_n[leg]
                magnitude = float(np.linalg.norm(force))
                writer.writerow({
                    "load_case": f"{motion}_{leg}_peak_ground_reaction",
                    "motion": motion,
                    "time_s": fmt(recorder.foot_force_time_s[leg]),
                    "source": "mujoco_contact_force_peak",
                    "fem_node": f"{leg}_toe_endpoint",
                    "leg": leg,
                    "force_x_n": fmt(float(force[0])),
                    "force_y_n": fmt(float(force[1])),
                    "force_z_n": fmt(float(force[2])),
                    "force_n": fmt(magnitude),
                    "body_weights": fmt(magnitude / weight_n),
                })
    actuator_fields = ["motion", "joint", "peak_actuator_torque_nm", "peak_cable_tension_n"]
    with actuator_loads_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=actuator_fields)
        writer.writeheader()
        for motion, recorder in recorders.items():
            for name, torque in recorder.actuator_torque_nm.items():
                joint = name.removesuffix("_motor")
                writer.writerow({
                    "motion": motion,
                    "joint": joint,
                    "peak_actuator_torque_nm": fmt(torque),
                    "peak_cable_tension_n": fmt(recorder.cable_tension_n.get(f"{joint}_cable", 0.0)),
                })


def jump_poses(
    description: DogDescription,
    crouch_drop_m: float,
    extend_rise_m: float = 0.03,
    splay_m: float = 0.0,
) -> dict[str, dict[str, ik.LegIKSolution]]:
    """The three leg poses of a jump: stand, crouch and full extension.

    With `splay_m` the feet are set apart fore-aft in the crouch and the extension (see
    ik.body_height_pose). The extension asks for more height than the legs have, so its
    inverse kinematics runs every seed to the end; compute it once when simulating many jumps.
    """
    stand = ik.body_height_pose(description, 0.0)
    seed = {leg: solution.angles_rad for leg, solution in stand.items()}
    return {
        "stand": stand,
        "crouch": ik.body_height_pose(description, crouch_drop_m, seed, splay_m),
        "extend": ik.body_height_pose(description, -extend_rise_m, seed, splay_m),
    }


def simulate_jump(
    xml_path: Path,
    description: DogDescription,
    crouch_drop_m: float,
    extend_rise_m: float = 0.03,
    crouch_time_s: float = 0.6,
    hold_time_s: float = 0.3,
    push_kp_nm_per_rad: float = 400.0,
    flight_time_s: float = 0.8,
    speed_limited: bool = True,
    on_step: Any = None,
    splay_m: float = 0.0,
    synchronized: bool = False,
    retract_for_landing: bool = True,
    poses: Mapping[str, Mapping[str, ik.LegIKSolution]] | None = None,
) -> JumpResult:
    """Standing vertical jump: crouch, then push every leg joint toward full extension as hard as
    the actuators allow, then hold the stand pose for the landing.

    The push is a stiff joint-space PD, so each actuator saturates at its torque-speed limit.
    By default every joint is sent to the extended pose at once, and the fast hips get there
    long before the slow knees. With `synchronized`, the target moves from the crouch to the
    extended pose along a straight line in joint space, at the pace of the slowest joint (90%
    of its no-load speed), so the feet stay planted until the legs are straight. Without
    `retract_for_landing` the legs stay extended after the apex too. `poses` may carry
    precomputed `stand`, `crouch` and `extend` leg solutions, to skip the inverse kinematics.
    The knee springs act throughout. The legs stay extended until the apex, so the foot clearance
    is not inflated by tucking the legs up. Jump height is the rise of the centre of mass above
    its standing height.
    """
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    hold = StandingHold(model, data)
    if poses is None:
        poses = jump_poses(description, crouch_drop_m, extend_rise_m, splay_m)
    stand, crouch, extend = poses["stand"], poses["crouch"], poses["extend"]
    stand_q = leg_joint_targets(model, stand, stand)
    crouch_q = leg_joint_targets(model, crouch, stand)
    extend_q = leg_joint_targets(model, extend, stand)
    feet = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_foot_contact") for leg in LEG_ORDER]
    ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
    foot_radius = float(model.geom_size[feet[0]][0])
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, index) for index in range(model.nu)]
    peak = np.zeros(model.nu)
    stray: set[str] = set()

    def feet_on_ground() -> int:
        touching = set()
        for index in range(data.ncon):
            contact = data.contact[index]
            if ground in (contact.geom1, contact.geom2):
                other = int(contact.geom2 if contact.geom1 == ground else contact.geom1)
                if other in feet:
                    touching.add(other)
                else:
                    stray.add(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other) or "")
        return len(touching)

    def step(target: np.ndarray, kp: float) -> None:
        hold.target_qpos = target
        hold.apply(model, data, kp, DEFAULT_HOLD_KD_NM_S_PER_RAD, speed_limited)
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all():
            raise RuntimeError(f"jump diverged at t={data.time:.3f} s")
        np.maximum(peak, np.abs(data.actuator_force), out=peak)
        if on_step is not None:
            on_step(model, data)

    # Settle on the feet, then crouch slowly and wait for the body to come to rest.
    root_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_free_root")

    def com_height() -> float:
        return float(data.subtree_com[root_body][2])

    while data.time < 0.5:
        step(stand_q, DEFAULT_HOLD_KP_NM_PER_RAD)
    standing_com = com_height()
    start = data.time
    while data.time - start < crouch_time_s:
        blend = (data.time - start) / crouch_time_s
        blend = blend * blend * (3.0 - 2.0 * blend)
        step(stand_q + blend * (crouch_q - stand_q), DEFAULT_HOLD_KP_NM_PER_RAD)
    start = data.time
    while data.time - start < hold_time_s:
        step(crouch_q, DEFAULT_HOLD_KP_NM_PER_RAD)

    # Push until every foot has left the ground (or the push has plainly run out), then fly.
    start = data.time
    takeoff_speed = 0.0
    took_off = False
    apex = com_height()
    takeoff_com = apex
    previous_com = apex
    push_start = data.time
    push_time = 0.0
    if synchronized:
        _joint_ids, torque_per_ctrl = hold.transmissions
        joint_speed_limit = 0.9 * model.actuator_user[:, 0] / torque_per_ctrl
        push_time = float(np.max(np.abs(extend_q - crouch_q) / joint_speed_limit))
    while data.time - start < 0.6 + push_time:
        if synchronized:
            progress = min((data.time - push_start) / push_time, 1.0)
            step(crouch_q + progress * (extend_q - crouch_q), push_kp_nm_per_rad)
        else:
            step(extend_q, push_kp_nm_per_rad)
        height = com_height()
        apex = max(apex, height)
        if feet_on_ground() == 0:
            took_off = True
            takeoff_com = height
            takeoff_speed = (height - previous_com) / float(model.opt.timestep)
            break
        previous_com = height
    clearance = 0.0
    airborne = 0.0
    descending = False
    landed = not took_off
    # The apex that counts is the one reached in the air. Once a foot is back on the ground the
    # body can still rise by straightening its legs, and that is standing tall, not jumping.
    apex = takeoff_com if took_off else apex
    start = data.time
    while data.time - start < flight_time_s:
        # Legs stay extended on the way up; they go back to the stand pose for the landing.
        step(stand_q if (descending and retract_for_landing) else extend_q, DEFAULT_HOLD_KP_NM_PER_RAD)
        height = com_height()
        in_air = feet_on_ground() == 0
        # A foot brushing the ground in the first instants after lift-off is not a landing.
        landed = landed or (not in_air and data.time - start >= 0.05)
        if not landed and in_air:
            apex = max(apex, height)
            airborne += float(model.opt.timestep)
            # Gap between the lowest foot sphere and the ground plane.
            lowest = min(float(data.geom_xpos[foot][2]) for foot in feet)
            clearance = max(clearance, lowest - foot_radius - float(data.geom_xpos[ground][2]))
        # Past the apex only once the body has clearly come down from it.
        descending = descending or landed or height < apex - 0.002
    return JumpResult(
        crouch_drop_m=crouch_drop_m,
        took_off=took_off,
        standing_com_height_m=standing_com,
        apex_com_rise_m=apex - standing_com,
        flight_com_rise_m=(apex - takeoff_com) if took_off else 0.0,
        max_foot_clearance_m=clearance if took_off else 0.0,
        takeoff_speed_m_s=takeoff_speed,
        airborne_time_s=airborne,
        crouch_reach_error_m=max(solution.residual_m for solution in crouch.values()),
        extend_reach_error_m=max(solution.residual_m for solution in extend.values()),
        peak_torque_nm={name: float(value) for name, value in zip(names, peak)},
        non_foot_ground_contacts=tuple(sorted(stray)),
    )


class JumpController:
    """The standing jump as a control callback, for MuJoCo's interactive viewer.

    Same phases as `simulate_jump`: stand, crouch, hold, push toward full extension until every
    foot is off the ground, stay extended until the apex, then go back to the stand pose. After
    `rest_time_s` on the ground it jumps again, so the motion can be watched repeatedly. It
    reports each jump's height through `on_jump(rise_m, takeoff_speed_m_s)`.
    """

    def __init__(
        self,
        model: Any,
        data: Any,
        poses: Mapping[str, Mapping[str, ik.LegIKSolution]],
        synchronized: bool = False,
        crouch_time_s: float = 0.6,
        hold_time_s: float = 0.3,
        push_kp_nm_per_rad: float = 400.0,
        rest_time_s: float = 1.5,
        on_jump: Any = None,
    ) -> None:
        import mujoco

        self.hold = StandingHold(model, data)
        stand = poses["stand"]
        self.stand_q = leg_joint_targets(model, stand, stand)
        self.crouch_q = leg_joint_targets(model, poses["crouch"], stand)
        self.extend_q = leg_joint_targets(model, poses["extend"], stand)
        self.feet = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_foot_contact") for leg in LEG_ORDER}
        self.ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        self.root_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_free_root")
        self.crouch_time_s = crouch_time_s
        self.hold_time_s = hold_time_s
        self.push_kp = push_kp_nm_per_rad
        self.rest_time_s = rest_time_s
        self.on_jump = on_jump
        self.push_time_s = 0.0
        if synchronized:
            _joint_ids, torque_per_ctrl = self.hold.transmissions
            joint_speed_limit = 0.9 * model.actuator_user[:, 0] / torque_per_ctrl
            self.push_time_s = float(np.max(np.abs(self.extend_q - self.crouch_q) / joint_speed_limit))
        self._restart(0.0)

    def _restart(self, now: float) -> None:
        self.phase = "stand"
        self.phase_start = now
        self.last_time = now
        self.standing_com: float | None = None
        self.apex = 0.0
        self.previous_com = 0.0
        self.previous_time = now
        self.com_speed = 0.0
        self.takeoff_speed = 0.0
        self.descending = False

    def _enter(self, phase: str, now: float) -> None:
        self.phase, self.phase_start = phase, now

    def _feet_on_ground(self, data: Any) -> int:
        touching = set()
        for index in range(data.ncon):
            contact = data.contact[index]
            if self.ground in (contact.geom1, contact.geom2):
                other = int(contact.geom2 if contact.geom1 == self.ground else contact.geom1)
                if other in self.feet:
                    touching.add(other)
        return len(touching)

    def apply(self, model: Any, data: Any) -> None:
        now = float(data.time)
        if now < self.last_time:  # the viewer reset the simulation
            self._restart(now)
        self.last_time = now
        elapsed = now - self.phase_start
        com = float(data.subtree_com[self.root_body][2])
        # The integrator calls this several times per step, so the speed comes from samples that
        # are a full time step apart.
        if now - self.previous_time >= 0.99 * float(model.opt.timestep):
            self.com_speed = (com - self.previous_com) / (now - self.previous_time)
            self.previous_com, self.previous_time = com, now
        target, kp = self.stand_q, DEFAULT_HOLD_KP_NM_PER_RAD
        if self.phase == "stand":
            if elapsed >= (0.5 if self.standing_com is None else self.rest_time_s):
                self.standing_com = com
                self._enter("crouch", now)
        elif self.phase == "crouch":
            blend = min(elapsed / self.crouch_time_s, 1.0)
            blend = blend * blend * (3.0 - 2.0 * blend)
            target = self.stand_q + blend * (self.crouch_q - self.stand_q)
            if elapsed >= self.crouch_time_s:
                self._enter("hold", now)
        elif self.phase == "hold":
            target = self.crouch_q
            if elapsed >= self.hold_time_s:
                self._enter("push", now)
        elif self.phase == "push":
            kp = self.push_kp
            if self.push_time_s > 0.0:
                target = self.crouch_q + min(elapsed / self.push_time_s, 1.0) * (self.extend_q - self.crouch_q)
            else:
                target = self.extend_q
            airborne = elapsed > 0.0 and self._feet_on_ground(data) == 0
            if airborne or elapsed >= 0.6 + self.push_time_s:
                self.took_off = airborne
                self.apex = com
                self.takeoff_speed = self.com_speed if airborne else 0.0
                self.descending = not airborne
                self._enter("flight", now)
        elif self.phase == "flight":
            touching = self._feet_on_ground(data) > 0
            if not self.descending:
                if not touching:
                    self.apex = max(self.apex, com)
                # The legs stay extended until the body has clearly passed its apex. A foot
                # brushing the ground in the first instants after lift-off is not a landing.
                past_apex = com < self.apex - 0.002
                back_down = touching and elapsed >= 0.05
                if past_apex or back_down or elapsed >= 1.0:
                    self.descending = True
                    if self.on_jump is not None and self.standing_com is not None:
                        self.on_jump(self.apex - self.standing_com, self.takeoff_speed)
            target = self.stand_q if self.descending else self.extend_q
            if self.descending and touching and elapsed >= 0.3:
                self._enter("stand", now)
        self.hold.target_qpos = target
        self.hold.apply(model, data, kp)


def run_mujoco_smoke(
    xml_path: Path,
    output_csv: Path,
    duration_s: float,
) -> MujocoSmokeResult:
    import mujoco  # type: ignore[import-not-found]

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    steps = max(1, int(math.ceil(duration_s / model.opt.timestep)))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    max_contacts = 0
    min_root_z: float | None = None
    hold = StandingHold(model, data)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["step", "time_s", "root_z_m", "contact_count"])
        writer.writeheader()
        for step_idx in range(steps):
            hold.apply(model, data)
            mujoco.mj_step(model, data)
            root_z = float(data.qpos[2]) if data.qpos.size >= 3 else 0.0
            min_root_z = root_z if min_root_z is None else min(min_root_z, root_z)
            max_contacts = max(max_contacts, int(data.ncon))
            writer.writerow(
                {
                    "step": step_idx,
                    "time_s": fmt(float(data.time)),
                    "root_z_m": fmt(root_z),
                    "contact_count": int(data.ncon),
                }
            )
    return MujocoSmokeResult(
        attempted=True,
        mujoco_available=True,
        completed=True,
        steps=steps,
        final_time_s=float(data.time),
        max_contacts=max_contacts,
        min_root_z_m=min_root_z,
    )


def summary_dict(case: MujocoCase) -> dict[str, Any]:
    safe_frames = [frame for frame in case.ik_case.frames if frame.safety.safe_to_execute]
    static_frames = {
        row.frame_index
        for row in case.contact_rows
        if row.static_solvable
    }
    support_rows = [row for row in case.contact_rows if row.normal_force_n > 1.0e-9]
    max_force = max((row.normal_force_n for row in support_rows), default=0.0)
    max_residual = max((row.equilibrium_residual_n for row in case.contact_rows), default=0.0)
    frame_mass = case.ik_case.frames[0].model.total_mass_kg if case.ik_case.frames else 0.0
    exported_specs = exported_joint_specs(case)
    mass_assignments = (
        mujoco_body_mass_assignments(case.ik_case.frames[0].model)
        if case.ik_case.frames
        else {}
    )
    topology_body_count = (
        count_topology_bodies(
            viewer_safe_topology_spec(
                case,
                case.ik_case.frames[0].model,
                exported_specs,
                DEFAULT_FOOT_RADIUS_M,
                DEFAULT_FOOT_FRICTION,
            )
        )
        if case.ik_case.frames
        else 0
    )
    return {
        "stage": "mujoco_mujoco_contact_first_light",
        "primitive": case.primitive,
        "analysis_state": {
            "mujoco_xml_exported": True,
            "joint_actuators_exported": True,
            "contact_geometry_exported": True,
            "visible_structure_collision_enabled": True,
            "viewer_safe_foot_pins": False,
            "viewer_safe_uses_mujoco_foot_contacts": True,
            "viewer_safe_uses_distributed_basic_motion_mass": True,
            "viewer_safe_separates_leg_dofs_into_bodies": True,
            "viewer_safe_uses_data_topology_tree": True,
            "torque_limited_mujoco_motors": True,
            "position_servo_actuators": False,
            "contact_loadcases_from_mujoco": case.contact_csv_result.completed,
            "quasi_static_contact_proxy_applied": True,
            "mjsd_alias_written": False,
            "mujoco_simulation_attempted": case.smoke_result.attempted,
            "mujoco_python_available": case.smoke_result.mujoco_available,
            "mujoco_smoke_completed": case.smoke_result.completed,
            "closed_loop_balance_controller": False,
            "dynamic_contact_policy_validated": case.smoke_result.completed,
        },
        "counts": {
            "frames": len(case.ik_case.frames),
            "ik_safe_frames": len(safe_frames),
            "static_contact_solvable_frames": len(static_frames),
            "contact_rows": len(case.contact_rows),
            "support_contact_rows": len(support_rows),
            "rod_graph_nodes": len(case.rod_model.nodes),
            "rod_graph_members": len(case.rod_model.members),
            "joint_specs": len(case.joint_specs),
            "actuator_motors": len(exported_specs),
            "foot_contact_geoms": len(LEG_ORDER),
            "distributed_mujoco_inertial_bodies": len(mass_assignments),
            "viewer_safe_topology_bodies": topology_body_count,
            "mujoco_contact_rows": case.contact_csv_result.rows,
        },
        "mass": {
            "model_mass_kg": float(frame_mass),
            "model_weight_n": float(frame_mass * GRAVITY_M_S2),
            "mass_source": "basic_motion MassModel.elements",
        },
        "contact_proxy": {
            "friction_coeff": DEFAULT_FOOT_FRICTION,
            "max_normal_force_n": float(max_force),
            "max_equilibrium_residual_n": float(max_residual),
            "residual_limit_fraction_of_weight": STATIC_RESIDUAL_FRACTION,
        },
        "mujoco_contact_loadcases": {
            "attempted": case.contact_csv_result.attempted,
            "mujoco_available": case.contact_csv_result.mujoco_available,
            "completed": case.contact_csv_result.completed,
            "steps": case.contact_csv_result.steps,
            "rows": case.contact_csv_result.rows,
            "max_contacts": case.contact_csv_result.max_contacts,
            "error": case.contact_csv_result.error,
        },
        "mujoco_smoke": {
            "attempted": case.smoke_result.attempted,
            "mujoco_available": case.smoke_result.mujoco_available,
            "completed": case.smoke_result.completed,
            "steps": case.smoke_result.steps,
            "final_time_s": float(case.smoke_result.final_time_s),
            "max_contacts": case.smoke_result.max_contacts,
            "min_root_z_m": case.smoke_result.min_root_z_m,
            "error": case.smoke_result.error,
        },
        "outputs": {
            "mujoco_xml": case.xml_path.name,
            "mujoco_mjcf": case.mjcf_path.name,
            "contact_loadcases": case.contact_csv_path.name,
            "quasi_static_contact_proxy": case.contact_proxy_csv_path.name,
            "fem_feedback_loadcases": case.fem_feedback_csv_path.name,
            "mujoco_smoke": case.mujoco_smoke_csv_path.name if case.smoke_result.completed else None,
        },
        "notes": [
            "The MuJoCo XML is a rough whole-body model built from the FEM rod graph and IK control pose.",
            "The default viewer body tree is emitted from a data topology tree, not hand-written nested XML calls.",
            "Viewer-safe waist, leg, neck, and head controls are wired to articulated visible geometry.",
            "The viewer entry uses MuJoCo gravity plus foot contact geoms, not invisible foot-pin equalities.",
            "Visible structural capsules are collision-enabled; geometry is still coarse rods, not CAD solids.",
            "Actuator controls are torque commands through MuJoCo motor actuators, not position-servo targets.",
            "contact_loadcases.csv is sampled from MuJoCo contact forces; quasi_static_contact_proxy.csv keeps the analytic support-force proxy.",
            "FEM feedback rows are candidate ground reactions; they are not automatically applied by FEM.",
        ],
    }


def write_summary(case: MujocoCase) -> None:
    with case.summary_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(summary_dict(case), handle, sort_keys=False)


def build_mujoco_case(
    description: DogDescription,
    catalog: basic_motion.PhysicalCatalog,
    out_dir: Path,
    primitive: str,
    frame_count: int,
    duration_s: float,
    waist_yaw_deg: float,
    waist_pitch_deg: float,
    swing_leg: str,
    step_length_m: float,
    step_height_m: float,
    min_torque_margin: float,
    min_joint_limit_margin_deg: float,
    ik_tolerance_m: float,
    friction_coeff: float,
    run_mujoco: bool,
    mujoco_duration_s: float,
) -> MujocoCase:
    ik_case = ik.build_ik_case(
        description,
        catalog,
        out_dir=out_dir / "ik_source",
        primitive=primitive,
        frame_count=frame_count,
        duration_s=duration_s,
        waist_yaw_deg=waist_yaw_deg,
        waist_pitch_deg=waist_pitch_deg,
        swing_leg=swing_leg,
        step_length_m=step_length_m,
        step_height_m=step_height_m,
        min_torque_margin=min_torque_margin,
        min_joint_limit_margin_deg=min_joint_limit_margin_deg,
        ik_tolerance_m=ik_tolerance_m,
    )
    first_model = ik_case.frames[0].model
    rod_model = rods.build_whole_body_rod_model(first_model)
    joint_specs = build_joint_specs(description, catalog, ik_case.frames[0])
    contact_rows = build_contact_rows(ik_case, friction_coeff)
    case = MujocoCase(
        primitive=primitive,
        ik_case=ik_case,
        rod_model=rod_model,
        joint_specs=joint_specs,
        contact_rows=contact_rows,
        out_dir=out_dir,
        xml_path=out_dir / "mujoco_model.xml",
        mjcf_path=out_dir / "mujoco_model.mjcf",
        contact_csv_path=out_dir / "contact_loadcases.csv",
        contact_proxy_csv_path=out_dir / "quasi_static_contact_proxy.csv",
        fem_feedback_csv_path=out_dir / "fem_feedback_loadcases.csv",
        summary_path=out_dir / "mujoco_mujoco_contact_summary.yaml",
        mujoco_smoke_csv_path=out_dir / "mujoco_smoke.csv",
        contact_csv_result=MujocoContactCsvResult(attempted=False, mujoco_available=False, completed=False),
        smoke_result=MujocoSmokeResult(attempted=False, mujoco_available=False, completed=False),
    )
    write_mujoco_xml(case, description, catalog, friction_coeff, DEFAULT_FOOT_RADIUS_M)
    contact_csv_result = write_mujoco_contact_csv(case.xml_path, case.contact_csv_path, mujoco_duration_s)
    write_contact_csv(contact_rows, case.contact_proxy_csv_path)
    write_fem_feedback_csv(contact_rows, case.fem_feedback_csv_path)

    smoke = (
        run_mujoco_smoke(case.xml_path, case.mujoco_smoke_csv_path, mujoco_duration_s)
        if run_mujoco
        else MujocoSmokeResult(attempted=False, mujoco_available=False, completed=False)
    )
    case = MujocoCase(
        primitive=case.primitive,
        ik_case=case.ik_case,
        rod_model=case.rod_model,
        joint_specs=case.joint_specs,
        contact_rows=case.contact_rows,
        out_dir=case.out_dir,
        xml_path=case.xml_path,
        mjcf_path=case.mjcf_path,
        contact_csv_path=case.contact_csv_path,
        contact_proxy_csv_path=case.contact_proxy_csv_path,
        fem_feedback_csv_path=case.fem_feedback_csv_path,
        summary_path=case.summary_path,
        mujoco_smoke_csv_path=case.mujoco_smoke_csv_path,
        contact_csv_result=contact_csv_result,
        smoke_result=smoke,
    )
    write_summary(case)
    return case


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--description", type=Path, default=DEFAULT_DESCRIPTION_PATH)
    parser.add_argument("--materials", type=Path, default=basic_motion.DEFAULT_MATERIALS_PATH)
    parser.add_argument("--actuators", type=Path, default=basic_motion.DEFAULT_ACTUATORS_PATH)
    parser.add_argument("--batteries", type=Path, default=basic_motion.DEFAULT_BATTERIES_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--primitive", choices=("stand", "crawl_step"), default="stand")
    parser.add_argument("--frame-count", type=int, default=5)
    parser.add_argument("--duration-s", type=float, default=1.0)
    parser.add_argument("--waist-yaw-deg", type=float, default=0.0)
    parser.add_argument("--waist-pitch-deg", type=float, default=0.0)
    parser.add_argument("--swing-leg", choices=LEG_ORDER, default="front_left")
    parser.add_argument("--step-length-m", type=float, default=0.040)
    parser.add_argument("--step-height-m", type=float, default=0.025)
    parser.add_argument("--min-torque-margin", type=float, default=1.0)
    parser.add_argument("--min-joint-limit-margin-deg", type=float, default=1.0)
    parser.add_argument("--ik-tolerance-m", type=float, default=1e-4)
    parser.add_argument("--foot-friction", type=float, default=DEFAULT_FOOT_FRICTION)
    parser.add_argument("--run-mujoco", action="store_true")
    parser.add_argument("--mujoco-duration-s", type=float, default=0.05)
    return parser


def load_inputs(args: argparse.Namespace) -> tuple[DogDescription, basic_motion.PhysicalCatalog]:
    description = load_dog_description(args.description)
    catalog = basic_motion.load_catalog(args.materials, args.actuators, args.batteries, **description.catalog_selection())
    return description, catalog


def main(argv: Iterable[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    description, catalog = load_inputs(args)
    case = build_mujoco_case(
        description,
        catalog,
        out_dir=args.out_dir,
        primitive=args.primitive,
        frame_count=args.frame_count,
        duration_s=args.duration_s,
        waist_yaw_deg=args.waist_yaw_deg,
        waist_pitch_deg=args.waist_pitch_deg,
        swing_leg=args.swing_leg,
        step_length_m=args.step_length_m,
        step_height_m=args.step_height_m,
        min_torque_margin=args.min_torque_margin,
        min_joint_limit_margin_deg=args.min_joint_limit_margin_deg,
        ik_tolerance_m=args.ik_tolerance_m,
        friction_coeff=args.foot_friction,
        run_mujoco=args.run_mujoco,
        mujoco_duration_s=args.mujoco_duration_s,
    )
    summary = summary_dict(case)
    print(f"wrote MuJoCo/contact outputs to {case.out_dir}")
    print(f"mujoco xml: {case.xml_path.name}")
    print(f"mujoco mjcf: {case.mjcf_path.name}")
    print(f"contact loadcases: {case.contact_csv_path.name}")
    print(f"quasi-static contact proxy: {case.contact_proxy_csv_path.name}")
    print(f"fem feedback loadcases: {case.fem_feedback_csv_path.name}")
    print(f"frames: {summary['counts']['frames']}")
    print(f"static contact solvable frames: {summary['counts']['static_contact_solvable_frames']}")
    print(f"joint actuators exported: {summary['counts']['actuator_motors']}")
    print(f"mujoco contact rows: {summary['counts']['mujoco_contact_rows']}")
    print(f"max normal force N: {summary['contact_proxy']['max_normal_force_n']:.6g}")
    if case.smoke_result.attempted:
        print(
            "mujoco smoke: "
            f"available={case.smoke_result.mujoco_available} "
            f"completed={case.smoke_result.completed}"
        )
        if case.smoke_result.error:
            print(f"mujoco smoke error: {case.smoke_result.error}")
    else:
        print("mujoco smoke: not run; pass --run-mujoco to attempt optional solver smoke")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
