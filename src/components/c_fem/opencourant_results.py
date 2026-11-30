#!/usr/bin/env python3
"""Read an OpenCourant beam-deck time history: displacements, reactions, section stresses.

The deck's `/TH` groups are named by the constants below. Solver units are kg, mm, ms, so
forces are in kN, moments in kN·mm and stresses in kN/mm²; stresses are returned in MPa.

Section stresses use each member's circular section, solid or hollow, with outer radius r:

- normal stress at the outer fibre: F1/A ± sqrt(M2² + M3²)·r/I, the larger magnitude;
- shear stress: torsion at the outer fibre, M1·r/J with J = 2I, plus the transverse shear
  peak k·sqrt(F2² + F3²)/A, where k is 4/3 for a solid circle and rises to 2 for a thin
  tube. The two peaks sit at different points of the section, so their sum is an upper bound.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

from src.components.c_fem import opencourant_deck as beam_deck

TH_DISP_GROUP = "rod_motion_displacement"
TH_REAC_GROUP = "rod_motion_reaction"
TH_BEAM_GROUP = "rod_beam_section_resultants"
# Section resultants requested per beam element, in the order the history lists them.
BEAM_RESULTANTS = ("F1", "F2", "F3", "M1", "M2", "M3")
RADIOSS_FORCE_UNIT_TO_N = 1000.0
GLOBAL_HISTORY_COLUMNS = {
    "INTERNAL ENERGY",
    "KINETIC ENERGY",
    "EXTERNAL WORK",
    "PLASTIC WORK",
    "CONTACT ENERGY",
    "MASS",
    "TIME STEP",
}
STRAIN_SOURCE = "beam F/M outer-fiber strain"


def read_t01_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        headers = list(reader.fieldnames or [])
    if not rows:
        raise ValueError(f"no rows in {path}")
    return headers, rows


def numeric_column(rows: list[dict[str, str]], name: str, default: float = 0.0) -> np.ndarray:
    if name not in rows[0]:
        return np.full(len(rows), default, dtype=float)
    return np.array([float(row[name]) if row[name] else default for row in rows], dtype=float)


def var_number(header: str) -> int:
    match = re.search(r"var\s+(\d+)", header)
    return int(match.group(1)) if match else -1


def columns_for_node(headers: list[str], group_name: str, node_id: int, expected_count: int) -> list[str]:
    """The history columns of one entity (node or element id) of a `/TH` group, in variable order."""
    needle = re.compile(rf"{re.escape(group_name)}\s+{node_id}\s+.*var\s+\d+")
    cols = [header for header in headers if needle.search(header)]
    cols.sort(key=var_number)
    if len(cols) < expected_count:
        raise ValueError(f"expected {expected_count} {group_name} columns for node {node_id}, found {len(cols)}")
    return cols[:expected_count]


def parse_displacement_history(
    t01_csv: Path,
    node_ids: dict[str, int],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    headers, rows = read_t01_csv(t01_csv)
    global_history = {
        "time": numeric_column(rows, "time"),
        **{name: numeric_column(rows, name) for name in GLOBAL_HISTORY_COLUMNS},
    }
    displacements: dict[str, np.ndarray] = {}
    reactions: dict[str, np.ndarray] = {}
    for node_name, node_id in node_ids.items():
        disp_cols = columns_for_node(headers, TH_DISP_GROUP, node_id, 3)
        reac_cols = columns_for_node(headers, TH_REAC_GROUP, node_id, 3)
        displacements[node_name] = np.array([[float(row[col]) for col in disp_cols] for row in rows], dtype=float)
        reactions[node_name] = np.array([[float(row[col]) for col in reac_cols] for row in rows], dtype=float)
    return global_history, displacements, reactions


def beam_element_key(item: beam_deck.BeamDeckMember) -> str:
    return f"{item.member.name}_elem_{item.beam_id:04d}"


def element_radius_mm(item: beam_deck.BeamDeckMember) -> float:
    """Outer radius of the element's section, where bending and torsion stresses peak."""
    return item.section.outer_radius_mm


def parse_beam_resultant_history(t01_csv: Path, deck: beam_deck.BeamDeck) -> dict[str, dict[str, np.ndarray]]:
    """Per element: the history of each section resultant in `BEAM_RESULTANTS`, in solver units."""
    headers, rows = read_t01_csv(t01_csv)
    resultants: dict[str, dict[str, np.ndarray]] = {}
    for item in deck.members:
        cols = columns_for_node(headers, TH_BEAM_GROUP, item.beam_id, len(BEAM_RESULTANTS))
        resultants[beam_element_key(item)] = {
            name: np.array([float(row[col]) for row in rows], dtype=float)
            for name, col in zip(BEAM_RESULTANTS, cols)
        }
    return resultants


def normal_stress_history(
    deck: beam_deck.BeamDeck,
    resultants: dict[str, dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Per element: signed normal stress (MPa) at the outer fibre where its magnitude is largest."""
    stresses_mpa: dict[str, np.ndarray] = {}
    for item in deck.members:
        values = resultants[beam_element_key(item)]
        axial = values["F1"] / item.area_mm2
        bending = element_radius_mm(item) * np.sqrt(
            (values["M2"] / item.iyy_mm4) ** 2
            + (values["M3"] / item.izz_mm4) ** 2
        )
        tension, compression = axial + bending, axial - bending
        governing = np.where(np.abs(tension) >= np.abs(compression), tension, compression)
        stresses_mpa[beam_element_key(item)] = governing * RADIOSS_FORCE_UNIT_TO_N
    return stresses_mpa


def shear_stress_history(
    deck: beam_deck.BeamDeck,
    resultants: dict[str, dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Per element: upper bound of the shear stress magnitude (MPa), torsion plus transverse shear."""
    stresses_mpa: dict[str, np.ndarray] = {}
    for item in deck.members:
        values = resultants[beam_element_key(item)]
        torsion = np.abs(values["M1"]) * element_radius_mm(item) / item.ixx_mm4
        transverse = item.section.transverse_shear_factor * np.hypot(values["F2"], values["F3"]) / item.area_mm2
        stresses_mpa[beam_element_key(item)] = (torsion + transverse) * RADIOSS_FORCE_UNIT_TO_N
    return stresses_mpa


def load_beam_resultant_strains(t01_csv: Path, deck: beam_deck.BeamDeck) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Per element: outer-fibre normal stress (MPa) and strain histories."""
    stresses_mpa = normal_stress_history(deck, parse_beam_resultant_history(t01_csv, deck))
    youngs_mpa = deck.material.youngs_modulus_pa * 1.0e-6
    return stresses_mpa, {name: values / youngs_mpa for name, values in stresses_mpa.items()}


def load_beam_shear_stresses(t01_csv: Path, deck: beam_deck.BeamDeck) -> dict[str, np.ndarray]:
    """Per element: shear stress history (MPa)."""
    return shear_stress_history(deck, parse_beam_resultant_history(t01_csv, deck))


def initial_coords_mm(deck: beam_deck.BeamDeck) -> dict[str, np.ndarray]:
    return {name: np.array(xyz_m, dtype=float) * beam_deck.RADIOSS_LENGTH_SCALE for name, xyz_m in deck.node_xyz_m.items()}


def current_coords_mm(
    deck: beam_deck.BeamDeck,
    displacements: dict[str, np.ndarray],
    frame_idx: int,
) -> dict[str, np.ndarray]:
    initial = initial_coords_mm(deck)
    return {name: xyz + displacements[name][frame_idx] for name, xyz in initial.items()}


def result_metrics(
    displacements: dict[str, np.ndarray],
    reactions: dict[str, np.ndarray],
    element_strains: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Per time-history frame: peak displacement, peak fibre strains and summed node reactions."""
    strains = np.array(list(element_strains.values()))
    return {
        "max_disp": np.max([np.linalg.norm(values, axis=1) for values in displacements.values()], axis=0),
        "max_tension_strain": np.maximum(strains.max(axis=0), 0.0),
        "max_compression_strain": np.minimum(strains.min(axis=0), 0.0),
        "max_abs_strain": np.abs(strains).max(axis=0),
        "reaction_sum": np.sum([np.linalg.norm(values, axis=1) for values in reactions.values()], axis=0),
    }
