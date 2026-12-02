#!/usr/bin/env python3
"""Basic motion mass, COM, inertia, and free-space torque estimates.

It turns the current linkage geometry into structured mass elements and representative
free-space inertial torque estimates so design iterations have a single place to update mass
and actuator margin. Purchased parts take their mass from the vendor lists. Structural parts
take mass, centre of mass and inertia from their STEP solids (`structure_geometry`), which
are drawn in the reference pose and move rigidly with the link each belongs to.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode
from src.components.z_common.dog_description import DEFAULT_DESCRIPTION_PATH, DogDescription, load_dog_description
from src.components.z_common.knee_spring import KneeSpring, knee_bend_rad, knee_spring_from_mapping
from src.components.z_common.endpoint_geometry import LEG_ORDER, RobotGeometry, foot_points, waist_joint_points
from src.components.z_common import structure_geometry


DEFAULT_MATERIALS_PATH = Path(__file__).resolve().parents[3] / "vendor/components/material/lists.md"
DEFAULT_ACTUATORS_PATH = Path(__file__).resolve().parents[3] / "vendor/components/joint/lists.md"
DEFAULT_ELECTRONICS_PATH = Path(__file__).resolve().parents[3] / "vendor/components/electronics/lists.md"
DEFAULT_BATTERIES_PATH = Path(__file__).resolve().parents[3] / "vendor/components/battery/lists.md"


@dataclass(frozen=True)
class Material:
    name: str
    density_kg_m3: float
    properties: Mapping[str, Any]


@dataclass(frozen=True)
class Actuator:
    name: str
    mass_kg: float
    driver_mass_kg: float
    continuous_torque_nm: float
    max_torque_nm: float
    properties: Mapping[str, Any]


@dataclass(frozen=True)
class Battery:
    """One battery in its slot. `feeds` names the load groups it powers: `electronics`, or
    `actuators_<V>v` for the actuators whose joint-list nominal voltage is V."""

    slot: str
    name: str
    mass_kg: float
    mount_frame: str
    placement_m: np.ndarray
    feeds: tuple[str, ...]
    properties: Mapping[str, Any]


@dataclass(frozen=True)
class ElectronicsItem:
    """One mounted electronics part. `name` is the instance (two cameras are two instances);
    `item` is its row in the electronics list."""

    name: str
    item: str
    mass_kg: float
    mount_frame: str
    placement_m: np.ndarray
    properties: Mapping[str, Any]


@dataclass(frozen=True)
class Tendon:
    """Cable drive between an actuator and the joint it moves.

    `loop` is a closed pull-pull loop: it transmits torque in both directions with ratio
    joint_pulley_radius / spool_radius. Cable tension = joint torque / joint_pulley_radius.
    """

    joint_type: str
    joint_pulley_radius_m: float
    spool_radius_m: float
    routing: str

    @property
    def ratio(self) -> float:
        """Joint torque per unit actuator torque."""
        return self.joint_pulley_radius_m / self.spool_radius_m


def tendons_from_mapping(raw: Mapping[str, Mapping[str, Any]]) -> dict[str, Tendon]:
    tendons = {}
    for joint_type, item in raw.items():
        label = f"tendons.{joint_type}"
        missing = [name for name in ("joint_pulley_radius_m", "spool_radius_m", "routing") if name not in item]
        if missing:
            raise ValueError(f"{label}: missing fields: {', '.join(missing)}")
        tendon = Tendon(joint_type, float(item["joint_pulley_radius_m"]), float(item["spool_radius_m"]),
                        str(item["routing"]).strip())
        if tendon.joint_pulley_radius_m <= 0.0 or tendon.spool_radius_m <= 0.0:
            raise ValueError(f"{label}: pulley and spool radii must be > 0")
        if tendon.routing != "loop":
            raise ValueError(f"{label}: routing {tendon.routing!r} is not supported; only 'loop' is modelled")
        tendons[joint_type] = tendon
    return tendons


@dataclass(frozen=True)
class PhysicalCatalog:
    materials: dict[str, Material]
    structural_material: str
    elastomer_material: str
    actuators: dict[str, Actuator]
    actuator_assignments: dict[str, str]
    batteries: list[Battery]
    electronics: list[ElectronicsItem]
    knee_springs: dict[str, KneeSpring]
    actuator_mounts: Mapping[str, float]
    tendons: Mapping[str, Tendon]


@dataclass(frozen=True)
class BodyPose:
    yaw_joint: np.ndarray
    pitch_joint: np.ndarray
    front_mid: np.ndarray
    rear_mid: np.ndarray
    front_forward: np.ndarray
    front_left: np.ndarray
    front_up: np.ndarray
    hips: dict[str, np.ndarray]
    bases: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class LegChain:
    hip: np.ndarray
    knee: np.ndarray
    toe_joint: np.ndarray
    solved_toe_endpoint: np.ndarray
    requested_toe_endpoint: np.ndarray
    ik_stretch_m: float
    # Rotations that carry the trunk's leg basis onto the thigh, the shank and the toe link.
    link_rotations: tuple[np.ndarray, np.ndarray, np.ndarray]

    @property
    def toe_endpoint(self) -> np.ndarray:
        return self.solved_toe_endpoint

    @property
    def target_residual_m(self) -> float:
        return float(np.linalg.norm(self.requested_toe_endpoint - self.solved_toe_endpoint))


@dataclass(frozen=True)
class HeadChain:
    body_anchor: np.ndarray
    neck_origin: np.ndarray
    hinge: np.ndarray
    upper_hinge: np.ndarray
    lower_hinge: np.ndarray
    upper_tip: np.ndarray
    lower_tip: np.ndarray


@dataclass(frozen=True)
class MassElement:
    name: str
    kind: str
    mass_kg: float
    com_m: np.ndarray
    material: str = ""
    leg: str | None = None
    distal_level: int | None = None
    notes: str = ""
    # Inertia tensor about the centre of mass, in world axes at this pose. Structural parts
    # carry it from their solids; the other elements are point masses.
    inertia_kg_m2: np.ndarray | None = None


@dataclass(frozen=True)
class MassModel:
    case_name: str
    geometry: RobotGeometry
    pose: BodyPose
    legs: dict[str, LegChain]
    head: HeadChain
    elements: list[MassElement]

    @property
    def total_mass_kg(self) -> float:
        return sum(element.mass_kg for element in self.elements)

    @property
    def com_m(self) -> np.ndarray:
        total = self.total_mass_kg
        if total <= 0.0:
            return np.zeros(3)
        weighted = sum((element.mass_kg * element.com_m for element in self.elements), start=np.zeros(3))
        return weighted / total

    @property
    def inertia_about_com_kg_m2(self) -> np.ndarray:
        com = self.com_m
        inertia = np.zeros((3, 3), dtype=float)
        for element in self.elements:
            r = element.com_m - com
            inertia += element.mass_kg * (float(np.dot(r, r)) * np.eye(3) - np.outer(r, r))
            if element.inertia_kg_m2 is not None:
                inertia += element.inertia_kg_m2
        return inertia


@dataclass(frozen=True)
class TorqueRow:
    case_name: str
    joint: str
    actuator: str
    required_torque_nm: float
    continuous_torque_nm: float
    max_torque_nm: float
    continuous_margin: float | None
    max_margin: float | None
    notes: str
    spring_torque_nm: float = 0.0
    # Cable-driven joints: torque the actuator must give, and the cable tension at the required
    # joint torque and at actuator stall. Direct-drive joints: actuator torque = joint torque, no cable.
    actuator_torque_nm: float = 0.0
    tendon_tension_n: float = 0.0
    tendon_stall_tension_n: float = 0.0


@dataclass(frozen=True)
class CaseRecord:
    case_name: str
    waist_yaw_deg: float
    waist_pitch_deg: float
    model: MassModel


@dataclass(frozen=True)
class BasicMotionAssumptions:
    foot_pad_mass_kg: float = 0.008
    joint_angular_accel_rad_s2: float = 10.0
    waist_angular_accel_rad_s2: float = 6.0
    neck_angular_accel_rad_s2: float = 8.0


def v3(x: float, y: float, z: float = 0.0) -> np.ndarray:
    return np.array([x, y, z], dtype=float)


def rot_z(theta: float) -> np.ndarray:
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def rotate_about_axis(vector: np.ndarray, axis: np.ndarray, theta: float) -> np.ndarray:
    axis = normalized(axis)
    c = math.cos(theta)
    s = math.sin(theta)
    return vector * c + np.cross(axis, vector) * s + axis * float(np.dot(axis, vector)) * (1.0 - c)


def axis_rotation(axis: np.ndarray, theta: float) -> np.ndarray:
    """The matrix of `rotate_about_axis`: it turns vectors by `theta` about `axis`."""
    return np.column_stack([rotate_about_axis(basis, axis, theta) for basis in np.eye(3)])


def normalized(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        return vector
    return vector / norm


def _component_rows(path: Path, id_column: str) -> dict[str, dict[str, str]]:
    """Read a single component table for this mass-model caller using markdown-it-py."""
    tree = SyntaxTreeNode(MarkdownIt("commonmark").enable("table").parse(Path(path).read_text()))
    tables = [node for node in tree.walk() if node.type == "table"]
    if len(tables) != 1:
        raise ValueError(f"{path}: expected exactly one component table")
    table = tables[0]
    columns = [cell.children[0].content for cell in table.children[0].children[0].children]
    if len(set(columns)) != len(columns):
        raise ValueError(f"{path}: duplicate column names")
    if id_column not in columns:
        raise ValueError(f"{path}: required column {id_column!r} is missing")
    records = {}
    for section in table.children:
        if section.type != "tbody":
            continue
        for row in section.children:
            record = dict(zip(columns, [cell.children[0].content for cell in row.children]))
            name = record[id_column].strip()
            if not name or name in records:
                raise ValueError(f"{path}: empty or duplicate component ID {name!r}")
            records[name] = record
    if not records:
        raise ValueError(f"{path}: no components found")
    return records


def as_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def required_mapping(parent: Mapping[str, Any], key: str, label: str) -> Mapping[str, Any]:
    if key not in parent:
        raise ValueError(f"{label}.{key} is required")
    return as_mapping(parent[key], f"{label}.{key}")


def required_float(parent: Mapping[str, Any], key: str, label: str) -> float:
    if key not in parent:
        raise ValueError(f"{label}.{key} is required")
    try:
        value = float(parent[key])
        if not math.isfinite(value):
            raise ValueError("non-finite number")
        return value
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}.{key} must be numeric") from exc


def placement_vector(parent: Mapping[str, Any], label: str) -> np.ndarray:
    placement = required_mapping(parent, "placement_m", label)
    return v3(
        required_float(placement, "x", f"{label}.placement_m"),
        required_float(placement, "y", f"{label}.placement_m"),
        required_float(placement, "z", f"{label}.placement_m"),
    )


# Frames a battery or an electronics part can be fixed to. `head` turns with both neck joints;
# its placement is local to the head hinge (x forward, y left, z up).
MOUNT_FRAMES = ("rear", "waist", "front", "head")


def mount_frame_value(parent: Mapping[str, Any], label: str) -> str:
    value = str(parent.get("mount_frame", "")).strip()
    if value not in MOUNT_FRAMES:
        raise ValueError(f"{label}.mount_frame must be one of {', '.join(MOUNT_FRAMES)}")
    return value


def load_materials(
    path: Path, *, structural_material: str | None = None, elastomer_material: str | None = None,
) -> tuple[dict[str, Material], str, str]:
    rows = _component_rows(path, "ID")
    materials = {
        name: Material(name=name, density_kg_m3=required_float(item, "density_kg_m3", f"{path}: {name}"), properties=item)
        for name, item in rows.items()
    }
    for field, value in [("structural_material", structural_material), ("elastomer_material", elastomer_material)]:
        if value is None:
            raise ValueError(f"{path}: {field} selection is required from the caller")
        if value not in materials:
            raise ValueError(f"{path}: {field} references unknown material {value!r}")
    return materials, structural_material, elastomer_material


def load_actuators(
    path: Path, *, assignments: Mapping[str, str] | None = None,
) -> tuple[dict[str, Actuator], dict[str, str]]:
    rows = _component_rows(path, "厂商/型号")
    actuators = {}
    for name, item in rows.items():
        label = f"{path}: {name}"
        # Keep original columns (including Sources), and explicitly convert grams to kg.
        mass = required_float(item, "重量 g", label) / 1000.0
        continuous = required_float(item, "额定/持续扭矩 N·m", label)
        peak = required_float(item, "峰值/最大扭矩 N·m", label)
        driver_mass = required_float(item, "driver_mass_kg", label)
        actuators[name] = Actuator(name=name, mass_kg=mass, driver_mass_kg=driver_mass,
                                   continuous_torque_nm=continuous, max_torque_nm=peak, properties=item)
    if assignments is None:
        raise ValueError(f"{path}: actuator assignments are required from the caller")
    missing = set(ACTUATOR_SLOTS) - assignments.keys()
    if missing:
        raise ValueError(f"{path}: missing actuator assignments: {', '.join(sorted(missing))}")
    unknown = assignments.keys() - set(ACTUATOR_SLOTS)
    if unknown:
        raise ValueError(f"{path}: unknown actuator slots: {', '.join(sorted(unknown))}")
    for joint, name in assignments.items():
        if name not in actuators:
            raise ValueError(f"{path}: assignment {joint!r} references unknown actuator {name!r}")
    return actuators, dict(assignments)


def load_battery_and_electronics(
    path: Path, *, battery_mounts: Mapping[str, Mapping[str, Any]] | None = None,
    electronics_path: Path = DEFAULT_ELECTRONICS_PATH,
    electronics_mounts: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[list[Battery], list[ElectronicsItem]]:
    battery_rows = _component_rows(path, "ID")
    electronics_rows = _component_rows(electronics_path, "ID")
    if not battery_mounts:
        raise ValueError(f"{path}: battery_mounts selection (slot -> name, mount_frame, placement_m, feeds) "
                         "is required from the caller")
    batteries = []
    for slot, mount in battery_mounts.items():
        label = f"{path}: battery slot {slot}"
        battery_name = str(mount.get("name", "")).strip()
        if battery_name not in battery_rows:
            raise ValueError(f"{label}: unknown battery {battery_name!r}")
        feeds = tuple(part.strip() for part in str(mount.get("feeds", "")).split(",") if part.strip())
        if not feeds:
            raise ValueError(f"{label}: feeds is required (the load groups this battery powers)")
        item = battery_rows[battery_name]
        batteries.append(Battery(slot=str(slot), name=battery_name, mass_kg=required_float(item, "mass_kg", label),
                                 mount_frame=mount_frame_value(mount, label),
                                 placement_m=placement_vector(mount, label), feeds=feeds, properties=item))
    if electronics_mounts is None:
        raise ValueError(f"{electronics_path}: electronics_mounts selection is required from the caller; pass {{}} for no electronics")
    electronics = []
    for name, mount in electronics_mounts.items():
        # An instance names its row with `item`; without it the instance name is the row.
        row_name = str(mount.get("item", name)).strip()
        if row_name not in electronics_rows:
            raise ValueError(f"{electronics_path}: unknown electronics component {row_name!r} (instance {name!r})")
        label = f"{electronics_path}: {name}"
        item = electronics_rows[row_name]
        electronics.append(ElectronicsItem(name=name, item=row_name, mass_kg=required_float(item, "mass_kg", label),
                                          mount_frame=mount_frame_value(mount, label),
                                          placement_m=placement_vector(mount, label), properties=item))
    return batteries, electronics


def load_catalog(
    materials_path: Path, actuators_path: Path, batteries_path: Path, *,
    structural_material: str | None = None, elastomer_material: str | None = None,
    actuator_assignments: Mapping[str, str] | None = None,
    battery_mounts: Mapping[str, Mapping[str, Any]] | None = None,
    electronics_path: Path = DEFAULT_ELECTRONICS_PATH,
    electronics_mounts: Mapping[str, Mapping[str, Any]] | None = None,
    knee_springs: Mapping[str, Mapping[str, Any]] | None = None,
    actuator_mounts: Mapping[str, float] | None = None,
    tendons: Mapping[str, Mapping[str, Any]] | None = None,
) -> PhysicalCatalog:
    if tendons is None:
        raise ValueError("tendons selection is required from the caller")
    if actuator_mounts is None:
        raise ValueError("actuator_mounts selection is required from the caller")
    if knee_springs is None:
        raise ValueError("knee_springs selection is required from the caller")
    springs = {side: knee_spring_from_mapping(_side, f"knee_spring.{side}") for side, _side in knee_springs.items()}
    if set(springs) != {"front", "rear"}:
        raise ValueError("knee_springs must define exactly 'front' and 'rear'")
    materials, structural, elastomer = load_materials(
        materials_path, structural_material=structural_material, elastomer_material=elastomer_material)
    actuators, assignments = load_actuators(actuators_path, assignments=actuator_assignments)
    batteries, electronics = load_battery_and_electronics(
        batteries_path, battery_mounts=battery_mounts,
        electronics_path=electronics_path, electronics_mounts=electronics_mounts)
    return PhysicalCatalog(materials=materials, structural_material=structural,
                           elastomer_material=elastomer, actuators=actuators,
                           actuator_assignments=assignments, batteries=batteries, electronics=electronics,
                           knee_springs=springs,
                           actuator_mounts={name: float(value) for name, value in actuator_mounts.items()},
                           tendons=tendons_from_mapping(tendons))


def robot_geometry(description: DogDescription) -> RobotGeometry:
    return RobotGeometry(**description.geometry.robot_geometry_kwargs())


def make_body_pose(g: RobotGeometry, body_z_m: float, waist_yaw_deg: float, waist_pitch_deg: float) -> BodyPose:
    waist_yaw_rad = math.radians(waist_yaw_deg)
    waist_pitch_rad = math.radians(waist_pitch_deg)
    yaw_xy, pitch_xy = waist_joint_points(g, waist_yaw_rad)
    # `body_z_m` is the hip height. The trunk has a fixed shape: the rear segment rises from
    # the waist to the hips, so the waist joints sit below the hip line.
    waist_z_m = body_z_m - g.rear_body_rise
    yaw_joint = v3(float(yaw_xy[0]), float(yaw_xy[1]), waist_z_m)
    pitch_joint = v3(float(pitch_xy[0]), float(pitch_xy[1]), waist_z_m)

    rear_forward = np.array([1.0, 0.0, 0.0])
    rear_left = np.array([0.0, 1.0, 0.0])
    rear_up = np.array([0.0, 0.0, 1.0])

    front_yaw = rot_z(waist_yaw_rad)
    front_forward_level = front_yaw @ np.array([1.0, 0.0, 0.0])
    front_left = front_yaw @ np.array([0.0, 1.0, 0.0])
    world_up = np.array([0.0, 0.0, 1.0])
    front_forward = normalized(
        front_forward_level * math.cos(waist_pitch_rad) + world_up * math.sin(waist_pitch_rad)
    )
    front_up = normalized(np.cross(front_forward, front_left))

    front_mid = pitch_joint + front_forward * g.front_body_length + front_up * g.front_body_rise
    rear_mid = yaw_joint - rear_forward * g.rear_body_length + rear_up * g.rear_body_rise
    hips: dict[str, np.ndarray] = {}
    bases: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name in LEG_ORDER:
        side = 1.0 if name.endswith("left") else -1.0
        if name.startswith("front"):
            outward = side * front_left
            hips[name] = front_mid + outward * g.hip_half_width
            bases[name] = (front_forward, outward, -front_up)
        else:
            outward = side * rear_left
            hips[name] = rear_mid + outward * g.hip_half_width
            bases[name] = (rear_forward, outward, -rear_up)

    return BodyPose(
        yaw_joint=yaw_joint,
        pitch_joint=pitch_joint,
        front_mid=front_mid,
        rear_mid=rear_mid,
        front_forward=front_forward,
        front_left=front_left,
        front_up=front_up,
        hips=hips,
        bases=bases,
    )


def leg_endpoint_targets(g: RobotGeometry) -> dict[str, np.ndarray]:
    foot_xy = foot_points(g, 0.0)
    return {name: v3(float(point[0]), float(point[1]), 0.0) for name, point in foot_xy.items()}


def leg_joint_axes(pose: BodyPose, leg_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Rotation axes of one leg: (hip abduction axis, pitch axis).

    Abduction is mirrored left/right, so a positive angle swings either leg outward. The pitch
    axis is shared by hip pitch, knee and toe, and is the same lateral axis on both sides, so
    left and right legs bend alike. Its sign differs between front and rear: a positive knee
    angle puts the front knee behind the hip (elbow-like) and the rear knee ahead of it.
    """
    forward, outward, down = pose.bases[leg_name]
    hip_ab_axis = normalized(np.cross(down, outward))
    knee_back = normalized(np.cross(down, forward))
    pitch_axis = knee_back if leg_name.startswith("front") else -knee_back
    return hip_ab_axis, pitch_axis


WORLD_DOWN = np.array([0.0, 0.0, -1.0])


def toe_ground_angle_rad(toe_joint: np.ndarray, toe_endpoint: np.ndarray) -> float:
    """Angle between the toe segment and the ground; positive when the tip is below the toe joint."""
    toe = np.asarray(toe_endpoint, float) - np.asarray(toe_joint, float)
    return math.asin(max(-1.0, min(1.0, float(toe @ WORLD_DOWN) / float(np.linalg.norm(toe)))))


def leg_angles_for_toe_target(
    description: DogDescription,
    pose: BodyPose,
    leg_name: str,
    toe_endpoint: np.ndarray,
) -> tuple[tuple[float, float, float, float], float]:
    """Joint angles (hip_ab, hip_pitch, knee_bend, toe_bend) that put the toe tip on the target.

    The leg has four joints and the tip position fixes three; the fourth is used to hold the
    toe segment at `viewer.stance_toe_angle_deg` to the ground, pointing forward. Returns the
    angles and the reach shortfall in metres (0 when the target is reachable).
    """
    hip = pose.hips[leg_name]
    forward, outward, down = pose.bases[leg_name]
    _hip_ab_axis, pitch_axis = leg_joint_axes(pose, leg_name)
    links = description.viewer.links
    upper, lower, toe = links.upper_m, links.lower_m, links.distal_endpoint_m
    offset = np.asarray(toe_endpoint, float) - hip

    # Every segment keeps the same outward component, so abduction follows from the lateral offset.
    lateral = float(offset @ outward) / (upper + lower + toe)
    if abs(lateral) > 0.95:
        raise ValueError(f"{leg_name}: toe target is too far sideways for the leg")
    hip_ab = math.asin(lateral)
    sagittal = math.cos(hip_ab)
    swing = np.cross(pitch_axis, down)      # direction a segment tilts towards for a positive pitch angle

    def direction(angle: float) -> np.ndarray:
        return lateral * outward + sagittal * (down * math.cos(angle) + swing * math.sin(angle))

    # Toe segment: fixed angle to the ground, tip ahead of the toe joint.
    a = sagittal * float(WORLD_DOWN @ down)
    b = sagittal * float(WORLD_DOWN @ swing)
    k = math.sin(math.radians(description.viewer.stance_toe_angle_deg)) - lateral * float(WORLD_DOWN @ outward)
    scale = math.hypot(a, b)
    if scale < 1e-9 or abs(k) > scale:
        raise ValueError(f"{leg_name}: the stance toe angle cannot be reached in this body pose")
    centre, spread = math.atan2(b, a), math.acos(k / scale)
    toe_angle = max((centre + spread, centre - spread), key=lambda angle: float(direction(angle) @ forward))
    toe_joint = np.asarray(toe_endpoint, float) - toe * direction(toe_angle)

    # Two-link solve for hip -> toe joint in the leg's sagittal coordinates.
    reach_vector = toe_joint - hip
    along_down, along_swing = float(reach_vector @ down), float(reach_vector @ swing)
    reach = math.hypot(along_down, along_swing) / sagittal
    min_reach, max_reach = abs(upper - lower) + 1e-9, upper + lower - 1e-9
    stretch = sagittal * (max(0.0, reach - max_reach) + max(0.0, min_reach - reach))
    reach = min(max(reach, min_reach), max_reach)
    knee_bend = math.pi - math.acos(max(-1.0, min(1.0, (upper * upper + lower * lower - reach * reach) / (2.0 * upper * lower))))
    hip_pitch = math.atan2(along_swing, along_down) - math.atan2(lower * math.sin(knee_bend), upper + lower * math.cos(knee_bend))
    toe_bend = math.remainder(toe_angle - (hip_pitch + knee_bend), 2.0 * math.pi)
    return (hip_ab, hip_pitch, knee_bend, toe_bend), stretch


def solve_leg_chain(
    description: DogDescription,
    pose: BodyPose,
    leg_name: str,
    toe_endpoint: np.ndarray,
) -> LegChain:
    """Leg chain for a toe-tip target, with the toe held at the stance angle to the ground."""
    angles, stretch = leg_angles_for_toe_target(description, pose, leg_name, toe_endpoint)
    chain = solve_leg_chain_from_angles(description, pose, leg_name, *angles, requested_toe_endpoint=toe_endpoint)
    return replace(chain, ik_stretch_m=stretch)


def solve_leg_chain_from_angles(
    description: DogDescription,
    pose: BodyPose,
    leg_name: str,
    hip_ab_rad: float,
    hip_pitch_rad: float,
    knee_bend_rad: float,
    toe_bend_rad: float,
    requested_toe_endpoint: np.ndarray | None = None,
) -> LegChain:
    hip = pose.hips[leg_name]
    forward, outward, down = pose.bases[leg_name]
    links = description.viewer.links

    hip_ab_axis, leg_pitch_axis = leg_joint_axes(pose, leg_name)

    upper_dir = rotate_about_axis(down, hip_ab_axis, hip_ab_rad)
    upper_dir = normalized(rotate_about_axis(upper_dir, leg_pitch_axis, hip_pitch_rad))
    knee = hip + upper_dir * links.upper_m

    lower_dir = normalized(rotate_about_axis(upper_dir, leg_pitch_axis, knee_bend_rad))
    toe_joint = knee + lower_dir * links.lower_m

    toe_dir = normalized(rotate_about_axis(lower_dir, leg_pitch_axis, toe_bend_rad))
    toe_endpoint = toe_joint + toe_dir * links.distal_endpoint_m

    # The same rotations as whole-link orientations, for whatever is fixed to each link.
    thigh = axis_rotation(leg_pitch_axis, hip_pitch_rad) @ axis_rotation(hip_ab_axis, hip_ab_rad)
    shank = axis_rotation(leg_pitch_axis, knee_bend_rad) @ thigh
    toe = axis_rotation(leg_pitch_axis, toe_bend_rad) @ shank

    return LegChain(
        hip=hip,
        knee=knee,
        toe_joint=toe_joint,
        solved_toe_endpoint=toe_endpoint,
        requested_toe_endpoint=toe_endpoint if requested_toe_endpoint is None else requested_toe_endpoint,
        ik_stretch_m=0.0,
        link_rotations=(thigh, shank, toe),
    )


def make_head_chain_from_angles(
    description: DogDescription,
    pose: BodyPose,
    neck_yaw: float,
    neck_pitch: float,
    claw_open: float,
) -> HeadChain:
    claw = description.viewer.head_claw

    base_forward = pose.front_forward
    base_left = pose.front_left
    up = pose.front_up
    yaw_forward = base_forward * math.cos(neck_yaw) + base_left * math.sin(neck_yaw)
    yaw_left = -base_forward * math.sin(neck_yaw) + base_left * math.cos(neck_yaw)
    forward = normalized(yaw_forward * math.cos(neck_pitch) + up * math.sin(neck_pitch))
    left = normalized(yaw_left)
    local_up = normalized(np.cross(forward, left))

    body_anchor = pose.front_mid
    neck_origin = body_anchor
    # The neck link has a fixed upward slant; the head stays aligned with the joint frame.
    neck_rest = math.radians(claw.neck_rest_pitch_deg)
    hinge = neck_origin + claw.neck_length_m * (forward * math.cos(neck_rest) + local_up * math.sin(neck_rest))
    upper_hinge = hinge + local_up * claw.hinge_half_gap_m
    lower_hinge = hinge - local_up * claw.hinge_half_gap_m
    upper_tip = upper_hinge + claw.jaw_length_m * (forward * math.cos(claw_open) + local_up * math.sin(claw_open))
    lower_tip = lower_hinge + claw.jaw_length_m * (forward * math.cos(claw_open) - local_up * math.sin(claw_open))
    return HeadChain(
        body_anchor=body_anchor,
        neck_origin=neck_origin,
        hinge=hinge,
        upper_hinge=upper_hinge,
        lower_hinge=lower_hinge,
        upper_tip=upper_tip,
        lower_tip=lower_tip,
    )


def make_head_chain(description: DogDescription, pose: BodyPose) -> HeadChain:
    ranges = description.joint_ranges
    return make_head_chain_from_angles(
        description,
        pose,
        math.radians(ranges["neck_yaw"].bias_deg),
        math.radians(ranges["neck_pitch"].bias_deg),
        math.radians(ranges["head_claw"].bias_deg),
    )


@dataclass(frozen=True)
class StructurePart:
    """One structural part: the stem of its STEP file and the mass element it becomes.

    The stem is also the name of the rod-graph member the part spans.
    """

    name: str
    element: str
    leg: str | None = None
    distal_level: int | None = None


def structure_parts() -> tuple[StructurePart, ...]:
    parts = [
        StructurePart("front_body_spine", "front_body_shell"),
        StructurePart("rear_body_spine", "rear_body_shell"),
        StructurePart("waist_yaw_pitch", "waist_link_shell"),
        StructurePart("head_neck", "neck_link"),
        StructurePart("head_upper_hinge_mount", "head_upper_hinge_mount"),
        StructurePart("head_lower_hinge_mount", "head_lower_hinge_mount"),
        StructurePart("head_upper_jaw", "upper_claw_jaw"),
        StructurePart("head_lower_jaw", "lower_claw_jaw"),
    ]
    for leg in LEG_ORDER:
        parts.extend([
            # The hip cross-link is part of the trunk, so it carries no leg tag.
            StructurePart(f"{leg}_hip_cross", f"{leg}_hip_cross"),
            StructurePart(f"{leg}_upper", f"{leg}_upper_link", leg, 1),
            StructurePart(f"{leg}_lower", f"{leg}_lower_link", leg, 2),
            StructurePart(f"{leg}_toe", f"{leg}_toe_link", leg, 3),
        ])
    return tuple(parts)


def structure_part_frames(
    pose: BodyPose,
    legs: Mapping[str, LegChain],
    head: HeadChain,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per structural part: the origin and orientation of the link it is fixed to.

    The orientation's columns are three orthonormal directions that turn with the link. A
    point fixed to the link keeps its coordinates in this frame at every pose.
    """
    world_up = np.array([0.0, 0.0, 1.0])
    rear = np.eye(3)
    front = np.column_stack([pose.front_forward, pose.front_left, pose.front_up])
    # The waist link turns with the yaw joint only; the pitch axis is its lateral direction.
    waist = np.column_stack([np.cross(pose.front_left, world_up), pose.front_left, world_up])
    frames = {
        "rear_body_spine": (pose.yaw_joint, rear),
        "waist_yaw_pitch": (pose.yaw_joint, waist),
        "front_body_spine": (pose.pitch_joint, front),
    }
    for leg, chain in legs.items():
        is_front = leg.startswith("front")
        frames[f"{leg}_hip_cross"] = (pose.pitch_joint if is_front else pose.yaw_joint, front if is_front else rear)
        basis = np.column_stack(pose.bases[leg])
        thigh, shank, toe = chain.link_rotations
        frames[f"{leg}_upper"] = (chain.hip, thigh @ basis)
        frames[f"{leg}_lower"] = (chain.knee, shank @ basis)
        frames[f"{leg}_toe"] = (chain.toe_joint, toe @ basis)

    head_basis = head_frame(head)
    head_left = head_basis[:, 1]
    frames["head_neck"] = (head.neck_origin, head_basis)
    frames["head_upper_hinge_mount"] = (head.hinge, head_basis)
    frames["head_lower_hinge_mount"] = (head.hinge, head_basis)
    for name, hinge, tip in (("head_upper_jaw", head.upper_hinge, head.upper_tip),
                             ("head_lower_jaw", head.lower_hinge, head.lower_tip)):
        along = normalized(tip - hinge)
        frames[name] = (hinge, np.column_stack([along, head_left, np.cross(along, head_left)]))
    return frames


def reference_chains(description: DogDescription) -> tuple[RobotGeometry, BodyPose, dict[str, LegChain], HeadChain]:
    """The reference pose, in which the structure's STEP solids are drawn: the waist at its
    bias angles, the feet on their stance targets, the head at its bias angles."""
    g = robot_geometry(description)

    def bias_deg(joint: str) -> float:
        item = description.joint_ranges[joint]
        return max(item.min_deg, min(item.max_deg, item.bias_deg))

    pose = make_body_pose(g, description.viewer.body_z_m, bias_deg("waist_yaw"), bias_deg("waist_pitch"))
    targets = leg_endpoint_targets(g)
    legs = {name: solve_leg_chain(description, pose, name, targets[name]) for name in LEG_ORDER}
    return g, pose, legs, make_head_chain(description, pose)


# Per description object: the solids it was computed from, and each part's volume, centroid
# and second moments in its link frame. Reading the STEP files is slow, and the mass model is
# rebuilt at every pose, so this is done once.
_STRUCTURE_LOCAL: dict[int, tuple[DogDescription, Any, dict[str, tuple[float, np.ndarray, np.ndarray]]]] = {}


def structure_local_properties(description: DogDescription) -> dict[str, tuple[float, np.ndarray, np.ndarray]]:
    """Per structural part: volume (m³), and centroid (m) and second moments (m⁵) in the
    frame of the link the part is fixed to. These do not change with the pose."""
    parts = structure_parts()
    solids = structure_geometry.read_solids(description.build.structure_geometry_dir, {part.name for part in parts})
    cached = _STRUCTURE_LOCAL.get(id(description))
    if cached is not None and cached[0] is description and cached[1] is solids:
        return cached[2]
    _g, pose, legs, head = reference_chains(description)
    frames = structure_part_frames(pose, legs, head)
    local = {}
    for part in parts:
        origin, orientation = frames[part.name]
        solid = solids[part.name]
        local[part.name] = (
            solid.volume_m3,
            orientation.T @ (solid.centroid_m - origin),
            orientation.T @ solid.second_moments_m5 @ orientation,
        )
    _STRUCTURE_LOCAL[id(description)] = (description, solids, local)
    return local


def structure_elements(
    description: DogDescription,
    structural: Material,
    pose: BodyPose,
    legs: Mapping[str, LegChain],
    head: HeadChain,
) -> dict[str, MassElement]:
    """The structural parts as mass elements at this pose, by element name."""
    local = structure_local_properties(description)
    frames = structure_part_frames(pose, legs, head)
    elements = {}
    for part in structure_parts():
        volume, centroid, second_moments = local[part.name]
        origin, orientation = frames[part.name]
        elements[part.element] = MassElement(
            name=part.element,
            kind="structure",
            mass_kg=structural.density_kg_m3 * volume,
            com_m=origin + orientation @ centroid,
            material=structural.name,
            leg=part.leg,
            distal_level=part.distal_level,
            notes=f"solid {part.name}.step",
            inertia_kg_m2=structural.density_kg_m3 * (orientation @ second_moments @ orientation.T),
        )
    return elements


def add_actuator_element(
    elements: list[MassElement],
    catalog: PhysicalCatalog,
    joint_type: str,
    name: str,
    position: np.ndarray,
    leg: str | None = None,
    distal_level: int | None = None,
) -> None:
    actuator = actuator_for_joint(catalog, joint_type if leg is None else f"{leg}_{joint_type}")
    actuator_name = actuator.name
    total_mass = actuator.mass_kg + actuator.driver_mass_kg
    elements.append(
        MassElement(
            name=name,
            kind="actuator",
            mass_kg=total_mass,
            com_m=position,
            leg=leg,
            distal_level=distal_level,
            notes=f"{actuator_name}; includes driver mass",
        )
    )


def actuator_envelope_size(actuator: Actuator) -> tuple[str, tuple[float, ...]]:
    """Envelope from the joint list: cylinder = (diameter, length), box = (length, width, height), in m."""
    shape = str(actuator.properties.get("envelope_shape", "")).strip()
    raw = str(actuator.properties.get("envelope_size_mm", "")).strip()
    try:
        size = tuple(float(part) / 1000.0 for part in raw.split("x"))
    except ValueError as exc:
        raise ValueError(f"{actuator.name}: envelope_size_mm {raw!r} is not numeric") from exc
    if (shape, len(size)) not in {("cylinder", 2), ("box", 3)} or min(size) <= 0.0:
        raise ValueError(f"{actuator.name}: unsupported envelope {shape!r} {raw!r}")
    return shape, size


def envelope_half_extent_m(shape: str, size_m: tuple[float, ...], across_long_axis: bool) -> float:
    if shape == "cylinder":
        return 0.5 * (size_m[0] if across_long_axis else size_m[1])
    return 0.5 * (max(size_m[1], size_m[2]) if across_long_axis else size_m[0])


@dataclass(frozen=True)
class ActuatorPlacement:
    """Where one actuator sits in the current pose: envelope centre and orientation."""

    joint: str
    joint_type: str
    shape: str
    size_m: tuple[float, ...]
    center_m: np.ndarray
    long_axis: np.ndarray
    side_axis: np.ndarray


def actuator_placements(
    catalog: PhysicalCatalog,
    pose: BodyPose,
    legs: Mapping[str, LegChain],
    head: HeadChain,
) -> dict[str, ActuatorPlacement]:
    """Place every actuator. The motor is off the joint axis wherever a tendon can reach:

    - hip pitch: on the hip, axis lateral, hanging outboard of the leg plane;
    - hip abduction: inside the trunk, lying fore-aft between the hip and the waist, clear of
      the hip pitch actuator by `hip_ab_gap_m`;
    - knee: on the thigh at `knee_along_thigh`; toe: on the shank at `toe_along_shank`;
    - waist yaw / pitch: on their joints; neck yaw: inside the front trunk behind the neck base;
    - neck pitch: on the neck link at `neck_pitch_along_neck`;
    - head claw: tendon-driven, in the front trunk under the neck yaw actuator.

    The mass model puts each actuator's mass at the centre returned here, and the MuJoCo export
    draws the envelope at the same place.
    """
    mounts = catalog.actuator_mounts
    for name in ("knee_along_thigh", "toe_along_shank"):
        if not 0.0 <= mounts[name] <= 1.0:
            raise ValueError(f"actuator_mounts.{name} must be between 0 and 1")
    if mounts["clearance_m"] < 0.0:
        raise ValueError("actuator_mounts.clearance_m must be >= 0")
    up = np.array([0.0, 0.0, 1.0])
    rear_left = np.array([0.0, 1.0, 0.0])
    result: dict[str, ActuatorPlacement] = {}

    def spec(joint: str) -> tuple[str, tuple[float, ...]]:
        return actuator_envelope_size(actuator_for_joint(catalog, joint))

    def place(joint: str, joint_type: str, center: np.ndarray, long_axis: np.ndarray, side_axis: np.ndarray) -> None:
        shape, size = spec(joint)
        result[joint] = ActuatorPlacement(joint, joint_type, shape, size, np.array(center, dtype=float),
                                          normalized(long_axis), normalized(side_axis))

    gap = mounts["clearance_m"]

    def place_on_link(joint: str, joint_type: str, center: np.ndarray, along: np.ndarray, outward: np.ndarray) -> None:
        """A box lies along the link, centred on it. A disc-shaped actuator sits flat against the
        outer side of the link, axis across: its inner face is on the leg plane, so the discs of
        a left and a right leg keep the full hip spacing between them."""
        shape, size = spec(joint)
        if shape == "cylinder":
            place(joint, joint_type, center + outward * (0.5 * size[1]), outward, along)
        else:
            place(joint, joint_type, center, along, outward)

    place("waist_yaw", "waist_yaw", pose.yaw_joint, up, rear_left)
    place("waist_pitch", "waist_pitch", pose.pitch_joint, pose.front_left, pose.front_forward)
    for leg in LEG_ORDER:
        # Front and rear legs may carry different actuators.
        pitch_shape, pitch_size = spec(f"{leg}_hip_pitch")
        ab_shape, ab_size = spec(f"{leg}_hip_ab")
        chain = legs[leg]
        forward, outward, _down = pose.bases[leg]
        toward_waist = -forward if leg.startswith("front") else forward
        place(f"{leg}_hip_pitch", "hip_pitch",
              chain.hip + outward * envelope_half_extent_m(pitch_shape, pitch_size, False), outward, forward)
        # Inside the trunk, wholly inboard of the leg plane (half a clearance from it, which
        # leaves the rest of the hip spacing between the left and the right one), and far enough
        # toward the waist to stay clear of the hip pitch actuator however the leg is abducted.
        if ab_shape != "box":
            raise ValueError("the hip abduction actuator is expected to have a box envelope")
        place(f"{leg}_hip_ab", "hip_ab",
              chain.hip
              + toward_waist * (envelope_half_extent_m(pitch_shape, pitch_size, True) + gap + 0.5 * ab_size[0])
              - outward * (0.5 * ab_size[1] + 0.5 * gap),
              toward_waist, outward)
        place_on_link(f"{leg}_knee_bend", "knee_bend",
                      chain.hip + (chain.knee - chain.hip) * mounts["knee_along_thigh"], chain.knee - chain.hip, outward)
        place_on_link(f"{leg}_toe_bend", "toe_bend",
                      chain.knee + (chain.toe_joint - chain.knee) * mounts["toe_along_shank"],
                      chain.toe_joint - chain.knee, outward)
    # The front trunk is stacked at the neck base, on the centre line: the head claw actuator
    # below the hip abduction actuators, the neck yaw actuator above them, both fixed to the
    # trunk; the neck pitch actuator rides on the yaw link, on the yaw axis above the stack, so it
    # turns in place and sweeps nothing.
    yaw_shape, yaw_size = spec("neck_yaw")
    claw_shape, claw_size = spec("head_claw")
    pitch_shape, pitch_size = spec("neck_pitch")
    front_ab_shape, front_ab_size = spec("front_left_hip_ab")
    if {claw_shape, yaw_shape, pitch_shape, front_ab_shape} != {"box"}:
        raise ValueError("the front trunk stack expects box envelopes for the head_claw, neck_yaw, "
                         "neck_pitch and front hip_ab actuators")
    yaw_centre_up = 0.5 * front_ab_size[2] + gap + 0.5 * yaw_size[2]
    place("neck_yaw", "neck_yaw",
          head.neck_origin - pose.front_forward * (0.5 * yaw_size[0]) + pose.front_up * yaw_centre_up,
          pose.front_forward, pose.front_left)
    place("neck_pitch", "neck_pitch",
          head.neck_origin + pose.front_up * (yaw_centre_up + 0.5 * yaw_size[2] + gap + 0.5 * pitch_size[2]),
          pose.front_forward, pose.front_left)
    place("head_claw", "head_claw",
          head.neck_origin - pose.front_forward * (0.5 * claw_size[0])
          - pose.front_up * (0.5 * front_ab_size[2] + gap + 0.5 * claw_size[2]),
          pose.front_forward, pose.front_left)
    return result


def front_rear_actuator_clearance_m(placements: Mapping[str, ActuatorPlacement]) -> float:
    """Smallest gap between an actuator on a front leg and one on the rear leg of the same side.

    These are the envelopes that joint limits alone cannot keep apart: a front leg swung back
    meets a rear leg swung forward. Each envelope is taken as its bounding sphere, so the gap is
    on the safe side by a few millimetres. Negative means they may overlap.
    """
    def radius(placement: ActuatorPlacement) -> float:
        return 0.5 * math.sqrt(sum(value * value for value in placement.size_m))

    smallest = math.inf
    for side in ("left", "right"):
        for front_joint in ("knee_bend", "toe_bend"):
            for rear_joint in ("knee_bend", "toe_bend"):
                front = placements[f"front_{side}_{front_joint}"]
                rear = placements[f"rear_{side}_{rear_joint}"]
                gap = float(np.linalg.norm(front.center_m - rear.center_m)) - radius(front) - radius(rear)
                smallest = min(smallest, gap)
    return smallest


@dataclass(frozen=True)
class ActuatorElectrical:
    """Electrical side of an actuator, from the joint list.

    Current is proportional to torque: the peak current gives the peak torque. The winding loss
    is I^2 R, with the vendor's phase resistance when the list has one; otherwise R is taken so
    that the peak current is the stall current at the nominal voltage (a brushed-servo model).
    `idle_current_a` is None when the vendor gives no figure.
    """

    name: str
    nominal_voltage_v: float
    torque_constant_nm_per_a: float
    resistance_ohm: float
    idle_current_a: float | None

    def power_w(self, torque_nm: float, speed_rad_s: float) -> float:
        """Electrical power drawn at this torque and speed. Nothing is fed back when braking."""
        current = abs(torque_nm) / self.torque_constant_nm_per_a
        drive = max(current * current * self.resistance_ohm + torque_nm * speed_rad_s, 0.0)
        return drive + self.nominal_voltage_v * (self.idle_current_a or 0.0)


def actuator_electrical(actuator: Actuator) -> ActuatorElectrical:
    def number(column: str, required: bool) -> float | None:
        raw = str(actuator.properties.get(column, "")).strip()
        if raw in {"", "—", "-"}:
            if required:
                raise ValueError(f"{actuator.name}: joint list has no {column}; it is needed for the electrical model")
            return None
        try:
            return float(raw)
        except ValueError as exc:
            raise ValueError(f"{actuator.name}: {column} {raw!r} is not numeric") from exc

    voltage = number("nominal_voltage_v", True)
    peak_current = number("peak_current_a", True)
    if voltage <= 0.0 or peak_current <= 0.0:
        raise ValueError(f"{actuator.name}: nominal_voltage_v and peak_current_a must be > 0")
    resistance = number("winding_resistance_ohm", False)
    return ActuatorElectrical(
        name=actuator.name,
        nominal_voltage_v=voltage,
        torque_constant_nm_per_a=actuator.max_torque_nm / peak_current,
        resistance_ohm=resistance if resistance is not None else voltage / peak_current,
        idle_current_a=number("idle_current_a", False),
    )


def head_frame(head: HeadChain) -> np.ndarray:
    """Orientation of the head: columns are its forward, left and up directions. It turns with
    both neck joints; the hinge mounts and anything mounted in the `head` frame are fixed in it."""
    gap = head.upper_hinge - head.lower_hinge
    if float(np.linalg.norm(gap)) < 1e-9:
        raise ValueError("the head's hinge gap is zero, so the head has no defined up direction")
    up = normalized(gap)
    neck = head.hinge - head.neck_origin
    forward = normalized(neck - float(np.dot(neck, up)) * up)
    return np.column_stack([forward, np.cross(up, forward), up])


def mounted_payload_position(
    placement: np.ndarray,
    mount_frame: str,
    pose: BodyPose,
    g: RobotGeometry,
    body_z_m: float,
    head: HeadChain,
) -> tuple[np.ndarray, str]:
    world_up = v3(0.0, 0.0, 1.0)
    if mount_frame == "head":
        # Local to the head hinge: x forward, y left, z up.
        return head.hinge + head_frame(head) @ np.asarray(placement, dtype=float), "head"
    if mount_frame == "front":
        local = placement - v3(g.waist_joint_spacing, 0.0, body_z_m)
        return (
            pose.pitch_joint
            + pose.front_forward * float(local[0])
            + pose.front_left * float(local[1])
            + pose.front_up * float(local[2]),
            "front",
        )
    if mount_frame == "rear":
        local = placement - v3(0.0, 0.0, body_z_m)
        return pose.yaw_joint + v3(float(local[0]), float(local[1]), float(local[2])), "rear"

    local = placement - v3(0.0, 0.0, body_z_m)
    waist_forward = normalized(pose.pitch_joint - pose.yaw_joint)
    if float(np.linalg.norm(waist_forward)) < 1e-12:
        waist_forward = v3(1.0, 0.0, 0.0)
    waist_left = normalized(np.cross(world_up, waist_forward))
    return (
        pose.yaw_joint
        + waist_forward * float(local[0])
        + waist_left * float(local[1])
        + world_up * float(local[2]),
        "waist",
    )


def build_mass_model_from_chains(
    case_name: str,
    description: DogDescription,
    catalog: PhysicalCatalog,
    assumptions: BasicMotionAssumptions,
    pose: BodyPose,
    legs: dict[str, LegChain],
    head: HeadChain,
    geometry: RobotGeometry | None = None,
) -> MassModel:
    g = geometry or robot_geometry(description)
    structural = catalog.materials[catalog.structural_material]
    elastomer = catalog.materials[catalog.elastomer_material]

    structure = structure_elements(description, structural, pose, legs, head)

    elements = [
        structure["front_body_shell"],
        structure["rear_body_shell"],
        structure["waist_link_shell"],
    ]
    for battery in catalog.batteries:
        battery_com, battery_mount = mounted_payload_position(
            battery.placement_m,
            battery.mount_frame,
            pose,
            g,
            description.viewer.body_z_m,
            head,
        )
        elements.append(
            MassElement(
                name=f"battery_{battery.slot}",
                kind="battery",
                mass_kg=battery.mass_kg,
                com_m=battery_com,
                notes=f"{battery_mount} mounted placement from vendor/components/battery/lists.md",
            )
        )

    for item in catalog.electronics:
        item_com, item_mount = mounted_payload_position(
            item.placement_m,
            item.mount_frame,
            pose,
            g,
            description.viewer.body_z_m,
            head,
        )
        elements.append(
            MassElement(
                name=f"electronics_{item.name}",
                kind="electronics",
                mass_kg=item.mass_kg,
                com_m=item_com,
                notes=f"{item_mount} mounted placement from vendor/components/battery/lists.md",
            )
        )

    placements = actuator_placements(catalog, pose, legs, head)
    add_actuator_element(elements, catalog, "waist_yaw", "waist_yaw_actuator", placements["waist_yaw"].center_m)
    add_actuator_element(elements, catalog, "waist_pitch", "waist_pitch_actuator", placements["waist_pitch"].center_m)

    for leg_name, chain in legs.items():
        elements.extend(
            [
                structure[f"{leg_name}_hip_cross"],
                structure[f"{leg_name}_upper_link"],
                structure[f"{leg_name}_lower_link"],
                structure[f"{leg_name}_toe_link"],
                MassElement(
                    name=f"{leg_name}_foot_pad",
                    kind="foot_pad",
                    mass_kg=assumptions.foot_pad_mass_kg,
                    com_m=chain.toe_endpoint,
                    material=elastomer.name,
                    leg=leg_name,
                    distal_level=4,
                    notes="fixed placeholder pad mass",
                ),
            ]
        )
        # Levels: 0 = carried by the trunk or the hip, 1 = on the thigh, 2 = on the shank.
        for joint_type, level in (("hip_ab", 0), ("hip_pitch", 0), ("knee_bend", 1), ("toe_bend", 2)):
            add_actuator_element(elements, catalog, joint_type, f"{leg_name}_{joint_type}_actuator",
                                 placements[f"{leg_name}_{joint_type}"].center_m, leg_name, level)

    elements.extend(
        structure[name]
        for name in ("neck_link", "head_upper_hinge_mount", "head_lower_hinge_mount", "upper_claw_jaw", "lower_claw_jaw")
    )
    for joint in ("neck_yaw", "neck_pitch", "head_claw"):
        add_actuator_element(elements, catalog, joint, f"{joint}_actuator", placements[joint].center_m)

    return MassModel(
        case_name=case_name,
        geometry=g,
        pose=pose,
        legs=legs,
        head=head,
        elements=elements,
    )


def build_mass_model(
    case_name: str,
    description: DogDescription,
    catalog: PhysicalCatalog,
    assumptions: BasicMotionAssumptions,
    waist_yaw_deg: float,
    waist_pitch_deg: float,
) -> MassModel:
    g = robot_geometry(description)
    pose = make_body_pose(g, description.viewer.body_z_m, waist_yaw_deg, waist_pitch_deg)
    targets = leg_endpoint_targets(g)
    legs = {name: solve_leg_chain(description, pose, name, targets[name]) for name in LEG_ORDER}
    head = make_head_chain(description, pose)
    return build_mass_model_from_chains(case_name, description, catalog, assumptions, pose, legs, head, g)


def joint_type_for_name(joint: str) -> str:
    if joint in {"waist_yaw", "waist_pitch", "neck_yaw", "neck_pitch", "head_claw"}:
        return joint
    for leg_name in LEG_ORDER:
        prefix = f"{leg_name}_"
        if joint.startswith(prefix):
            return joint.removeprefix(prefix)
    raise ValueError(f"Cannot infer joint type for {joint}")


# One actuator model is chosen per slot. Left and right legs are the same; front and rear need not be.
ACTUATOR_SLOTS = (
    "waist_yaw", "waist_pitch",
    "front_hip_ab", "front_hip_pitch", "front_knee_bend", "front_toe_bend",
    "rear_hip_ab", "rear_hip_pitch", "rear_knee_bend", "rear_toe_bend",
    "neck_yaw", "neck_pitch", "head_claw",
)


def actuator_slot_for_joint(joint: str) -> str:
    """The selection slot of a joint: `front_left_knee_bend` -> `front_knee_bend`, `waist_yaw` -> `waist_yaw`."""
    joint_type = joint_type_for_name(joint)
    if joint_type == joint:
        return joint
    return f"{'front' if joint.startswith('front') else 'rear'}_{joint_type}"


def actuator_for_joint(catalog: PhysicalCatalog, joint: str) -> Actuator:
    return catalog.actuators[catalog.actuator_assignments[actuator_slot_for_joint(joint)]]


def margin(limit: float, required: float) -> float | None:
    if required <= 1e-9:
        return None
    return limit / required


def point_mass_inertia_about_axis(point: np.ndarray, joint: np.ndarray, axis: np.ndarray, mass_kg: float) -> float:
    axis = normalized(axis)
    r = point - joint
    perpendicular = r - axis * float(np.dot(r, axis))
    return mass_kg * float(np.dot(perpendicular, perpendicular))


def inertia_torque(
    elements: list[MassElement],
    joint: np.ndarray,
    axis: np.ndarray,
    angular_accel_rad_s2: float,
) -> float:
    inertia = sum(
        point_mass_inertia_about_axis(element.com_m, joint, axis, element.mass_kg)
        for element in elements
    )
    return abs(inertia * angular_accel_rad_s2)


def leg_distal_elements(model: MassModel, leg_name: str, min_level: int) -> list[MassElement]:
    return [
        element
        for element in model.elements
        if element.leg == leg_name and element.distal_level is not None and element.distal_level >= min_level
    ]


def front_yaw_elements(model: MassModel) -> list[MassElement]:
    names = {
        "front_body_shell",
        "waist_link_shell",
        "waist_pitch_actuator",
        "neck_link",
        "upper_claw_jaw",
        "lower_claw_jaw",
        "neck_yaw_actuator",
        "neck_pitch_actuator",
        "head_claw_actuator",
        "front_left_hip_cross",
        "front_right_hip_cross",
        "head_upper_hinge_mount",
        "head_lower_hinge_mount",
    }
    return [
        element
        for element in model.elements
        if element.name in names or (element.leg is not None and element.leg.startswith("front"))
    ]


def front_pitch_elements(model: MassModel) -> list[MassElement]:
    names = {
        "front_body_shell",
        "neck_link",
        "upper_claw_jaw",
        "lower_claw_jaw",
        "neck_yaw_actuator",
        "neck_pitch_actuator",
        "head_claw_actuator",
        "front_left_hip_cross",
        "front_right_hip_cross",
        "head_upper_hinge_mount",
        "head_lower_hinge_mount",
    }
    return [
        element
        for element in model.elements
        if element.name in names or (element.leg is not None and element.leg.startswith("front"))
    ]


def named_elements(model: MassModel, names: set[str]) -> list[MassElement]:
    return [element for element in model.elements if element.name in names]


def estimate_torques(
    model: MassModel,
    catalog: PhysicalCatalog,
    assumptions: BasicMotionAssumptions | None = None,
) -> list[TorqueRow]:
    assumptions = assumptions or BasicMotionAssumptions()
    rows: list[TorqueRow] = []

    raw: dict[str, tuple[float, str]] = {
        "waist_yaw": (
            inertia_torque(
                front_yaw_elements(model),
                model.pose.yaw_joint,
                v3(0.0, 0.0, 1.0),
                assumptions.waist_angular_accel_rad_s2,
            ),
            "free-space point-mass inertia about waist yaw axis",
        ),
        "waist_pitch": (
            inertia_torque(
                front_pitch_elements(model),
                model.pose.pitch_joint,
                model.pose.front_left,
                assumptions.waist_angular_accel_rad_s2,
            ),
            "free-space point-mass inertia about waist pitch axis",
        ),
    }

    spring_torques: dict[str, float] = {}
    for leg_name in LEG_ORDER:
        chain = model.legs[leg_name]
        forward, outward, _down = model.pose.bases[leg_name]
        joint_specs = {
            "hip_ab": (chain.hip, forward, 1),
            "hip_pitch": (chain.hip, outward, 1),
            "knee_bend": (chain.knee, outward, 2),
            "toe_bend": (chain.toe_joint, outward, 3),
        }
        for joint_type, (joint, axis, min_level) in joint_specs.items():
            required = inertia_torque(
                leg_distal_elements(model, leg_name, min_level),
                joint,
                axis,
                assumptions.joint_angular_accel_rad_s2,
            )
            notes = f"free-space point-mass inertia about {joint_type} axis"
            if joint_type == "knee_bend":
                spring = catalog.knee_springs["front" if leg_name.startswith("front") else "rear"]
                bend = knee_bend_rad(chain.hip, chain.knee, chain.toe_joint)
                spring_torque = spring.torque_nm(bend)
                spring_torques[f"{leg_name}_{joint_type}"] = spring_torque
                # The motor may have to accelerate against the spring, so the two add.
                required += spring_torque
                notes += f"; plus parallel knee spring {spring_torque:.4g} N·m at {math.degrees(bend):.1f} deg bend"
            raw[f"{leg_name}_{joint_type}"] = (required, notes)

    # The head claw actuator is in the front trunk (tendon drive), so the neck does not carry it.
    head_names = {"neck_link", "upper_claw_jaw", "lower_claw_jaw", "head_upper_hinge_mount", "head_lower_hinge_mount"}
    # Batteries and electronics mounted in the head turn with both neck joints.
    head_names |= {f"battery_{battery.slot}" for battery in catalog.batteries if battery.mount_frame == "head"}
    head_names |= {f"electronics_{item.name}" for item in catalog.electronics if item.mount_frame == "head"}
    claw_names = {"upper_claw_jaw", "lower_claw_jaw"}
    raw["neck_yaw"] = (
        inertia_torque(
            # The neck pitch actuator rides on the yaw link, on the yaw axis.
            named_elements(model, head_names | {"neck_pitch_actuator"}),
            model.head.neck_origin,
            model.pose.front_up,
            assumptions.neck_angular_accel_rad_s2,
        ),
        "free-space point-mass inertia about neck yaw axis",
    )
    raw["neck_pitch"] = (
        inertia_torque(
            named_elements(model, head_names),
            model.head.neck_origin,
            model.pose.front_left,
            assumptions.neck_angular_accel_rad_s2,
        ),
        "free-space point-mass inertia about neck pitch axis",
    )
    raw["head_claw"] = (
        inertia_torque(
            named_elements(model, claw_names),
            model.head.hinge,
            model.pose.front_left,
            assumptions.neck_angular_accel_rad_s2,
        ),
        "free-space point-mass inertia about claw hinge axis",
    )

    for joint, (required, notes) in raw.items():
        actuator = actuator_for_joint(catalog, joint)
        tendon = catalog.tendons.get(joint_type_for_name(joint))
        actuator_torque = required if tendon is None else required / tendon.ratio
        if tendon is not None:
            notes += f"; {tendon.routing} cable, joint pulley {tendon.joint_pulley_radius_m * 1000:.4g} mm, spool {tendon.spool_radius_m * 1000:.4g} mm"
        rows.append(
            TorqueRow(
                case_name=model.case_name,
                joint=joint,
                actuator=actuator.name,
                required_torque_nm=required,
                continuous_torque_nm=actuator.continuous_torque_nm,
                max_torque_nm=actuator.max_torque_nm,
                continuous_margin=margin(actuator.continuous_torque_nm, actuator_torque),
                max_margin=margin(actuator.max_torque_nm, actuator_torque),
                notes=notes,
                spring_torque_nm=spring_torques.get(joint, 0.0),
                actuator_torque_nm=actuator_torque,
                tendon_tension_n=0.0 if tendon is None else required / tendon.joint_pulley_radius_m,
                tendon_stall_tension_n=0.0 if tendon is None else actuator.max_torque_nm / tendon.spool_radius_m,
            )
        )
    return rows


def representative_cases(args: argparse.Namespace) -> list[tuple[str, float, float]]:
    return [
        ("neutral_pose", 0.0, 0.0),
        ("yaw_left_pose", args.worst_waist_yaw, 0.0),
        ("yaw_right_pose", -args.worst_waist_yaw, 0.0),
        ("pitch_up_pose", 0.0, args.worst_waist_pitch),
        ("pitch_down_pose", 0.0, -args.worst_waist_pitch),
    ]


def fmt_margin(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6g}"


def write_mass_elements_csv(model: MassModel, path: Path) -> None:
    fields = ["name", "kind", "mass_kg", "com_x_m", "com_y_m", "com_z_m", "material", "leg", "distal_level", "notes"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for element in model.elements:
            writer.writerow(
                {
                    "name": element.name,
                    "kind": element.kind,
                    "mass_kg": f"{element.mass_kg:.9g}",
                    "com_x_m": f"{element.com_m[0]:.9g}",
                    "com_y_m": f"{element.com_m[1]:.9g}",
                    "com_z_m": f"{element.com_m[2]:.9g}",
                    "material": element.material,
                    "leg": element.leg or "",
                    "distal_level": "" if element.distal_level is None else element.distal_level,
                    "notes": element.notes,
                }
            )


def write_torque_csv(rows: list[TorqueRow], path: Path) -> None:
    fields = [
        "case_name",
        "joint",
        "actuator",
        "required_torque_nm",
        "continuous_torque_nm",
        "max_torque_nm",
        "continuous_margin",
        "max_margin",
        "spring_torque_nm",
        "actuator_torque_nm",
        "tendon_tension_n",
        "tendon_stall_tension_n",
        "notes",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "case_name": row.case_name,
                    "joint": row.joint,
                    "actuator": row.actuator,
                    "required_torque_nm": f"{row.required_torque_nm:.9g}",
                    "continuous_torque_nm": f"{row.continuous_torque_nm:.9g}",
                    "max_torque_nm": f"{row.max_torque_nm:.9g}",
                    "continuous_margin": fmt_margin(row.continuous_margin),
                    "max_margin": fmt_margin(row.max_margin),
                    "spring_torque_nm": f"{row.spring_torque_nm:.9g}",
                    "actuator_torque_nm": f"{row.actuator_torque_nm:.9g}",
                    "tendon_tension_n": f"{row.tendon_tension_n:.9g}",
                    "tendon_stall_tension_n": f"{row.tendon_stall_tension_n:.9g}",
                    "notes": row.notes,
                }
            )


def case_torque_summary(case_name: str, rows: list[TorqueRow]) -> tuple[TorqueRow, TorqueRow]:
    case_rows = [row for row in rows if row.case_name == case_name]
    finite_rows = [row for row in case_rows if row.continuous_margin is not None]
    if not case_rows or not finite_rows:
        raise ValueError(f"No finite torque rows found for case {case_name}")
    worst_margin = min(finite_rows, key=lambda row: row.continuous_margin or math.inf)
    worst_required = max(case_rows, key=lambda row: row.required_torque_nm)
    return worst_margin, worst_required


def max_ik_stretch_m(model: MassModel) -> float:
    return max((chain.ik_stretch_m for chain in model.legs.values()), default=0.0)


def max_target_residual_m(model: MassModel) -> float:
    return max((chain.target_residual_m for chain in model.legs.values()), default=0.0)


def write_case_summary_csv(case_records: list[CaseRecord], rows: list[TorqueRow], path: Path) -> None:
    fields = [
        "case_name",
        "waist_yaw_deg",
        "waist_pitch_deg",
        "max_ik_stretch_m",
        "max_target_residual_m",
        "total_mass_kg",
        "com_x_m",
        "com_y_m",
        "com_z_m",
        "worst_margin_joint",
        "worst_continuous_margin",
        "max_required_joint",
        "max_required_torque_nm",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in case_records:
            worst_margin, worst_required = case_torque_summary(record.case_name, rows)
            com = record.model.com_m
            writer.writerow(
                {
                    "case_name": record.case_name,
                    "waist_yaw_deg": f"{record.waist_yaw_deg:.9g}",
                    "waist_pitch_deg": f"{record.waist_pitch_deg:.9g}",
                    "max_ik_stretch_m": f"{max_ik_stretch_m(record.model):.9g}",
                    "max_target_residual_m": f"{max_target_residual_m(record.model):.9g}",
                    "total_mass_kg": f"{record.model.total_mass_kg:.9g}",
                    "com_x_m": f"{com[0]:.9g}",
                    "com_y_m": f"{com[1]:.9g}",
                    "com_z_m": f"{com[2]:.9g}",
                    "worst_margin_joint": worst_margin.joint,
                    "worst_continuous_margin": fmt_margin(worst_margin.continuous_margin),
                    "max_required_joint": worst_required.joint,
                    "max_required_torque_nm": f"{worst_required.required_torque_nm:.9g}",
                }
            )


def write_leg_endpoint_summary_csv(case_records: list[CaseRecord], path: Path) -> None:
    fields = [
        "case_name",
        "waist_yaw_deg",
        "waist_pitch_deg",
        "leg",
        "ik_stretch_m",
        "target_residual_m",
        "requested_toe_x_m",
        "requested_toe_y_m",
        "requested_toe_z_m",
        "solved_toe_x_m",
        "solved_toe_y_m",
        "solved_toe_z_m",
        "toe_joint_x_m",
        "toe_joint_y_m",
        "toe_joint_z_m",
        "knee_x_m",
        "knee_y_m",
        "knee_z_m",
        "hip_x_m",
        "hip_y_m",
        "hip_z_m",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in case_records:
            for leg_name in LEG_ORDER:
                chain = record.model.legs[leg_name]
                writer.writerow(
                    {
                        "case_name": record.case_name,
                        "waist_yaw_deg": f"{record.waist_yaw_deg:.9g}",
                        "waist_pitch_deg": f"{record.waist_pitch_deg:.9g}",
                        "leg": leg_name,
                        "ik_stretch_m": f"{chain.ik_stretch_m:.9g}",
                        "target_residual_m": f"{chain.target_residual_m:.9g}",
                        "requested_toe_x_m": f"{chain.requested_toe_endpoint[0]:.9g}",
                        "requested_toe_y_m": f"{chain.requested_toe_endpoint[1]:.9g}",
                        "requested_toe_z_m": f"{chain.requested_toe_endpoint[2]:.9g}",
                        "solved_toe_x_m": f"{chain.solved_toe_endpoint[0]:.9g}",
                        "solved_toe_y_m": f"{chain.solved_toe_endpoint[1]:.9g}",
                        "solved_toe_z_m": f"{chain.solved_toe_endpoint[2]:.9g}",
                        "toe_joint_x_m": f"{chain.toe_joint[0]:.9g}",
                        "toe_joint_y_m": f"{chain.toe_joint[1]:.9g}",
                        "toe_joint_z_m": f"{chain.toe_joint[2]:.9g}",
                        "knee_x_m": f"{chain.knee[0]:.9g}",
                        "knee_y_m": f"{chain.knee[1]:.9g}",
                        "knee_z_m": f"{chain.knee[2]:.9g}",
                        "hip_x_m": f"{chain.hip[0]:.9g}",
                        "hip_y_m": f"{chain.hip[1]:.9g}",
                        "hip_z_m": f"{chain.hip[2]:.9g}",
                    }
                )


def summary_dict(
    model: MassModel,
    rows: list[TorqueRow],
    catalog: PhysicalCatalog,
    case_records: list[CaseRecord],
) -> dict[str, Any]:
    finite_rows = [row for row in rows if row.continuous_margin is not None]
    worst_margin = min(finite_rows, key=lambda row: row.continuous_margin or math.inf)
    inertia = model.inertia_about_com_kg_m2
    return {
        "stage": "basic_motion_free_motion_mass_and_torque_body",
        "assumption_level": "rough placeholders; update from CAD, datasheets, and material coupons",
        "materials": {
            "structural": catalog.structural_material,
            "elastomer": catalog.elastomer_material,
        },
        "batteries": {battery.slot: battery.name for battery in catalog.batteries},
        "total_mass_kg": float(model.total_mass_kg),
        "com_m": {
            "x": float(model.com_m[0]),
            "y": float(model.com_m[1]),
            "z": float(model.com_m[2]),
        },
        "point_mass_inertia_about_com_kg_m2": {
            "ixx": float(inertia[0, 0]),
            "iyy": float(inertia[1, 1]),
            "izz": float(inertia[2, 2]),
            "ixy": float(inertia[0, 1]),
            "ixz": float(inertia[0, 2]),
            "iyz": float(inertia[1, 2]),
        },
        "worst_continuous_margin": {
            "case_name": worst_margin.case_name,
            "joint": worst_margin.joint,
            "actuator": worst_margin.actuator,
            "required_torque_nm": float(worst_margin.required_torque_nm),
            "continuous_margin": None
            if worst_margin.continuous_margin is None
            else float(worst_margin.continuous_margin),
        },
        "case_summaries": [
            {
                "case_name": record.case_name,
                "waist_yaw_deg": float(record.waist_yaw_deg),
                "waist_pitch_deg": float(record.waist_pitch_deg),
                "max_ik_stretch_m": float(max_ik_stretch_m(record.model)),
                "max_target_residual_m": float(max_target_residual_m(record.model)),
                "com_m": {
                    "x": float(record.model.com_m[0]),
                    "y": float(record.model.com_m[1]),
                    "z": float(record.model.com_m[2]),
                },
                "worst_margin_joint": case_torque_summary(record.case_name, rows)[0].joint,
                "worst_continuous_margin": case_torque_summary(record.case_name, rows)[0].continuous_margin,
            }
            for record in case_records
        ],
        "notes": [
            "torque estimate is free-space point-mass inertia times assumed joint angular acceleration",
            "no ground, support polygon, foot contact, or gravity reaction is included",
            "inertia is still a point-mass approximation until CAD-derived tensors exist",
        ],
    }


def write_summary_yaml(
    model: MassModel,
    rows: list[TorqueRow],
    catalog: PhysicalCatalog,
    case_records: list[CaseRecord],
    path: Path,
) -> None:
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(summary_dict(model, rows, catalog, case_records), handle, sort_keys=False)


def print_summary(out_dir: Path, neutral_model: MassModel, rows: list[TorqueRow]) -> None:
    finite_rows = [row for row in rows if row.continuous_margin is not None]
    worst_margin = min(finite_rows, key=lambda row: row.continuous_margin or math.inf)
    worst_required = max(rows, key=lambda row: row.required_torque_nm)
    com = neutral_model.com_m
    print(f"Wrote outputs to: {out_dir}")
    print(f"Total mass:        {neutral_model.total_mass_kg:.3f} kg")
    print(f"COM:               x={com[0]:+.3f} m, y={com[1]:+.3f} m, z={com[2]:+.3f} m")
    print(
        "Worst margin:      "
        f"{worst_margin.case_name} / {worst_margin.joint}, "
        f"required={worst_margin.required_torque_nm:.3f} Nm, "
        f"continuous margin={worst_margin.continuous_margin:.2f}x"
    )
    print(
        "Largest torque:    "
        f"{worst_required.case_name} / {worst_required.joint}, "
        f"required={worst_required.required_torque_nm:.3f} Nm"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_DESCRIPTION_PATH, help="dog description Markdown table")
    parser.add_argument("--materials", type=Path, default=DEFAULT_MATERIALS_PATH, help="material catalog Markdown table")
    parser.add_argument("--actuators", type=Path, default=DEFAULT_ACTUATORS_PATH, help="actuator catalog Markdown table")
    parser.add_argument("--batteries", type=Path, default=DEFAULT_BATTERIES_PATH, help="battery/electronics catalog Markdown table")
    parser.add_argument("--out-dir", type=Path, default=Path("mass_outputs"))
    parser.add_argument("--worst-waist-yaw", type=float, default=35.0, help="representative yaw load case, degrees")
    parser.add_argument("--worst-waist-pitch", type=float, default=14.0, help="representative pitch load case, degrees")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    description = load_dog_description(args.config)
    catalog = load_catalog(args.materials, args.actuators, args.batteries, **description.catalog_selection())
    assumptions = BasicMotionAssumptions()

    neutral_model: MassModel | None = None
    case_records: list[CaseRecord] = []
    all_rows: list[TorqueRow] = []
    for case_name, waist_yaw_deg, waist_pitch_deg in representative_cases(args):
        model = build_mass_model(
            case_name,
            description,
            catalog,
            assumptions,
            waist_yaw_deg,
            waist_pitch_deg,
        )
        if case_name == "neutral_pose":
            neutral_model = model
        case_records.append(
            CaseRecord(
                case_name=case_name,
                waist_yaw_deg=waist_yaw_deg,
                waist_pitch_deg=waist_pitch_deg,
                model=model,
            )
        )
        all_rows.extend(estimate_torques(model, catalog, assumptions))

    if neutral_model is None:
        raise RuntimeError("neutral_pose case was not generated")

    write_mass_elements_csv(neutral_model, out_dir / "mass_elements.csv")
    write_torque_csv(all_rows, out_dir / "joint_torque_estimate.csv")
    write_case_summary_csv(case_records, all_rows, out_dir / "case_summary.csv")
    write_leg_endpoint_summary_csv(case_records, out_dir / "leg_endpoint_summary.csv")
    write_summary_yaml(neutral_model, all_rows, catalog, case_records, out_dir / "mass_summary.yaml")
    print_summary(out_dir, neutral_model, all_rows)


if __name__ == "__main__":
    main()
