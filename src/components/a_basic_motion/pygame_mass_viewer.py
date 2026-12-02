#!/usr/bin/env python3
"""Interactive pygame Basic motion mass, torque, and IK control command viewer.

No solid body rendering. No FEM. No controller.
Go2 / Aibo ERS-7 use native URDF kinematics with URDF joint limits.

The drawing is still a constrained linkage diagram, with a rough Basic motion
electromechanical overlay:

- rear waist yaw joint
- front waist pitch joint
- short head claw link
- front/rear hip cross links
- hip -> knee -> toe joint -> toe endpoint links
- live mass / COM / point-mass inertia estimate
- live free-space inertial torque estimate
- material density drag bar
- IK control first-light joint command bars and head-claw reach target
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable

import numpy as np
from matplotlib import colormaps

try:
    import pygame
except ModuleNotFoundError as exc:
    raise SystemExit("pygame is required. Install dependencies with: uv sync") from exc

from src.components.z_common.endpoint_geometry import LEG_ORDER
from src.components.z_common import mass_model as basic_motion
from src.components.a_basic_motion import ik_control as ik
from src.components.z_common import urdf_linkage as urdf
from src.components.z_common.dog_description import (
    DEFAULT_DESCRIPTION_PATH,
    DogDescription,
    JointRange,
    load_dog_description,
    save_dog_description,
)


Color = tuple[int, int, int]
Point2 = tuple[int, int]
SEISMIC_CMAP = colormaps["seismic"]
LINK_GRAY: Color = (148, 156, 166)
JOINT_GRAY: Color = (112, 121, 132)
DOF_KEYS = (
    "waist:yaw",
    "waist:pitch",
    *(f"{leg}:{joint}" for leg in LEG_ORDER for joint in ("hip_ab", "hip_pitch", "knee_bend", "toe_bend")),
    "neck:yaw",
    "neck:pitch",
    "head:claw",
)
LEG_COMMAND_JOINTS = ("hip_ab", "hip_pitch", "knee_bend", "toe_bend")
BODY_COMMAND_KEYS = ("waist_yaw", "waist_pitch")
HEAD_COMMAND_KEYS = ("neck_yaw", "neck_pitch", "head_claw")
JOINT_COMMAND_KEYS = (
    *BODY_COMMAND_KEYS,
    *(f"{leg}_{joint}" for leg in LEG_ORDER for joint in LEG_COMMAND_JOINTS),
    *HEAD_COMMAND_KEYS,
)

# Dog geometry, link lengths, joint ranges, and source notes live in
# vendor/reference/urdf/chihuahua/lists.md. The Python code below is only the renderer/loader.


@dataclass
class Camera:
    yaw: float = math.radians(-42.0)
    pitch: float = math.radians(42.0)
    distance: float = 1.25
    target: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.11]))
    focal: float = 720.0


@dataclass
class ViewerState:
    waist_deg: float = 24.0
    waist_pitch_deg: float = 0.0
    waist_babble: bool = True
    joint_babble: bool = True
    dof_solo: bool = False
    dof_index: int = 0
    babble_scale: float = 1.0
    show_help: bool = True
    show_tuning: bool = False
    show_materials: bool = True
    motion_paused: bool = False
    sim_time: float = 0.0
    camera: Camera = field(default_factory=Camera)
    joint_commands_deg: dict[str, float] = field(default_factory=dict)
    show_ik: bool = True
    ik_auto_reach: bool = True
    ik_target_m: np.ndarray | None = None
    ik_target_age_s: float = 0.0
    ik_target_error_m: float = 0.0
    ik_target_radius_min_m: float = 0.18
    ik_target_radius_max_m: float = 0.34
    ik_target_period_s: float = 1.4
    ik_active_effector: str = ""
    ik_active_commands_deg: dict[str, float] = field(default_factory=dict)
    ik_effector_errors_m: dict[str, float] = field(default_factory=dict)
    ik_arbitration_age_s: float = 0.0
    ik_arbitration_period_s: float = 0.75


@dataclass(frozen=True)
class DrawCommand:
    depth: float
    kind: str
    points: tuple[Point2, ...]
    color: Color
    width: int = 1


@dataclass
class TuningControl:
    kind: str
    group_name: str
    target_name: str
    field_name: str
    label: str
    original_value: float
    lower: float
    upper: float
    rect: pygame.Rect = field(default_factory=lambda: pygame.Rect(0, 0, 0, 0))


@dataclass
class TuningOverlay:
    controls: list[TuningControl]
    active_index: int | None = None
    panel_rect: pygame.Rect = field(default_factory=lambda: pygame.Rect(0, 0, 0, 0))
    save_button: pygame.Rect = field(default_factory=lambda: pygame.Rect(0, 0, 0, 0))
    status: str = ""
    dirty: bool = False


@dataclass
class MaterialControl:
    property_key: str
    label: str
    unit: str
    scale: float
    value_si: float
    original_si: float
    lower_si: float
    upper_si: float
    rect: pygame.Rect = field(default_factory=lambda: pygame.Rect(0, 0, 0, 0))


@dataclass
class MaterialOverlay:
    material_name: str
    controls: list[MaterialControl]
    active_index: int | None = None
    panel_rect: pygame.Rect = field(default_factory=lambda: pygame.Rect(0, 0, 0, 0))
    status: str = ""


@dataclass(frozen=True)
class BasicMotionTelemetry:
    catalog: basic_motion.PhysicalCatalog | None
    model: basic_motion.MassModel | UrdfMassSnapshot
    torque_rows: list[basic_motion.TorqueRow]
    worst_margin: basic_motion.TorqueRow
    largest_torque: basic_motion.TorqueRow
    margin_basis: str = "continuous"


@dataclass
class IkJointControl:
    key: str
    label: str
    spec_name: str
    rect: pygame.Rect = field(default_factory=lambda: pygame.Rect(0, 0, 0, 0))


@dataclass
class IkOverlay:
    controls: list[IkJointControl]
    active_key: str | None = None
    panel_rect: pygame.Rect = field(default_factory=lambda: pygame.Rect(0, 0, 0, 0))
    status: str = ""


@dataclass(frozen=True)
class IkReachCandidate:
    effector: str
    commands_deg: dict[str, float]
    error_m: float


@dataclass(frozen=True)
class IkReachScore:
    effector: str
    error_m: float


def v3(x: float, y: float, z: float = 0.0) -> np.ndarray:
    return np.array([x, y, z], dtype=float)


def normalized(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        return vector
    return vector / norm


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def stable_seed(key: str) -> int:
    return sum((i + 1) * ord(ch) for i, ch in enumerate(key))


def dof_to_command_key(key: str) -> str:
    if key == "waist:yaw":
        return "waist_yaw"
    if key == "waist:pitch":
        return "waist_pitch"
    if key == "neck:yaw":
        return "neck_yaw"
    if key == "neck:pitch":
        return "neck_pitch"
    if key == "head:claw":
        return "head_claw"
    leg_name, joint_name = key.split(":", 1)
    return f"{leg_name}_{joint_name}"


def command_spec_name(command_key: str) -> str:
    if command_key in BODY_COMMAND_KEYS or command_key in HEAD_COMMAND_KEYS:
        return command_key
    for leg_name in LEG_ORDER:
        prefix = f"{leg_name}_"
        if command_key.startswith(prefix):
            return command_key.removeprefix(prefix)
    raise ValueError(f"unknown joint command key: {command_key}")


def command_label(command_key: str) -> str:
    return command_key.replace("front_", "f_").replace("rear_", "r_")


def default_joint_command_deg(description: DogDescription, command_key: str) -> float:
    spec_name = command_spec_name(command_key)
    if command_key == "waist_yaw":
        return 0.0
    if command_key == "waist_pitch":
        return 0.0
    return description.joint_ranges[spec_name].bias_deg


def initialize_joint_commands(
    viewer: ViewerState,
    description: DogDescription,
    waist_deg: float | None = None,
    waist_pitch_deg: float | None = None,
) -> None:
    for key in JOINT_COMMAND_KEYS:
        viewer.joint_commands_deg.setdefault(key, default_joint_command_deg(description, key))
    if waist_deg is not None:
        viewer.joint_commands_deg["waist_yaw"] = waist_deg
    if waist_pitch_deg is not None:
        viewer.joint_commands_deg["waist_pitch"] = waist_pitch_deg
    viewer.waist_deg = viewer.joint_commands_deg["waist_yaw"]
    viewer.waist_pitch_deg = viewer.joint_commands_deg["waist_pitch"]


def joint_command_deg(viewer: ViewerState, description: DogDescription, command_key: str) -> float:
    if command_key not in viewer.joint_commands_deg:
        viewer.joint_commands_deg[command_key] = default_joint_command_deg(description, command_key)
    spec = description.joint_ranges[command_spec_name(command_key)]
    value = clamp_joint_degrees(viewer.joint_commands_deg[command_key], spec)
    viewer.joint_commands_deg[command_key] = value
    return value


def set_joint_command_deg(
    viewer: ViewerState,
    description: DogDescription,
    command_key: str,
    value: float,
) -> None:
    spec = description.joint_ranges[command_spec_name(command_key)]
    viewer.joint_commands_deg[command_key] = clamp_joint_degrees(value, spec)
    if command_key == "waist_yaw":
        viewer.waist_deg = viewer.joint_commands_deg[command_key]
    elif command_key == "waist_pitch":
        viewer.waist_pitch_deg = viewer.joint_commands_deg[command_key]


def active_dof_key(viewer: ViewerState) -> str:
    return DOF_KEYS[viewer.dof_index % len(DOF_KEYS)]


def periodic_signal(viewer: ViewerState, key: str, amplitude: float, bias: float = 0.0) -> float:
    if viewer.dof_solo:
        if key != active_dof_key(viewer):
            return bias
        phase = 2.0 * math.pi * 0.42 * viewer.sim_time
        return bias + amplitude * viewer.babble_scale * math.sin(phase)

    if not viewer.joint_babble and not key.startswith("waist:"):
        return bias

    seed = stable_seed(key)
    freq = 0.35 + (seed % 89) * 0.010
    phase = (seed % 628) * 0.01
    primary = math.sin(2.0 * math.pi * freq * viewer.sim_time + phase)
    secondary = 0.25 * math.sin(2.0 * math.pi * freq * 0.43 * viewer.sim_time + phase * 1.59)
    return bias + amplitude * viewer.babble_scale * (primary + secondary)


def constrained_angle(
    viewer: ViewerState,
    key: str,
    base_deg: float,
    amp_deg: float,
    min_deg: float,
    max_deg: float,
) -> float:
    raw = periodic_signal(viewer, key, amp_deg, base_deg)
    return math.radians(max(min_deg, min(max_deg, raw)))


def ranged_joint_angle(viewer: ViewerState, key: str, spec: JointRange) -> float:
    return constrained_angle(viewer, key, spec.bias_deg, spec.amp_deg, spec.min_deg, spec.max_deg)


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def camera_basis(camera: Camera) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cp = math.cos(camera.pitch)
    sp = math.sin(camera.pitch)
    cy = math.cos(camera.yaw)
    sy = math.sin(camera.yaw)
    camera_pos = camera.target + camera.distance * np.array([cp * cy, cp * sy, sp])

    forward = camera.target - camera_pos
    forward = forward / np.linalg.norm(forward)
    right = np.array([-sy, cy, 0.0])
    up = np.cross(right, forward)
    up = up / np.linalg.norm(up)
    return camera_pos, right, up, forward


def project(point: np.ndarray, camera: Camera, screen_size: tuple[int, int]) -> tuple[Point2, float] | None:
    camera_pos, right, up, forward = camera_basis(camera)
    rel = point - camera_pos
    x = float(np.dot(rel, right))
    y = float(np.dot(rel, up))
    z = float(np.dot(rel, forward))
    if z <= 0.02:
        return None
    width, height = screen_size
    scale = camera.focal / z
    return (int(width * 0.5 + x * scale), int(height * 0.57 - y * scale)), z


def project_points(
    points: Iterable[np.ndarray], camera: Camera, screen_size: tuple[int, int]
) -> tuple[tuple[Point2, ...], float] | None:
    projected: list[Point2] = []
    depths: list[float] = []
    for point in points:
        out = project(point, camera, screen_size)
        if out is None:
            return None
        point2, depth = out
        projected.append(point2)
        depths.append(depth)
    return tuple(projected), float(np.mean(depths))


def add_line(
    commands: list[DrawCommand],
    camera: Camera,
    screen_size: tuple[int, int],
    a: np.ndarray,
    b: np.ndarray,
    color: Color,
    width: int = 2,
) -> None:
    out = project_points((a, b), camera, screen_size)
    if out is None:
        return
    points, depth = out
    commands.append(DrawCommand(depth, "line", points, color, width))


def add_joint(
    commands: list[DrawCommand],
    camera: Camera,
    screen_size: tuple[int, int],
    point3: np.ndarray,
    radius: int,
    color: Color,
    scale_radius: bool = True,
) -> None:
    out = project(point3, camera, screen_size)
    if out is None:
        return
    point2, depth = out
    commands.append(DrawCommand(depth, "circle", (point2,), color, radius * 2 if scale_radius else radius))


def draw_grid(commands: list[DrawCommand], camera: Camera, screen_size: tuple[int, int]) -> None:
    for i in range(-6, 7):
        u = i * 0.10
        add_line(commands, camera, screen_size, v3(-0.60, u, 0.0), v3(0.60, u, 0.0), (44, 51, 59), 1)
        add_line(commands, camera, screen_size, v3(u, -0.45, 0.0), v3(u, 0.45, 0.0), (44, 51, 59), 1)
    add_line(commands, camera, screen_size, v3(-0.65, 0.0, 0.0), v3(0.65, 0.0, 0.0), (105, 118, 134), 2)
    add_line(commands, camera, screen_size, v3(0.0, -0.50, 0.0), v3(0.0, 0.50, 0.0), (105, 118, 134), 2)


def add_head_claw(
    commands: list[DrawCommand],
    viewer: ViewerState,
    telemetry: BasicMotionTelemetry,
    head: basic_motion.HeadChain,
    screen_size: tuple[int, int],
) -> None:
    color = LINK_GRAY
    jaw_color = LINK_GRAY
    add_line(commands, viewer.camera, screen_size, head.body_anchor, head.neck_origin, color, 3)
    add_line(commands, viewer.camera, screen_size, head.neck_origin, head.hinge, color, 4)
    add_line(commands, viewer.camera, screen_size, head.upper_hinge, head.lower_hinge, color, 3)
    add_line(commands, viewer.camera, screen_size, head.upper_hinge, head.upper_tip, jaw_color, 4)
    add_line(commands, viewer.camera, screen_size, head.lower_hinge, head.lower_tip, jaw_color, 4)
    add_joint(commands, viewer.camera, screen_size, head.neck_origin, 4, torque_joint_color(telemetry, ("neck_yaw", "neck_pitch")))
    add_joint(commands, viewer.camera, screen_size, head.upper_hinge, 4, torque_joint_color(telemetry, ("head_claw",)))
    add_joint(commands, viewer.camera, screen_size, head.lower_hinge, 4, torque_joint_color(telemetry, ("head_claw",)))


def add_linkage_scene(
    commands: list[DrawCommand],
    viewer: ViewerState,
    telemetry: BasicMotionTelemetry,
    screen_size: tuple[int, int],
) -> dict[str, float]:
    draw_grid(commands, viewer.camera, screen_size)
    pose = telemetry.model.pose
    hips = pose.hips

    add_line(commands, viewer.camera, screen_size, pose.yaw_joint, pose.pitch_joint, LINK_GRAY, 5)
    add_line(commands, viewer.camera, screen_size, pose.pitch_joint, pose.front_mid, LINK_GRAY, 4)
    add_line(commands, viewer.camera, screen_size, pose.yaw_joint, pose.rear_mid, LINK_GRAY, 4)
    add_line(commands, viewer.camera, screen_size, hips["front_left"], hips["front_right"], LINK_GRAY, 4)
    add_line(commands, viewer.camera, screen_size, hips["rear_left"], hips["rear_right"], LINK_GRAY, 4)
    add_joint(commands, viewer.camera, screen_size, pose.yaw_joint, 7, torque_joint_color(telemetry, ("waist_yaw",)))
    add_joint(commands, viewer.camera, screen_size, pose.pitch_joint, 7, torque_joint_color(telemetry, ("waist_pitch",)))
    add_head_claw(commands, viewer, telemetry, telemetry.model.head, screen_size)

    toe_endpoints: list[np.ndarray] = []
    target_endpoints: list[np.ndarray] = []
    stretches: list[float] = []
    residuals: list[float] = []
    for name in LEG_ORDER:
        chain = telemetry.model.legs[name]

        add_line(commands, viewer.camera, screen_size, chain.hip, chain.knee, LINK_GRAY, 4)
        add_line(commands, viewer.camera, screen_size, chain.knee, chain.toe_joint, LINK_GRAY, 4)
        add_line(commands, viewer.camera, screen_size, chain.toe_joint, chain.toe_endpoint, LINK_GRAY, 4)

        add_joint(
            commands,
            viewer.camera,
            screen_size,
            chain.hip,
            5,
            torque_joint_color(telemetry, (f"{name}_hip_ab", f"{name}_hip_pitch")),
        )
        add_joint(
            commands,
            viewer.camera,
            screen_size,
            chain.knee,
            5,
            torque_joint_color(telemetry, (f"{name}_knee_bend",)),
        )
        add_joint(
            commands,
            viewer.camera,
            screen_size,
            chain.toe_joint,
            5,
            torque_joint_color(telemetry, (f"{name}_toe_bend",)),
        )
        add_joint(commands, viewer.camera, screen_size, chain.toe_endpoint, 4, JOINT_GRAY, scale_radius=False)
        target_residual = chain.target_residual_m
        toe_endpoints.append(chain.toe_endpoint)
        target_endpoints.append(chain.requested_toe_endpoint)
        stretches.append(chain.ik_stretch_m)
        residuals.append(target_residual)

    reaches = [float(np.linalg.norm(p[:2] - hips[name][:2])) for p, name in zip(target_endpoints, LEG_ORDER)]
    return {
        "max_reach_xy": max(reaches),
        "mean_reach_xy": float(np.mean(reaches)),
        "max_toe_z": max(float(p[2]) for p in toe_endpoints),
        "min_toe_z": min(float(p[2]) for p in toe_endpoints),
        "max_ik_stretch_m": max(stretches, default=0.0),
        "max_target_residual_m": max(residuals, default=0.0),
    }


def make_scene_commands(
    viewer: ViewerState,
    telemetry: BasicMotionTelemetry,
    screen_size: tuple[int, int],
) -> tuple[list[DrawCommand], dict[str, float]]:
    commands: list[DrawCommand] = []
    metrics = add_linkage_scene(commands, viewer, telemetry, screen_size)
    return commands, metrics


def make_live_basic_motion_model(
    description: DogDescription,
    viewer: ViewerState,
    catalog: basic_motion.PhysicalCatalog,
) -> basic_motion.MassModel:
    assumptions = basic_motion.BasicMotionAssumptions()
    geometry = basic_motion.robot_geometry(description)
    initialize_joint_commands(viewer, description)
    viewer.waist_deg = joint_command_deg(viewer, description, "waist_yaw")
    viewer.waist_pitch_deg = joint_command_deg(viewer, description, "waist_pitch")
    pose = basic_motion.make_body_pose(geometry, description.viewer.body_z_m, viewer.waist_deg, viewer.waist_pitch_deg)
    targets = basic_motion.leg_endpoint_targets(geometry)
    legs = {
        name: basic_motion.solve_leg_chain_from_angles(
            description,
            pose,
            name,
            math.radians(joint_command_deg(viewer, description, f"{name}_hip_ab")),
            math.radians(joint_command_deg(viewer, description, f"{name}_hip_pitch")),
            math.radians(joint_command_deg(viewer, description, f"{name}_knee_bend")),
            math.radians(joint_command_deg(viewer, description, f"{name}_toe_bend")),
            targets[name],
        )
        for name in LEG_ORDER
    }
    head = basic_motion.make_head_chain_from_angles(
        description,
        pose,
        math.radians(joint_command_deg(viewer, description, "neck_yaw")),
        math.radians(joint_command_deg(viewer, description, "neck_pitch")),
        math.radians(joint_command_deg(viewer, description, "head_claw")),
    )
    return basic_motion.build_mass_model_from_chains("viewer_live", description, catalog, assumptions, pose, legs, head, geometry)


def make_basic_motion_telemetry(
    description: DogDescription,
    viewer: ViewerState,
    catalog: basic_motion.PhysicalCatalog,
) -> BasicMotionTelemetry:
    model = make_live_basic_motion_model(description, viewer, catalog)
    rows = basic_motion.estimate_torques(model, catalog, basic_motion.BasicMotionAssumptions())
    finite_rows = [row for row in rows if row.continuous_margin is not None]
    worst_margin = min(finite_rows, key=lambda row: row.continuous_margin or math.inf)
    largest_torque = max(rows, key=lambda row: row.required_torque_nm)
    return BasicMotionTelemetry(
        catalog=catalog,
        model=model,
        torque_rows=rows,
        worst_margin=worst_margin,
        largest_torque=largest_torque,
    )


def joint_position_for_row(model: basic_motion.MassModel, row: basic_motion.TorqueRow) -> np.ndarray:
    joint = row.joint
    if joint == "waist_yaw":
        return model.pose.yaw_joint
    if joint == "waist_pitch":
        return model.pose.pitch_joint
    if joint in {"neck_yaw", "neck_pitch"}:
        return model.head.neck_origin
    if joint == "head_claw":
        return model.head.hinge

    for leg_name in LEG_ORDER:
        prefix = f"{leg_name}_"
        if not joint.startswith(prefix):
            continue
        joint_type = joint.removeprefix(prefix)
        chain = model.legs[leg_name]
        if joint_type in {"hip_ab", "hip_pitch"}:
            return chain.hip
        if joint_type == "knee_bend":
            return chain.knee
        if joint_type == "toe_bend":
            return chain.toe_joint
    return model.com_m


def add_basic_motion_markers(
    commands: list[DrawCommand],
    viewer: ViewerState,
    telemetry: BasicMotionTelemetry,
    screen_size: tuple[int, int],
) -> None:
    com = telemetry.model.com_m
    com_shadow = v3(float(com[0]), float(com[1]), 0.0)
    add_line(commands, viewer.camera, screen_size, com_shadow, com, (126, 235, 210), 3)
    add_joint(commands, viewer.camera, screen_size, com, 9, (126, 235, 210), scale_radius=False)


def random_target_near_com(
    com: np.ndarray,
    rng: np.random.Generator,
    radius_min_m: float,
    radius_max_m: float,
) -> np.ndarray:
    radius_min_m = max(0.0, radius_min_m)
    radius_max_m = max(radius_min_m + 1e-6, radius_max_m)
    direction = rng.normal(size=3)
    direction = normalized(direction)
    if float(np.linalg.norm(direction)) < 1e-12:
        direction = v3(1.0, 0.0, 0.0)
    radius = float(rng.uniform(radius_min_m, radius_max_m))
    target = com + direction * radius
    target[2] = max(0.03, min(0.45, float(target[2])))
    return target


def solve_head_reach_commands(
    description: DogDescription,
    pose: basic_motion.BodyPose,
    target_m: np.ndarray,
) -> tuple[dict[str, float], float]:
    claw = description.viewer.head_claw
    origin = pose.front_mid
    rel = target_m - origin
    forward_component = float(np.dot(rel, pose.front_forward))
    left_component = float(np.dot(rel, pose.front_left))
    up_component = float(np.dot(rel, pose.front_up))
    yaw_deg = math.degrees(math.atan2(left_component, forward_component))
    planar = math.hypot(forward_component, left_component)
    pitch_deg = math.degrees(math.atan2(up_component, planar))

    # The neck link has a fixed slant `rest`; the jaws stay along the joint frame's forward
    # axis. In that frame the grasp point is (neck*cos(rest) + jaw*cos(open), neck*sin(rest)).
    distance = float(np.linalg.norm(rel))
    jaw = max(claw.jaw_length_m, 1e-9)
    rest = math.radians(claw.neck_rest_pitch_deg)
    neck_forward = claw.neck_length_m * math.cos(rest)
    neck_up = claw.neck_length_m * math.sin(rest)
    reach_forward = math.sqrt(max(distance * distance - neck_up * neck_up, 0.0))
    desired_projection = clamp((reach_forward - neck_forward) / jaw, -1.0, 1.0)
    max_open = max(abs(description.joint_ranges["head_claw"].min_deg), abs(description.joint_ranges["head_claw"].max_deg))
    min_projection = math.cos(math.radians(max_open))
    open_rad = math.acos(clamp(desired_projection, min_projection, 1.0))
    claw_deg = clamp_joint_degrees(math.degrees(open_rad), description.joint_ranges["head_claw"])
    grasp_elevation_deg = math.degrees(
        math.atan2(neck_up, neck_forward + jaw * math.cos(math.radians(claw_deg)))
    )
    yaw_deg = clamp_joint_degrees(yaw_deg, description.joint_ranges["neck_yaw"])
    pitch_deg = clamp_joint_degrees(pitch_deg - grasp_elevation_deg, description.joint_ranges["neck_pitch"])

    head = basic_motion.make_head_chain_from_angles(
        description,
        pose,
        math.radians(yaw_deg),
        math.radians(pitch_deg),
        math.radians(claw_deg),
    )
    grasp_midpoint = 0.5 * (head.upper_tip + head.lower_tip)
    error_m = float(np.linalg.norm(grasp_midpoint - target_m))
    return {"neck_yaw": yaw_deg, "neck_pitch": pitch_deg, "head_claw": claw_deg}, error_m


def solve_waist_aim_commands(
    description: DogDescription,
    target_m: np.ndarray,
    source_pose: basic_motion.BodyPose,
) -> dict[str, float]:
    rel_yaw = target_m - source_pose.yaw_joint
    yaw_deg = math.degrees(math.atan2(float(rel_yaw[1]), float(rel_yaw[0])))
    yaw_deg = clamp_joint_degrees(yaw_deg, description.joint_ranges["waist_yaw"])

    geometry = basic_motion.robot_geometry(description)
    yaw_pose = basic_motion.make_body_pose(geometry, description.viewer.body_z_m, yaw_deg, 0.0)
    rel_pitch = target_m - yaw_pose.pitch_joint
    forward_component = float(np.dot(rel_pitch, yaw_pose.front_forward))
    left_component = float(np.dot(rel_pitch, yaw_pose.front_left))
    planar = max(0.03, math.hypot(forward_component, left_component))
    up_component = float(np.dot(rel_pitch, yaw_pose.front_up))
    pitch_deg = math.degrees(math.atan2(up_component, planar))
    pitch_deg = clamp_joint_degrees(pitch_deg, description.joint_ranges["waist_pitch"])
    return {"waist_yaw": yaw_deg, "waist_pitch": pitch_deg}


def solve_body_head_reach_commands(
    description: DogDescription,
    source_pose: basic_motion.BodyPose,
    target_m: np.ndarray,
) -> tuple[dict[str, float], float]:
    commands = solve_waist_aim_commands(description, target_m, source_pose)
    geometry = basic_motion.robot_geometry(description)
    aimed_pose = basic_motion.make_body_pose(
        geometry,
        description.viewer.body_z_m,
        commands["waist_yaw"],
        commands["waist_pitch"],
    )
    head_commands, error_m = solve_head_reach_commands(description, aimed_pose, target_m)
    commands.update(head_commands)
    return commands, error_m


def current_leg_angles_rad(
    viewer: ViewerState,
    description: DogDescription,
    leg_name: str,
) -> dict[str, float]:
    return {
        joint: math.radians(joint_command_deg(viewer, description, f"{leg_name}_{joint}"))
        for joint in LEG_COMMAND_JOINTS
    }


def solve_toe_reach_candidate(
    viewer: ViewerState,
    description: DogDescription,
    pose: basic_motion.BodyPose,
    leg_name: str,
    target_m: np.ndarray,
) -> IkReachCandidate:
    commands: dict[str, float] = {}
    solve_pose = pose
    if leg_name.startswith("front"):
        waist_commands = solve_waist_aim_commands(description, target_m, pose)
        geometry = basic_motion.robot_geometry(description)
        solve_pose = basic_motion.make_body_pose(
            geometry,
            description.viewer.body_z_m,
            waist_commands["waist_yaw"],
            waist_commands["waist_pitch"],
        )
        commands.update(waist_commands)

    solution = ik.solve_leg_ik(
        description,
        solve_pose,
        leg_name,
        target_m,
        previous_angles_rad=current_leg_angles_rad(viewer, description, leg_name),
        tolerance_m=1e-4,
        max_iterations=24,
    )
    commands.update(
        {
            f"{leg_name}_{joint}": math.degrees(solution.angles_rad[joint])
            for joint in LEG_COMMAND_JOINTS
        }
    )
    return IkReachCandidate(
        effector=f"{leg_name}_toe",
        commands_deg=commands,
        error_m=solution.residual_m,
    )


def solve_head_claw_reach_candidate(
    description: DogDescription,
    pose: basic_motion.BodyPose,
    target_m: np.ndarray,
) -> IkReachCandidate:
    commands, error_m = solve_body_head_reach_commands(description, pose, target_m)
    return IkReachCandidate(
        effector="head_claw",
        commands_deg=commands,
        error_m=error_m,
    )


def score_toe_reach_candidate(
    viewer: ViewerState,
    description: DogDescription,
    pose: basic_motion.BodyPose,
    leg_name: str,
    target_m: np.ndarray,
) -> IkReachScore:
    score_pose = pose
    if leg_name.startswith("front"):
        waist_commands = solve_waist_aim_commands(description, target_m, pose)
        geometry = basic_motion.robot_geometry(description)
        score_pose = basic_motion.make_body_pose(
            geometry,
            description.viewer.body_z_m,
            waist_commands["waist_yaw"],
            waist_commands["waist_pitch"],
        )

    reach_chain = basic_motion.solve_leg_chain(description, score_pose, leg_name, target_m)
    current_angles = current_leg_angles_rad(viewer, description, leg_name)
    current_chain = basic_motion.solve_leg_chain_from_angles(
        description,
        score_pose,
        leg_name,
        current_angles["hip_ab"],
        current_angles["hip_pitch"],
        current_angles["knee_bend"],
        current_angles["toe_bend"],
        requested_toe_endpoint=target_m,
    )
    movement_m = float(np.linalg.norm(current_chain.toe_endpoint - target_m))
    return IkReachScore(
        effector=f"{leg_name}_toe",
        error_m=reach_chain.target_residual_m + 0.25 * movement_m,
    )


def score_head_claw_reach_candidate(
    description: DogDescription,
    pose: basic_motion.BodyPose,
    target_m: np.ndarray,
) -> IkReachScore:
    _commands, error_m = solve_body_head_reach_commands(description, pose, target_m)
    return IkReachScore(effector="head_claw", error_m=error_m)


def solve_reach_candidate_commands(
    viewer: ViewerState,
    description: DogDescription,
    pose: basic_motion.BodyPose,
    target_m: np.ndarray,
    effector: str,
) -> IkReachCandidate:
    if effector == "head_claw":
        return solve_head_claw_reach_candidate(description, pose, target_m)
    for leg_name in LEG_ORDER:
        if effector == f"{leg_name}_toe":
            return solve_toe_reach_candidate(viewer, description, pose, leg_name, target_m)
    raise ValueError(f"unknown IK control effector: {effector}")


def solve_best_reach_candidate(
    viewer: ViewerState,
    description: DogDescription,
    pose: basic_motion.BodyPose,
    target_m: np.ndarray,
) -> IkReachCandidate:
    scores = [
        score_toe_reach_candidate(viewer, description, pose, leg_name, target_m)
        for leg_name in LEG_ORDER
    ]
    scores.append(score_head_claw_reach_candidate(description, pose, target_m))
    viewer.ik_effector_errors_m = {score.effector: score.error_m for score in scores}
    # Left and right legs are mirror images, so a target on the body's centre line scores the same
    # for both. Compare to the micrometre so such ties resolve to the first effector in order.
    best_score = min(scores, key=lambda score: round(score.error_m, 6))
    candidate = solve_reach_candidate_commands(viewer, description, pose, target_m, best_score.effector)
    viewer.ik_effector_errors_m[candidate.effector] = candidate.error_m
    return candidate


def update_ik_reach_target(
    viewer: ViewerState,
    description: DogDescription,
    telemetry: BasicMotionTelemetry,
    rng: np.random.Generator,
    dt: float,
) -> bool:
    if not viewer.show_ik or not viewer.ik_auto_reach:
        return False
    reach_dt = min(max(dt, 0.0), 1.0 / 60.0)
    target_changed = False
    if viewer.ik_target_m is None:
        viewer.ik_target_m = random_target_near_com(
            telemetry.model.com_m,
            rng,
            viewer.ik_target_radius_min_m,
            viewer.ik_target_radius_max_m,
        )
        viewer.ik_target_age_s = 0.0
        target_changed = True
    elif not viewer.motion_paused:
        viewer.ik_target_age_s += reach_dt
        viewer.ik_arbitration_age_s += reach_dt
        if viewer.ik_target_age_s >= viewer.ik_target_period_s:
            viewer.ik_target_m = random_target_near_com(
                telemetry.model.com_m,
                rng,
                viewer.ik_target_radius_min_m,
                viewer.ik_target_radius_max_m,
            )
            viewer.ik_target_age_s = 0.0
            target_changed = True

    needs_arbitration = (
        target_changed
        or not viewer.ik_active_commands_deg
        or viewer.ik_arbitration_age_s >= viewer.ik_arbitration_period_s
    )
    if needs_arbitration:
        candidate = solve_best_reach_candidate(viewer, description, telemetry.model.pose, viewer.ik_target_m)
        viewer.ik_active_effector = candidate.effector
        viewer.ik_active_commands_deg = dict(candidate.commands_deg)
        viewer.ik_target_error_m = candidate.error_m
        viewer.ik_arbitration_age_s = 0.0

    for key, value in viewer.ik_active_commands_deg.items():
        set_joint_command_deg(viewer, description, key, value)
    return True


def add_ik_target_markers(
    commands: list[DrawCommand],
    viewer: ViewerState,
    telemetry: BasicMotionTelemetry,
    screen_size: tuple[int, int],
) -> None:
    if not viewer.show_ik or viewer.ik_target_m is None:
        return
    draw_reach_markers(commands, viewer.camera, screen_size, telemetry.model.com_m,
                       viewer.ik_target_m, viewer.ik_target_error_m,
                       ik_effector_point(telemetry.model, viewer.ik_active_effector))


def draw_reach_markers(commands, camera, screen_size, com, target, error, endpoint):
    error_color = (244, 114, 91) if error > 0.06 else (252, 211, 77)
    add_line(commands, camera, screen_size, com, target, (86, 100, 116), 2)
    add_joint(commands, camera, screen_size, target, 10, error_color, scale_radius=False)
    if endpoint is not None:
        add_line(commands, camera, screen_size, endpoint, target, (128, 94, 180), 3)
        add_joint(commands, camera, screen_size, endpoint, 7, (196, 181, 253), scale_radius=False)


def ik_effector_point(model: basic_motion.MassModel, effector: str) -> np.ndarray | None:
    if effector == "head_claw":
        return 0.5 * (model.head.upper_tip + model.head.lower_tip)
    for leg_name in LEG_ORDER:
        if effector == f"{leg_name}_toe":
            return model.legs[leg_name].toe_endpoint
    return None


def seismic_torque_color(required_torque_nm: float, global_max_torque_nm: float) -> Color:
    if global_max_torque_nm <= 1e-9:
        t = 0.0
    else:
        t = max(0.0, min(1.0, required_torque_nm / global_max_torque_nm))
    r, g, b, _a = SEISMIC_CMAP(t)
    return int(round(r * 255)), int(round(g * 255)), int(round(b * 255))


def row_by_joint_name(telemetry: BasicMotionTelemetry) -> dict[str, basic_motion.TorqueRow]:
    return {row.joint: row for row in telemetry.torque_rows}


def joint_group_rows(
    rows_by_joint: dict[str, basic_motion.TorqueRow],
    joint_names: tuple[str, ...],
) -> list[basic_motion.TorqueRow]:
    return [rows_by_joint[name] for name in joint_names if name in rows_by_joint]


def strongest_required_row(rows: list[basic_motion.TorqueRow]) -> basic_motion.TorqueRow:
    return max(rows, key=lambda row: row.required_torque_nm)


def torque_joint_color(telemetry: BasicMotionTelemetry, joint_names: tuple[str, ...]) -> Color:
    rows = joint_group_rows(row_by_joint_name(telemetry), joint_names)
    if not rows:
        return JOINT_GRAY
    color_row = strongest_required_row(rows)
    return seismic_torque_color(color_row.required_torque_nm, telemetry.largest_torque.required_torque_nm)


def render_commands(screen: pygame.Surface, commands: list[DrawCommand]) -> None:
    for command in sorted(commands, key=lambda c: c.depth, reverse=True):
        if command.kind == "line":
            pygame.draw.line(screen, command.color, command.points[0], command.points[1], command.width)
        elif command.kind == "circle":
            pygame.draw.circle(screen, command.color, command.points[0], command.width)


def slider_bounds(original_value: float, zero_span: float = 1.0) -> tuple[float, float]:
    if abs(original_value) < 1e-9:
        return -zero_span, zero_span
    a = original_value * 0.5
    b = original_value * 1.5
    return min(a, b), max(a, b)


def build_material_overlay(catalog: basic_motion.PhysicalCatalog) -> MaterialOverlay:
    material = catalog.materials[catalog.structural_material]
    props = material.properties
    specs = (
        ("density_kg_m3", "density", "kg/m3", 1.0, 0.50, 1.50),
    )
    controls: list[MaterialControl] = []
    for key, label, unit, scale, low_factor, high_factor in specs:
        value = float(props[key])
        lower = value * low_factor
        upper = value * high_factor
        controls.append(
            MaterialControl(
                property_key=key,
                label=label,
                unit=unit,
                scale=scale,
                value_si=value,
                original_si=value,
                lower_si=lower,
                upper_si=upper,
            )
        )
    return MaterialOverlay(material_name=material.name, controls=controls)


def live_catalog_with_material_overlay(
    base_catalog: basic_motion.PhysicalCatalog,
    overlay: MaterialOverlay,
) -> basic_motion.PhysicalCatalog:
    materials = dict(base_catalog.materials)
    base_material = base_catalog.materials[overlay.material_name]
    properties = dict(base_material.properties)
    for control in overlay.controls:
        properties[control.property_key] = control.value_si
    materials[overlay.material_name] = basic_motion.Material(
        name=base_material.name,
        density_kg_m3=float(properties["density_kg_m3"]),
        properties=properties,
    )
    return basic_motion.PhysicalCatalog(
        materials=materials,
        structural_material=base_catalog.structural_material,
        elastomer_material=base_catalog.elastomer_material,
        actuators=base_catalog.actuators,
        actuator_assignments=base_catalog.actuator_assignments,
        batteries=base_catalog.batteries,
        electronics=base_catalog.electronics,
        knee_springs=base_catalog.knee_springs,
        actuator_mounts=base_catalog.actuator_mounts,
        tendons=base_catalog.tendons,
    )


def material_slider_value_from_x(control: MaterialControl, mouse_x: int) -> float:
    if control.rect.width <= 0 or abs(control.upper_si - control.lower_si) < 1e-12:
        return control.lower_si
    t = (mouse_x - control.rect.left) / control.rect.width
    t = max(0.0, min(1.0, t))
    return control.lower_si + t * (control.upper_si - control.lower_si)


def material_slider_x_from_value(control: MaterialControl) -> int:
    if abs(control.upper_si - control.lower_si) < 1e-12:
        return control.rect.left
    t = (control.value_si - control.lower_si) / (control.upper_si - control.lower_si)
    t = max(0.0, min(1.0, t))
    return int(control.rect.left + t * control.rect.width)


def layout_material_overlay(
    overlay: MaterialOverlay,
    screen_size: tuple[int, int],
    tuning_panel: pygame.Rect | None,
) -> None:
    width, height = screen_size
    panel_width = min(760, max(520, width - 32))
    panel_x = max(16, width - panel_width - 20)
    panel_y = 20
    if tuning_panel is not None:
        panel_y = min(max(20, tuning_panel.bottom + 18), max(20, height - 350))

    y = panel_y + 86
    slider_left = panel_x + min(420, panel_width - 220)
    for control in overlay.controls:
        control.rect = pygame.Rect(slider_left, y + 12, panel_x + panel_width - slider_left - 42, 12)
        y += 46

    panel_height = max(260, min(height - panel_y - 20, y - panel_y + 58))
    overlay.panel_rect = pygame.Rect(panel_x, panel_y, panel_width, panel_height)


def handle_material_overlay_event(event: pygame.event.Event, viewer: ViewerState, overlay: MaterialOverlay) -> bool:
    if not viewer.show_materials:
        return False

    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        if not overlay.panel_rect.collidepoint(event.pos):
            return False
        for i, control in enumerate(overlay.controls):
            if control.rect.inflate(0, 18).collidepoint(event.pos):
                overlay.active_index = i
                control.value_si = material_slider_value_from_x(control, event.pos[0])
                overlay.status = f"{control.label} changed"
                return True
        return True

    if event.type == pygame.MOUSEMOTION and overlay.active_index is not None:
        control = overlay.controls[overlay.active_index]
        control.value_si = material_slider_value_from_x(control, event.pos[0])
        overlay.status = f"{control.label} changed"
        return True

    if event.type == pygame.MOUSEBUTTONUP and event.button == 1 and overlay.active_index is not None:
        overlay.active_index = None
        return True

    return False


def draw_material_overlay(
    screen: pygame.Surface,
    font: pygame.font.Font,
    small_font: pygame.font.Font,
    viewer: ViewerState,
    overlay: MaterialOverlay,
    telemetry: BasicMotionTelemetry,
) -> None:
    if not viewer.show_materials:
        return

    panel = overlay.panel_rect
    pygame.draw.rect(screen, (18, 22, 27), panel, border_radius=8)
    pygame.draw.rect(screen, (78, 89, 102), panel, width=1, border_radius=8)

    title = font.render(f"basic motion material | {overlay.material_name}", True, (238, 241, 245))
    screen.blit(title, (panel.x + 20, panel.y + 20))
    margin = (telemetry.worst_margin.max_margin if telemetry.margin_basis == "URDF effort"
              else telemetry.worst_margin.continuous_margin)
    margin_text = "N/A" if margin is None else f"{margin:.2f}x"
    mass_line = small_font.render(
        f"mass {telemetry.model.total_mass_kg:.3f} kg | {telemetry.margin_basis} margin {margin_text}",
        True,
        (216, 224, 232),
    )
    screen.blit(mass_line, (panel.x + 20, panel.y + 54))

    for control in overlay.controls:
        value = control.value_si * control.scale
        unit = f" {control.unit}" if control.unit else ""
        label = small_font.render(f"{control.label:<10} {value:8.3f}{unit}", True, (178, 188, 200))
        screen.blit(label, (panel.x + 38, control.rect.y - 8))

        pygame.draw.rect(screen, (50, 58, 68), control.rect, border_radius=4)
        pygame.draw.rect(
            screen,
            (70, 119, 146),
            pygame.Rect(control.rect.left, control.rect.top, material_slider_x_from_value(control) - control.rect.left, control.rect.height),
            border_radius=4,
        )
        knob_x = material_slider_x_from_value(control)
        active = overlay.active_index is not None and overlay.controls[overlay.active_index] is control
        knob_color = (255, 217, 120) if active else (152, 218, 223)
        pygame.draw.circle(screen, knob_color, (knob_x, control.rect.centery), 11)

    bar_rect = pygame.Rect(panel.x + 20, panel.bottom - 76, 260, 12)
    max_torque = telemetry.largest_torque.required_torque_nm
    for i in range(bar_rect.width):
        value = 0.0 if bar_rect.width <= 1 else max_torque * i / (bar_rect.width - 1)
        pygame.draw.line(
            screen,
            seismic_torque_color(value, max_torque),
            (bar_rect.x + i, bar_rect.y),
            (bar_rect.x + i, bar_rect.bottom),
        )
    pygame.draw.rect(screen, (96, 106, 118), bar_rect, width=1, border_radius=3)
    scale_label = small_font.render(f"joint torque 0..{max_torque:.3f} Nm", True, (158, 169, 181))
    screen.blit(scale_label, (bar_rect.right + 18, bar_rect.y - 6))

    status = overlay.status or "drag density bar"
    status_surface = small_font.render(status, True, (139, 151, 164))
    screen.blit(status_surface, (panel.x + 20, panel.bottom - 38))


def build_ik_overlay() -> IkOverlay:
    controls = [
        IkJointControl(
            key=key,
            label=command_label(key),
            spec_name=command_spec_name(key),
        )
        for key in JOINT_COMMAND_KEYS
    ]
    return IkOverlay(controls=controls)


def layout_ik_overlay(
    overlay: IkOverlay,
    screen_size: tuple[int, int],
    occupied_panels: Iterable[pygame.Rect],
) -> None:
    width, height = screen_size
    panel_width = min(660, max(500, width - 32))
    panel_x = max(16, width - panel_width - 20)
    panel_y = 20
    for panel in occupied_panels:
        if panel.width > 0 and panel.height > 0:
            panel_y = max(panel_y, panel.bottom + 18)

    header_height = 98
    footer_height = 54
    available_height = max(260, height - panel_y - 20)
    row_step = max(18, min(24, int((available_height - header_height - footer_height) / max(1, len(overlay.controls)))))
    y = panel_y + header_height
    slider_left = panel_x + min(350, panel_width - 240)
    for control in overlay.controls:
        control.rect = pygame.Rect(slider_left, y + 7, panel_x + panel_width - slider_left - 34, 10)
        y += row_step

    panel_height = max(260, min(height - panel_y - 20, y - panel_y + footer_height))
    overlay.panel_rect = pygame.Rect(panel_x, panel_y, panel_width, panel_height)


def ik_slider_value_from_x(control: IkJointControl, description: DogDescription, mouse_x: int) -> float:
    spec = description.joint_ranges[control.spec_name]
    if control.rect.width <= 0 or abs(spec.max_deg - spec.min_deg) < 1e-12:
        return spec.min_deg
    t = (mouse_x - control.rect.left) / control.rect.width
    t = max(0.0, min(1.0, t))
    return spec.min_deg + t * (spec.max_deg - spec.min_deg)


def ik_slider_x_from_value(
    control: IkJointControl,
    description: DogDescription,
    viewer: ViewerState,
) -> int:
    spec = description.joint_ranges[control.spec_name]
    value = joint_command_deg(viewer, description, control.key)
    if abs(spec.max_deg - spec.min_deg) < 1e-12:
        return control.rect.left
    t = (value - spec.min_deg) / (spec.max_deg - spec.min_deg)
    t = max(0.0, min(1.0, t))
    return int(control.rect.left + t * control.rect.width)


def command_reaches_active_effector(command_key: str, effector: str) -> bool:
    if effector == "head_claw":
        return command_key in {*BODY_COMMAND_KEYS, *HEAD_COMMAND_KEYS}
    for leg_name in LEG_ORDER:
        if effector == f"{leg_name}_toe":
            if command_key.startswith(f"{leg_name}_"):
                return True
            return leg_name.startswith("front") and command_key in BODY_COMMAND_KEYS
    return False


def handle_ik_overlay_event(
    event: pygame.event.Event,
    viewer: ViewerState,
    overlay: IkOverlay,
    description: DogDescription,
    set_value=None,
) -> bool:
    write = set_value or (lambda key, value: set_joint_command_deg(viewer, description, key, value))
    if not viewer.show_ik:
        return False

    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        if not overlay.panel_rect.collidepoint(event.pos):
            return False
        for control in overlay.controls:
            if control.rect.inflate(0, 16).collidepoint(event.pos):
                overlay.active_key = control.key
                viewer.ik_auto_reach = False
                viewer.joint_babble = False
                viewer.waist_babble = False
                write(
                    control.key,
                    ik_slider_value_from_x(control, description, event.pos[0]),
                )
                overlay.status = f"manual {control.label}"
                return True
        return True

    if event.type == pygame.MOUSEMOTION and overlay.active_key is not None:
        control = next((item for item in overlay.controls if item.key == overlay.active_key), None)
        if control is None:
            overlay.active_key = None
            return False
        write(
            control.key,
            ik_slider_value_from_x(control, description, event.pos[0]),
        )
        overlay.status = f"manual {control.label}"
        return True

    if event.type == pygame.MOUSEBUTTONUP and event.button == 1 and overlay.active_key is not None:
        overlay.active_key = None
        return True

    return False


def draw_ik_overlay(
    screen: pygame.Surface,
    font: pygame.font.Font,
    small_font: pygame.font.Font,
    viewer: ViewerState,
    overlay: IkOverlay,
    description: DogDescription,
    telemetry: BasicMotionTelemetry,
    *, values: dict[str, float] | None = None,
    selected_keys: set[str] | None = None,
) -> None:
    if not viewer.show_ik:
        return

    panel = overlay.panel_rect
    pygame.draw.rect(screen, (17, 21, 27), panel, border_radius=8)
    pygame.draw.rect(screen, (80, 91, 105), panel, width=1, border_radius=8)

    title = font.render("IK control command bars", True, (238, 241, 245))
    screen.blit(title, (panel.x + 20, panel.y + 18))
    mode = "auto best-effector reach" if viewer.ik_auto_reach else "manual joints"
    radius_line = f"{mode} | target r {viewer.ik_target_radius_min_m:.2f}..{viewer.ik_target_radius_max_m:.2f} m"
    screen.blit(small_font.render(radius_line, True, (190, 201, 214)), (panel.x + 20, panel.y + 52))
    screen.blit(small_font.render("no gravity/contact", True, (155, 169, 186)), (panel.x + 20, panel.y + 72))

    for control in overlay.controls:
        spec = description.joint_ranges[control.spec_name]
        value = joint_command_deg(viewer, description, control.key) if values is None else values[control.key]
        active = overlay.active_key == control.key
        selected = command_reaches_active_effector(control.key, viewer.ik_active_effector) if selected_keys is None else control.key in selected_keys
        label_color = (232, 240, 249) if control.key in HEAD_COMMAND_KEYS else (181, 193, 207)
        if selected:
            label_color = (167, 243, 208)
        if active:
            label_color = (255, 223, 128)
        label = small_font.render(f"{control.label:<18} {value:7.2f}", True, label_color)
        screen.blit(label, (panel.x + 22, control.rect.y - 10))

        pygame.draw.rect(screen, (48, 56, 67), control.rect, border_radius=4)
        zero_x = control.rect.left
        if spec.min_deg < 0.0 < spec.max_deg:
            zero_t = (0.0 - spec.min_deg) / (spec.max_deg - spec.min_deg)
            zero_x = int(control.rect.left + zero_t * control.rect.width)
            pygame.draw.line(
                screen,
                (113, 128, 145),
                (zero_x, control.rect.top - 4),
                (zero_x, control.rect.bottom + 4),
                1,
            )
        fraction = 0. if spec.max_deg == spec.min_deg else clamp((value-spec.min_deg)/(spec.max_deg-spec.min_deg), 0., 1.)
        knob_x = int(control.rect.left + fraction*control.rect.width)
        fill_left = min(zero_x, knob_x)
        fill_width = max(2, abs(knob_x - zero_x))
        bar_color = (124, 93, 196) if control.key in HEAD_COMMAND_KEYS else (70, 125, 156)
        if selected:
            bar_color = (52, 180, 135)
        pygame.draw.rect(
            screen,
            bar_color,
            pygame.Rect(fill_left, control.rect.top, fill_width, control.rect.height),
            border_radius=4,
        )
        knob_color = (255, 217, 120) if active else (181, 219, 246)
        pygame.draw.circle(screen, knob_color, (knob_x, control.rect.centery), 8)

    target_status = "target pending"
    if viewer.ik_target_m is not None:
        winner = viewer.ik_active_effector or "none"
        target_status = f"winner {winner} | reach residual {viewer.ik_target_error_m:.3f} m"
    status = overlay.status or target_status
    status_color = (252, 211, 77) if viewer.ik_auto_reach else (155, 169, 186)
    screen.blit(small_font.render(status, True, status_color), (panel.x + 20, panel.bottom - 42))


def add_scalar_tuning_control(
    controls: list[TuningControl],
    group_name: str,
    target_name: str,
    label: str,
    original_value: float,
    enabled: bool,
) -> None:
    if not enabled:
        return
    lower, upper = slider_bounds(original_value, zero_span=0.05)
    if group_name == "geometry" and target_name == "front_body_fraction":
        lower = max(0.0, lower)
        upper = min(1.0, upper)
    controls.append(
        TuningControl(
            kind="scalar",
            group_name=group_name,
            target_name=target_name,
            field_name="value",
            label=label,
            original_value=original_value,
            lower=lower,
            upper=upper,
        )
    )


def build_tuning_overlay(description: DogDescription) -> TuningOverlay:
    controls: list[TuningControl] = []
    for key, enabled in description.geometry.visual_tuning.items():
        add_scalar_tuning_control(
            controls,
            group_name="geometry",
            target_name=key,
            label=key,
            original_value=float(getattr(description.geometry, key)),
            enabled=enabled,
        )

    add_scalar_tuning_control(
        controls,
        group_name="viewer",
        target_name="body_z_m",
        label="body_z_m",
        original_value=description.viewer.body_z_m,
        enabled=description.viewer.visual_tuning.get("body_z_m", False),
    )

    for attr_name, yaml_name in (
        ("upper_m", "upper"),
        ("lower_m", "lower"),
        ("distal_endpoint_m", "distal_endpoint"),
    ):
        add_scalar_tuning_control(
            controls,
            group_name="viewer.links_m",
            target_name=attr_name,
            label=yaml_name,
            original_value=float(getattr(description.viewer.links, attr_name)),
            enabled=description.viewer.links.visual_tuning.get(attr_name, False),
        )

    for key, enabled in description.viewer.head_claw.visual_tuning.items():
        add_scalar_tuning_control(
            controls,
            group_name="viewer.head_claw",
            target_name=key,
            label=key,
            original_value=float(getattr(description.viewer.head_claw, key)),
            enabled=enabled,
        )

    for joint_name, spec in description.joint_ranges.items():
        if not spec.visual_tuning:
            continue
        for field_name in ("min_deg", "max_deg"):
            original_value = float(getattr(spec, field_name))
            lower, upper = slider_bounds(original_value, zero_span=1.0)
            controls.append(
                TuningControl(
                    kind="range",
                    group_name="joint_ranges_deg",
                    target_name=joint_name,
                    field_name=field_name,
                    label="min" if field_name == "min_deg" else "max",
                    original_value=original_value,
                    lower=lower,
                    upper=upper,
                )
            )
    return TuningOverlay(controls=controls)


def layout_tuning_overlay(overlay: TuningOverlay, screen_size: tuple[int, int]) -> None:
    width, height = screen_size
    panel_width = min(760, max(520, width - 32))
    panel_x = max(16, width - panel_width - 20)
    panel_y = 20
    y = panel_y + 76
    last_group = ""
    slider_left = panel_x + min(420, panel_width - 220)

    for control in overlay.controls:
        group_label = control.target_name if control.kind == "range" else control.group_name
        if group_label != last_group:
            y += 34
            last_group = group_label
        control.rect = pygame.Rect(slider_left, y + 12, panel_x + panel_width - slider_left - 42, 12)
        y += 42

    panel_height = max(170, min(height - 40, y - panel_y + 70))
    overlay.panel_rect = pygame.Rect(panel_x, panel_y, panel_width, panel_height)
    overlay.save_button = pygame.Rect(panel_x + panel_width - 112, panel_y + 18, 88, 38)


def slider_value_from_x(control: TuningControl, mouse_x: int) -> float:
    if control.rect.width <= 0 or abs(control.upper - control.lower) < 1e-12:
        return control.lower
    t = (mouse_x - control.rect.left) / control.rect.width
    t = max(0.0, min(1.0, t))
    return control.lower + t * (control.upper - control.lower)


def slider_x_from_value(control: TuningControl, value: float) -> int:
    if abs(control.upper - control.lower) < 1e-12:
        return control.rect.left
    t = (value - control.lower) / (control.upper - control.lower)
    t = max(0.0, min(1.0, t))
    return int(control.rect.left + t * control.rect.width)


def tuning_control_value(description: DogDescription, control: TuningControl) -> float:
    if control.kind == "range":
        return float(getattr(description.joint_ranges[control.target_name], control.field_name))
    if control.group_name == "geometry":
        return float(getattr(description.geometry, control.target_name))
    if control.group_name == "viewer":
        return float(getattr(description.viewer, control.target_name))
    if control.group_name == "viewer.links_m":
        return float(getattr(description.viewer.links, control.target_name))
    if control.group_name == "viewer.head_claw":
        return float(getattr(description.viewer.head_claw, control.target_name))
    raise ValueError(f"Unknown tuning control group: {control.group_name}")


def normalized_scalar_tuning_value(description: DogDescription, control: TuningControl, value: float) -> float:
    if control.group_name == "geometry" and control.target_name == "front_body_fraction":
        return max(0.0, min(1.0, value))
    if control.group_name == "geometry" and control.target_name == "body_length_total_m":
        return max(description.geometry.waist_joint_spacing_m + 1e-6, value)
    if control.group_name == "geometry" and control.target_name == "waist_joint_spacing_m":
        return max(1e-6, min(description.geometry.body_length_total_m - 1e-6, value))
    return value


def set_scalar_tuning_value(description: DogDescription, control: TuningControl, value: float) -> None:
    value = normalized_scalar_tuning_value(description, control, value)
    if control.group_name == "geometry":
        setattr(description.geometry, control.target_name, value)
    elif control.group_name == "viewer":
        setattr(description.viewer, control.target_name, value)
    elif control.group_name == "viewer.links_m":
        setattr(description.viewer.links, control.target_name, value)
    elif control.group_name == "viewer.head_claw":
        setattr(description.viewer.head_claw, control.target_name, value)
    else:
        raise ValueError(f"Unknown tuning control group: {control.group_name}")


def set_tuned_control_value(
    description: DogDescription,
    viewer: ViewerState,
    overlay: TuningOverlay,
    control: TuningControl,
    value: float,
) -> None:
    if control.kind == "scalar":
        set_scalar_tuning_value(description, control, value)
        viewer.sim_time = 0.0
        overlay.status = "unsaved changes"
        overlay.dirty = True
        return

    spec = description.joint_ranges[control.target_name]
    min_deg = spec.min_deg
    max_deg = spec.max_deg
    if control.field_name == "min_deg":
        min_deg = min(value, max_deg)
    else:
        max_deg = max(value, min_deg)

    bias_deg = 0.5 * (min_deg + max_deg)
    amp_deg = 0.5 * max(0.0, max_deg - min_deg)
    description.joint_ranges[control.target_name] = JointRange(
        visual_tuning=spec.visual_tuning,
        bias_deg=bias_deg,
        amp_deg=amp_deg,
        min_deg=min_deg,
        max_deg=max_deg,
    )
    viewer.sim_time = 0.0
    overlay.status = "unsaved changes"
    overlay.dirty = True


def save_tuning_overlay(path: Path, description: DogDescription, overlay: TuningOverlay) -> None:
    try:
        save_dog_description(path, description)
    except OSError as exc:
        overlay.status = f"save failed: {exc}"
        return
    overlay.status = f"saved: {path.name}"
    overlay.dirty = False


def handle_tuning_overlay_event(
    event: pygame.event.Event,
    viewer: ViewerState,
    overlay: TuningOverlay,
    description: DogDescription,
    config_path: Path,
) -> bool:
    if not viewer.show_tuning:
        return False

    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        if not overlay.panel_rect.collidepoint(event.pos):
            return False
        if overlay.controls and overlay.save_button.collidepoint(event.pos):
            save_tuning_overlay(config_path, description, overlay)
            return True
        for i, control in enumerate(overlay.controls):
            if control.rect.inflate(0, 18).collidepoint(event.pos):
                overlay.active_index = i
                set_tuned_control_value(description, viewer, overlay, control, slider_value_from_x(control, event.pos[0]))
                return True
        return True

    if event.type == pygame.MOUSEMOTION and overlay.active_index is not None:
        control = overlay.controls[overlay.active_index]
        set_tuned_control_value(description, viewer, overlay, control, slider_value_from_x(control, event.pos[0]))
        return True

    if event.type == pygame.MOUSEBUTTONUP and event.button == 1 and overlay.active_index is not None:
        overlay.active_index = None
        return True

    return False


def draw_tuning_overlay(
    screen: pygame.Surface,
    font: pygame.font.Font,
    small_font: pygame.font.Font,
    viewer: ViewerState,
    overlay: TuningOverlay,
    description: DogDescription,
) -> None:
    if not viewer.show_tuning:
        return

    panel = overlay.panel_rect
    pygame.draw.rect(screen, (19, 23, 29), panel, border_radius=8)
    pygame.draw.rect(screen, (74, 84, 97), panel, width=1, border_radius=8)

    title = font.render("visual tuning", True, (238, 241, 245))
    screen.blit(title, (panel.x + 20, panel.y + 22))

    save_color = (69, 125, 89) if overlay.controls else (50, 55, 62)
    if overlay.dirty:
        save_color = (112, 91, 53)
    pygame.draw.rect(screen, save_color, overlay.save_button, border_radius=6)
    pygame.draw.rect(screen, (128, 141, 155), overlay.save_button, width=1, border_radius=6)
    save_label = small_font.render("Save", True, (238, 241, 245) if overlay.controls else (130, 139, 150))
    screen.blit(save_label, save_label.get_rect(center=overlay.save_button.center))

    if not overlay.controls:
        msg1 = small_font.render("no visual_tuning: true items", True, (168, 178, 190))
        msg2 = small_font.render("enable items in vendor/reference/urdf/chihuahua/lists.md", True, (128, 139, 152))
        screen.blit(msg1, (panel.x + 20, panel.y + 86))
        screen.blit(msg2, (panel.x + 20, panel.y + 116))
        return

    last_group = ""
    for control in overlay.controls:
        value = tuning_control_value(description, control)
        group_label = control.target_name if control.kind == "range" else control.group_name
        if group_label != last_group:
            header = small_font.render(group_label, True, (218, 225, 233))
            screen.blit(header, (panel.x + 20, control.rect.y - 25))
            last_group = group_label

        label = small_font.render(f"{control.label} {value:7.3f}", True, (178, 188, 200))
        screen.blit(label, (panel.x + 38, control.rect.y - 8))

        pygame.draw.rect(screen, (51, 59, 69), control.rect, border_radius=4)
        knob_x = slider_x_from_value(control, value)
        active = overlay.active_index is not None and overlay.controls[overlay.active_index] is control
        knob_color = (255, 217, 120) if active else (196, 216, 239)
        pygame.draw.circle(screen, knob_color, (knob_x, control.rect.centery), 11)

    status = overlay.status or "drag bars"
    status_color = (215, 199, 142) if overlay.dirty else (139, 151, 164)
    status_surface = small_font.render(status, True, status_color)
    screen.blit(status_surface, (panel.x + 20, panel.bottom - 38))


def draw_status_panel(screen, font, small_font, viewer, lines, help_lines):
    height = 40 + len(lines)*34 + (12 + len(help_lines)*30 if viewer.show_help else 0)
    panel = pygame.Rect(16, 16, min(screen.get_width()-32, 1080), height)
    pygame.draw.rect(screen, (22, 27, 33), panel, border_radius=8)
    pygame.draw.rect(screen, (70, 79, 91), panel, width=1, border_radius=8)
    y = panel.y+20
    for i, line in enumerate(lines):
        surface = font.render(line, True, (238, 241, 245) if i == 0 else (207, 214, 222))
        if surface.get_width() > panel.width-40:
            scale = (panel.width-40)/surface.get_width()
            surface = pygame.transform.smoothscale(surface, (panel.width-40, max(1, int(surface.get_height()*scale))))
        screen.blit(surface, (panel.x+20, y))
        y += 34
    if viewer.show_help:
        y += 12
        for line in help_lines:
            screen.blit(small_font.render(line, True, (158, 169, 181)), (panel.x+20, y))
            y += 30


def draw_text_panel(
    screen: pygame.Surface,
    font: pygame.font.Font,
    small_font: pygame.font.Font,
    viewer: ViewerState,
    metrics: dict[str, float],
    telemetry: BasicMotionTelemetry,
    fps: float,
) -> None:
    com = telemetry.model.com_m
    margin = telemetry.worst_margin.continuous_margin
    lines = [
        (
            f"basic motion mass/torque | waist yaw {viewer.waist_deg:+.1f} deg "
            f"| pitch {viewer.waist_pitch_deg:+.1f} deg | {'paused' if viewer.motion_paused else 'live'} | fps {fps:4.1f}"
        ),
        f"mass {telemetry.model.total_mass_kg:.3f} kg | COM x {com[0]:+.3f} y {com[1]:+.3f} z {com[2]:+.3f} m",
        (
            f"worst margin {margin:.2f}x | {telemetry.worst_margin.joint} "
            f"{telemetry.worst_margin.required_torque_nm:.3f} Nm"
        ),
        f"largest torque {telemetry.largest_torque.joint} {telemetry.largest_torque.required_torque_nm:.3f} Nm",
        f"joint fill seismic scale 0..{telemetry.largest_torque.required_torque_nm:.3f} Nm global",
        (
            f"max XY target reach {metrics['max_reach_xy']:.3f} m | target residual {metrics['max_target_residual_m']:.3f} m "
            f"| toe z {metrics['min_toe_z']:.3f}..{metrics['max_toe_z']:.3f} m"
        ),
        "rough placeholders | no CAD mass, no FEM, no gravity/contact",
    ]
    if viewer.dof_solo:
        lines.append(f"DOF solo {viewer.dof_index % len(DOF_KEYS) + 1:02d}/{len(DOF_KEYS)} | {active_dof_key(viewer)}")

    help_lines = [
            "left/right or A/D: waist yaw    up/down or W/S: waist pitch",
            "space: freeze motion",
            "M: 21-DOF solo    N: next solo DOF",
            "B: joint babble    ,/.: babble amplitude",
            "G: IK control command bars    R: random best-effector reach auto/manual",
            "left-drag mouse: orbit camera    wheel: zoom",
            "Y: material/torque overlay    T: geometry tuning overlay",
            "1: Chihuahua    2: Go2    3: Aibo ERS-7    4: Pupper v3",
            "P: screenshot    ?: help    Esc: quit",
        ]
    draw_status_panel(screen, font, small_font, viewer, lines, help_lines)


def clamp_joint_degrees(value: float, spec: JointRange) -> float:
    return max(spec.min_deg, min(spec.max_deg, value))


def update_autoplay(viewer: ViewerState, description: DogDescription) -> None:
    if viewer.motion_paused:
        return
    initialize_joint_commands(viewer, description)
    if viewer.waist_babble or viewer.dof_solo:
        for key in ("waist:yaw", "waist:pitch"):
            command_key = dof_to_command_key(key)
            set_joint_command_deg(
                viewer,
                description,
                command_key,
                math.degrees(ranged_joint_angle(viewer, key, description.joint_ranges[command_spec_name(command_key)])),
            )
    if viewer.joint_babble or viewer.dof_solo:
        for key in DOF_KEYS:
            if key.startswith("waist:"):
                continue
            command_key = dof_to_command_key(key)
            set_joint_command_deg(
                viewer,
                description,
                command_key,
                math.degrees(ranged_joint_angle(viewer, key, description.joint_ranges[command_spec_name(command_key)])),
            )


def handle_key(event: pygame.event.Event, viewer: ViewerState, description: DogDescription) -> bool:
    yaw_spec = description.joint_ranges["waist_yaw"]
    pitch_spec = description.joint_ranges["waist_pitch"]
    if event.key in (pygame.K_ESCAPE, pygame.K_q):
        return False
    if event.key in (pygame.K_LEFT, pygame.K_a):
        viewer.waist_babble = False
        viewer.waist_deg = clamp_joint_degrees(viewer.waist_deg - 2.0, yaw_spec)
        set_joint_command_deg(viewer, description, "waist_yaw", viewer.waist_deg)
    elif event.key in (pygame.K_RIGHT, pygame.K_d):
        viewer.waist_babble = False
        viewer.waist_deg = clamp_joint_degrees(viewer.waist_deg + 2.0, yaw_spec)
        set_joint_command_deg(viewer, description, "waist_yaw", viewer.waist_deg)
    elif event.key in (pygame.K_UP, pygame.K_w):
        viewer.waist_babble = False
        viewer.waist_pitch_deg = clamp_joint_degrees(viewer.waist_pitch_deg + 2.0, pitch_spec)
        set_joint_command_deg(viewer, description, "waist_pitch", viewer.waist_pitch_deg)
    elif event.key in (pygame.K_DOWN, pygame.K_s):
        viewer.waist_babble = False
        viewer.waist_pitch_deg = clamp_joint_degrees(viewer.waist_pitch_deg - 2.0, pitch_spec)
        set_joint_command_deg(viewer, description, "waist_pitch", viewer.waist_pitch_deg)
    elif event.key == pygame.K_SPACE:
        viewer.motion_paused = not viewer.motion_paused
    elif event.key == pygame.K_b:
        viewer.joint_babble = not viewer.joint_babble
    elif event.key == pygame.K_m:
        viewer.dof_solo = not viewer.dof_solo
        viewer.sim_time = 0.0
    elif event.key == pygame.K_n:
        viewer.dof_solo = True
        viewer.dof_index = (viewer.dof_index + 1) % len(DOF_KEYS)
        viewer.sim_time = 0.0
    elif event.key == pygame.K_t:
        viewer.show_tuning = not viewer.show_tuning
    elif event.key == pygame.K_y:
        viewer.show_materials = not viewer.show_materials
    elif event.key == pygame.K_g:
        viewer.show_ik = not viewer.show_ik
    elif event.key == pygame.K_r:
        viewer.ik_auto_reach = not viewer.ik_auto_reach
        if viewer.ik_auto_reach:
            viewer.ik_target_m = None
            viewer.ik_active_effector = ""
            viewer.ik_active_commands_deg = {}
            viewer.ik_effector_errors_m = {}
            viewer.ik_arbitration_age_s = 0.0
    elif event.key == pygame.K_COMMA:
        viewer.babble_scale = max(0.0, viewer.babble_scale - 0.10)
    elif event.key == pygame.K_PERIOD:
        viewer.babble_scale = min(2.0, viewer.babble_scale + 0.10)
    elif event.key in (pygame.K_SLASH, pygame.K_QUESTION):
        viewer.show_help = not viewer.show_help
    return True


def save_screenshot(screen: pygame.Surface, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(screen, path)
    print(f"saved screenshot: {path}")


@dataclass(frozen=True)
class UrdfMassSnapshot:
    total_mass_kg: float
    com_m: np.ndarray


def build_urdf_material_overlay() -> MaterialOverlay:
    return MaterialOverlay("URDF relative density", [MaterialControl(
        "density_ratio", "density", "x URDF", 1., 1., 1., .5, 1.5)])


def make_urdf_telemetry(state: UrdfViewerState, poses: dict[str, np.ndarray]) -> BasicMotionTelemetry:
    ratio = state.material_overlay.controls[0].value_si
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("URDF relative density must be finite and positive")
    elements = {name: basic_motion.MassElement(name, "urdf_link", link.mass * ratio,
                poses[name][:3, :3] @ link.com + poses[name][:3, 3])
                for name, link in state.model.links.items()}
    descendants = {name: {name} for name in state.model.links}
    for joint in reversed(state.model.joints):
        descendants[joint.parent].update(descendants[joint.child])
    rows = []
    alpha = basic_motion.BasicMotionAssumptions().joint_angular_accel_rad_s2
    for joint in state.model.movable:
        frame = poses[joint.parent] @ joint.transform
        required = basic_motion.inertia_torque([elements[n] for n in descendants[joint.child]],
                                         frame[:3, 3], frame[:3, :3] @ joint.axis, alpha)
        margin = None if joint.effort is None else basic_motion.margin(joint.effort, required)
        rows.append(basic_motion.TorqueRow(state.model.name, joint.name, "URDF effort",
                    required, 0., joint.effort if joint.effort is not None else 0., None, margin,
                    "free-space point-mass inertia; alpha=10 rad/s2; continuous torque unavailable"))
    if not rows:
        raise ValueError("URDF has no movable joints for torque estimation")
    finite = [row for row in rows if row.max_margin is not None]
    worst = min(finite, key=lambda row: row.max_margin) if finite else rows[0]
    mass, com = state.model.mass_com(poses)
    return BasicMotionTelemetry(None, UrdfMassSnapshot(mass * ratio, com), rows, worst,
                           max(rows, key=lambda row: row.required_torque_nm), "URDF effort")


@dataclass
class JointControlDescription:
    joint_ranges: dict[str, JointRange]


@dataclass
class UrdfViewerState:
    model: urdf.UrdfModel
    material_overlay: MaterialOverlay = field(default_factory=build_urdf_material_overlay)
    camera: Camera = field(default_factory=Camera)
    angles: dict[str, float] = field(default_factory=dict)
    root_transform: np.ndarray = field(default_factory=lambda: np.eye(4))
    selected: int = 0
    solo: bool = False
    autoplay: bool = True
    scale: float = 1.0
    show_bounds: bool = False
    target: np.ndarray | None = None
    command_overlay: IkOverlay = field(default_factory=lambda: IkOverlay([]))
    control_description: JointControlDescription = field(default_factory=lambda: JointControlDescription({}))
    directions: dict[str, float] = field(default_factory=dict)
    target_age: float = 0.0
    reach_age: float = 0.0
    effector: str = ""
    reach_error: float = 0.0
    reach_commands: dict[str, float] = field(default_factory=dict)

    @property
    def active_joint(self) -> urdf.Joint:
        return self.model.movable[self.selected]


def create_urdf_viewer(key: str, args: argparse.Namespace) -> UrdfViewerState:
    model = urdf.load_urdf(urdf.MODEL_PATHS[key])
    state = UrdfViewerState(model, autoplay=not args.no_babble,
                            solo=args.dof_solo, scale=args.babble_scale)
    state.command_overlay = IkOverlay([IkJointControl(j.name, j.name, j.name) for j in model.movable])
    state.control_description = JointControlDescription({j.name: JointRange(
        False, 0., 0., j.lower_deg, j.upper_deg) for j in model.movable})
    state.selected = args.dof_index % len(model.movable)
    state.angles = {j.name: 0.0 for j in model.movable}
    if key == "go2":
        state.angles.update({j.name: 45.0 if "thigh" in j.name else -90.0
                             for j in model.movable if "thigh" in j.name or "calf" in j.name})
    elif key == "aibo":
        # Aibo's source uses +Y forward; align it with the viewer's +X.
        state.root_transform[:3, :3] = urdf.rotation(np.array([0., 0., 1.]), -math.pi / 2)
    state.angles = {j.name: j.clamp(state.angles[j.name]) for j in model.movable}
    poses = model.forward(state.angles, state.root_transform)
    points = urdf_scene_points(model, poses)
    state.root_transform[2, 3] -= float(points[:, 2].min())
    fit_urdf_camera(state)
    return state


def urdf_scene_points(model: urdf.UrdfModel, poses: dict[str, np.ndarray]) -> np.ndarray:
    points = [t[:3, 3] for t in poses.values()]
    for link in model.links.values():
        t = poses[link.name]
        points.extend(link.edges.reshape(-1, 3) @ t[:3, :3].T + t[:3, 3])
    return np.asarray(points)


def fit_urdf_camera(state: UrdfViewerState) -> None:
    points = urdf_scene_points(state.model, state.model.forward(state.angles, state.root_transform))
    state.camera.target = (points.min(0) + points.max(0)) / 2
    state.camera.distance = max(0.65, float(np.linalg.norm(np.ptp(points, axis=0))) * 1.7)


def update_urdf_motion(state: UrdfViewerState, dt: float, paused: bool) -> None:
    if paused or not state.autoplay:
        return
    for i, joint in enumerate(state.model.movable):
        if not state.solo or i == state.selected:
            direction = state.directions.get(joint.name, 1 if i % 2 == 0 else -1)
            value = state.angles[joint.name] + dt * 60 * state.scale * direction
            if value >= joint.upper_deg:
                direction = -1
            elif value <= joint.lower_deg:
                direction = 1
            state.angles[joint.name] = joint.clamp(value)
            state.directions[joint.name] = direction


def update_urdf_reach(state: UrdfViewerState, viewer: ViewerState,
                      rng: np.random.Generator, dt: float) -> None:
    if not viewer.show_ik or not viewer.ik_auto_reach:
        return
    if viewer.motion_paused and state.target is not None:
        return
    state.target_age += min(dt, 1 / 60)
    state.reach_age += min(dt, 1 / 60)
    if state.target is None or state.target_age >= viewer.ik_target_period_s:
        _, com = state.model.mass_com(state.model.forward(state.angles, state.root_transform))
        state.target = random_target_near_com(com, rng, viewer.ik_target_radius_min_m,
                                             viewer.ik_target_radius_max_m)
        state.target_age = 0.
        state.reach_commands = {}
    if not state.reach_commands or state.reach_age >= viewer.ik_arbitration_period_s:
        effectors = [name for name in state.model.links if name.endswith(("_foot", "_paw")) or name == "head"]
        if not effectors:
            raise ValueError("URDF has no configured reach effectors")
        candidates = [(name, *urdf.solve_reach(state.model, state.angles, state.root_transform,
                                               state.target, name)) for name in effectors]
        state.effector, commands, state.reach_error = min(candidates, key=lambda c: c[2])
        parents = {j.child: j for j in state.model.joints}
        state.reach_commands = {}
        link = state.effector
        while link in parents:
            joint = parents[link]
            if joint.kind != "fixed":
                state.reach_commands[joint.name] = commands[joint.name]
            link = joint.parent
        state.reach_age = 0.
    state.angles.update(state.reach_commands)
    poses = state.model.forward(state.angles, state.root_transform)
    state.reach_error = float(np.linalg.norm(urdf.effector_point(state.model, poses, state.effector)-state.target))


def handle_urdf_key(event: pygame.event.Event, viewer: ViewerState, state: UrdfViewerState) -> bool:
    if event.key in (pygame.K_ESCAPE, pygame.K_q):
        return False
    if event.key == pygame.K_SPACE:
        viewer.motion_paused = not viewer.motion_paused
    elif event.key == pygame.K_b:
        state.autoplay = not state.autoplay
    elif event.key == pygame.K_m:
        state.solo = not state.solo
        state.autoplay = True
        viewer.ik_auto_reach = False
    elif event.key in (pygame.K_n, pygame.K_RIGHTBRACKET, pygame.K_DOWN):
        state.selected = (state.selected + 1) % len(state.model.movable)
    elif event.key in (pygame.K_LEFTBRACKET, pygame.K_UP):
        state.selected = (state.selected - 1) % len(state.model.movable)
    elif event.key in (pygame.K_LEFT, pygame.K_a, pygame.K_RIGHT, pygame.K_d):
        state.autoplay = False
        viewer.ik_auto_reach = False
        direction = -1 if event.key in (pygame.K_LEFT, pygame.K_a) else 1
        state.angles[state.active_joint.name] = state.active_joint.clamp(state.angles[state.active_joint.name] + direction * (15 if event.mod & pygame.KMOD_SHIFT else 2))
    elif event.key == pygame.K_COMMA:
        state.scale = max(0., state.scale - .1)
    elif event.key == pygame.K_PERIOD:
        state.scale += .1
    elif event.key == pygame.K_r:
        viewer.ik_auto_reach = not viewer.ik_auto_reach
        state.target = None
        state.command_overlay.status = ""
    elif event.key == pygame.K_g:
        viewer.show_ik = not viewer.show_ik
    elif event.key == pygame.K_y:
        viewer.show_materials = not viewer.show_materials
    elif event.key == pygame.K_v:
        state.show_bounds = not state.show_bounds
    elif event.key == pygame.K_f:
        fit_urdf_camera(state)
    elif event.key == pygame.K_0:
        state.angles = {j.name: j.clamp(0.) for j in state.model.movable}
        state.autoplay = False
        viewer.ik_auto_reach = False
    elif event.key in (pygame.K_SLASH, pygame.K_QUESTION):
        viewer.show_help = not viewer.show_help
    return True


def handle_urdf_mouse(event: pygame.event.Event, state: UrdfViewerState, viewer: ViewerState) -> bool:
    def write(key, value):
        state.selected = next(i for i, j in enumerate(state.model.movable) if j.name == key)
        state.angles[key] = state.active_joint.clamp(value)
        state.autoplay = False
    return handle_ik_overlay_event(event, viewer, state.command_overlay,
                                       state.control_description, set_value=write)


def urdf_joint_groups(model: urdf.UrdfModel, poses: dict[str, np.ndarray]) -> list[list[urdf.Joint]]:
    """Group coincident display anchors; kinematic axes remain unchanged."""
    groups: list[list[urdf.Joint]] = []
    for joint in model.movable:
        point = model.joint_point(joint, poses)
        for group in groups:
            if np.linalg.norm(point - model.joint_point(group[0], poses)) < 1e-9:
                group.append(joint)
                break
        else:
            groups.append([joint])
    return groups


def draw_urdf_viewer(screen: pygame.Surface, font: pygame.font.Font, small_font: pygame.font.Font,
                     viewer: ViewerState, state: UrdfViewerState, key: str) -> None:
    screen.fill((12, 15, 19))
    state.camera.focal = min(screen.get_size()) * .8
    poses = state.model.forward(state.angles, state.root_transform)
    telemetry = make_urdf_telemetry(state, poses)
    torque_rows = {row.joint: row for row in telemetry.torque_rows}
    commands: list[DrawCommand] = []
    draw_grid(commands, state.camera, screen.get_size())
    for link in state.model.links.values():
        t = poses[link.name]
        if state.show_bounds:
            edges = link.edges @ t[:3, :3].T + t[:3, 3]
            for a, b in edges:
                add_line(commands, state.camera, screen.get_size(), a, b, (68, 84, 104), 1)
    root_link = state.model.links[state.model.root]
    root_pose = poses[state.model.root]
    root_center = (root_pose[:3, :3] @ root_link.edges.reshape(-1, 3).mean(0) + root_pose[:3, 3]
                   if root_link.edges.size else root_pose[:3, 3])
    incoming = {j.child: j for j in state.model.joints}
    explicit_skeleton = state.model.name in ("go2_description", "Aibo")
    if explicit_skeleton:
        for a, b in state.model.skeleton_segments(poses):
            add_line(commands, state.camera, screen.get_size(), a, b, LINK_GRAY, 4)
    # Preserve Pupper's existing four-mount outline.
    outline_mounts = state.model.name == "pupper_v3" and bool(state.model.display_anchors)
    if outline_mounts:
        mounts = [state.model.joint_point(j, poses) for j in state.model.joints if j.parent == state.model.root]
        mounts.sort(key=lambda p: math.atan2(p[1]-root_center[1], p[0]-root_center[0]))
        for a, b in zip(mounts, mounts[1:]+mounts[:1]):
            add_line(commands, state.camera, screen.get_size(), a, b, LINK_GRAY, 4)
    for j in state.model.joints:
        t = poses[j.child]
        point = state.model.joint_point(j, poses)
        parent_joint = incoming.get(j.parent)
        anchor = state.model.joint_point(parent_joint, poses) if parent_joint else root_center
        if not explicit_skeleton and (parent_joint or not outline_mounts):
            add_line(commands, state.camera, screen.get_size(), anchor, point, LINK_GRAY, 4)
        if j.kind != "fixed":
            active = j.name == state.active_joint.name
            color = seismic_torque_color(torque_rows[j.name].required_torque_nm, telemetry.largest_torque.required_torque_nm)
            # Child frame makes colocated joints and leaf rotations visible.
            for i, axis_color in enumerate(((205, 85, 85), (90, 182, 120), (88, 135, 220)) if state.show_bounds else ()):
                add_line(commands, state.camera, screen.get_size(), point, point + t[:3, i] * .035, axis_color, 2)
            if active and state.show_bounds:
                axis = (poses[j.parent] @ j.transform)[:3, :3] @ j.axis
                axis = axis / np.linalg.norm(axis) * .06
                add_line(commands, state.camera, screen.get_size(), point-axis, point+axis, color, 3)
    joint_groups = urdf_joint_groups(state.model, poses)
    for group in joint_groups:
        point = state.model.joint_point(group[0], poses)
        # Outer-to-inner disks expose every coincident joint's torque color.
        for index, joint in enumerate(group):
            radius = 10 + 5 * (len(group) - index - 1)
            color = seismic_torque_color(torque_rows[joint.name].required_torque_nm,
                                         telemetry.largest_torque.required_torque_nm)
            add_joint(commands, state.camera, screen.get_size(), point, radius + 1, (12, 15, 19), False)
            add_joint(commands, state.camera, screen.get_size(), point, radius, color, False)
    mass, com = telemetry.model.total_mass_kg, telemetry.model.com_m
    add_joint(commands, state.camera, screen.get_size(), com, 7, (126, 235, 210))
    if state.target is not None and viewer.show_ik:
        endpoint = urdf.effector_point(state.model, poses, state.effector) if state.effector else None
        draw_reach_markers(commands, state.camera, screen.get_size(), com, state.target, state.reach_error, endpoint)
    render_commands(screen, commands)
    for group in joint_groups:
        if len(group) > 1:
            projected = project(state.model.joint_point(group[0], poses), state.camera, screen.get_size())
            if projected is not None:
                (x, y), _ = projected
                label = small_font.render(f"{len(group)} DOF", True, (225, 230, 238), (12, 15, 19))
                screen.blit(label, (x + 13 + 5 * (len(group) - 1), y - label.get_height() // 2))
    margin = telemetry.worst_margin.max_margin
    margin_text = "N/A" if margin is None else f"{margin:.2f}x"
    lines = [
        f"basic motion mass/torque | {urdf.MODEL_LABELS[key]} | {'paused' if viewer.motion_paused else 'live'}",
        f"mass {mass:.3f} kg | COM x {com[0]:+.3f} y {com[1]:+.3f} z {com[2]:+.3f} m",
        f"URDF effort margin {margin_text} | {telemetry.worst_margin.joint}",
        f"largest torque {telemetry.largest_torque.joint} {telemetry.largest_torque.required_torque_nm:.3f} Nm",
        f"joint fill seismic scale 0..{telemetry.largest_torque.required_torque_nm:.3f} Nm global",
        f"target residual {state.reach_error:.3f} m | {len(state.model.movable)} DOF / {len(joint_groups)} joint markers | URDF limits",
        "URDF mass assumptions | no FEM, no gravity/contact",
    ]
    if state.solo:
        lines.append(f"DOF solo {state.selected+1:02d}/{len(state.model.movable)} | {state.active_joint.name}")
    help_lines = [
        "left/right or A/D: selected joint    up/down: select joint",
        "space: freeze motion",
        "M: DOF solo    N: next solo DOF",
        "B: joint motion    ,/.: motion speed",
        "G: IK control command bars    R: random best-effector reach auto/manual",
        "left-drag mouse: orbit camera    wheel: zoom",
        "Y: material/torque overlay    V: mesh bounds    F: fit camera",
        "1: Chihuahua    2: Go2    3: Aibo ERS-7    4: Pupper v3",
        "P: screenshot    ?: help    Esc: quit",
    ]
    draw_status_panel(screen, font, small_font, viewer, lines, help_lines)
    overlay = state.material_overlay
    layout_material_overlay(overlay, screen.get_size(), None)
    overlay.status = "all link masses scaled | Aibo source placeholders" if key == "aibo" else "all link masses scaled | URDF effort limit"
    draw_material_overlay(screen, font, small_font, viewer, overlay, telemetry)
    layout_ik_overlay(state.command_overlay, screen.get_size(), [overlay.panel_rect] if viewer.show_materials else [])
    ui = replace(viewer, joint_commands_deg=state.angles,
                 ik_target_m=state.target, ik_active_effector=state.effector,
                 ik_target_error_m=state.reach_error)
    draw_ik_overlay(screen, font, small_font, ui, state.command_overlay,
                        state.control_description, telemetry, values=state.angles,
                        selected_keys=set(state.reach_commands) if viewer.ik_auto_reach else set())


def run_viewer(args: argparse.Namespace) -> None:
    if args.headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    pygame.init()
    pygame.display.set_caption(f"Mass/linkage viewer | {args.model}")
    pygame.key.set_repeat(250, 35)
    screen = pygame.display.set_mode((args.width, args.height))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Menlo,Consolas,monospace", 24)
    small_font = pygame.font.SysFont("Menlo,Consolas,monospace", 20)

    description = load_dog_description(args.config)
    base_catalog = basic_motion.load_catalog(args.materials, args.actuators, args.batteries, **description.catalog_selection())
    tuning_overlay = build_tuning_overlay(description)
    material_overlay = build_material_overlay(base_catalog)
    ik_overlay = build_ik_overlay()
    viewer = ViewerState(
        waist_deg=args.waist,
        waist_pitch_deg=args.waist_pitch,
        waist_babble=True,
        joint_babble=not args.no_babble,
        dof_solo=args.dof_solo,
        dof_index=args.dof_index % len(DOF_KEYS),
        babble_scale=args.babble_scale,
        motion_paused=args.paused,
        show_ik=not args.no_ik_overlay,
        ik_auto_reach=not args.no_ik_reach,
        ik_target_radius_min_m=args.ik_target_radius_min_m,
        ik_target_radius_max_m=args.ik_target_radius_max_m,
        ik_target_period_s=args.ik_target_period_s,
        ik_arbitration_period_s=args.ik_arbitration_period_s,
    )
    initialize_joint_commands(viewer, description, args.waist, args.waist_pitch)
    selected_model = args.model
    urdf_states = {key: create_urdf_viewer(key, args) for key in urdf.MODEL_PATHS}
    chihuahua_camera = viewer.camera
    if selected_model != "chihuahua":
        viewer.camera = urdf_states[selected_model].camera
    rng = np.random.default_rng(args.ik_seed)
    dragging = False
    last_mouse = (0, 0)
    running = True
    frame = 0
    screenshot_path = args.screenshot

    while running:
        dt = clock.tick(args.fps) / 1000.0
        if not viewer.motion_paused:
            viewer.sim_time += dt
        layout_tuning_overlay(tuning_overlay, screen.get_size())
        layout_material_overlay(
            material_overlay,
            screen.get_size(),
            tuning_overlay.panel_rect if viewer.show_tuning else None,
        )
        occupied = []
        if viewer.show_tuning:
            occupied.append(tuning_overlay.panel_rect)
        if viewer.show_materials:
            occupied.append(material_overlay.panel_rect)
        layout_ik_overlay(ik_overlay, screen.get_size(), occupied)

        for event in pygame.event.get():
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                selected_model = {pygame.K_1: "chihuahua", pygame.K_2: "go2", pygame.K_3: "aibo", pygame.K_4: "pupper"}[event.key]
                viewer.camera = chihuahua_camera if selected_model == "chihuahua" else urdf_states[selected_model].camera
                dragging = False
                tuning_overlay.active_index = None
                material_overlay.active_index = None
                ik_overlay.active_key = None
                for state in urdf_states.values():
                    state.material_overlay.active_index = None
                    state.command_overlay.active_key = None
                pygame.display.set_caption(f"Mass/linkage viewer | {selected_model}")
                continue
            external = urdf_states.get(selected_model)
            if external is not None and handle_material_overlay_event(event, viewer, external.material_overlay):
                continue
            if external is not None and handle_urdf_mouse(event, external, viewer):
                if event.type == pygame.MOUSEBUTTONUP:
                    dragging = False
                continue
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_p:
                    screenshot_path = args.out_dir / f"pygame_mass_viewer_{selected_model}.png"
                else:
                    running = handle_urdf_key(event, viewer, external) if external is not None else handle_key(event, viewer, description)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if external is None and handle_material_overlay_event(event, viewer, material_overlay):
                    continue
                if external is None and handle_tuning_overlay_event(event, viewer, tuning_overlay, description, args.config):
                    continue
                if external is None and handle_ik_overlay_event(event, viewer, ik_overlay, description):
                    continue
                if event.button == 1:
                    dragging = True
                    last_mouse = event.pos
                elif event.button == 4:
                    viewer.camera.distance = max(0.15, viewer.camera.distance * 0.92)
                elif event.button == 5:
                    viewer.camera.distance = min(10.00, viewer.camera.distance * 1.08)
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                if external is None and handle_material_overlay_event(event, viewer, material_overlay):
                    continue
                if external is None and handle_tuning_overlay_event(event, viewer, tuning_overlay, description, args.config):
                    continue
                if external is None and handle_ik_overlay_event(event, viewer, ik_overlay, description):
                    continue
                dragging = False
            elif event.type == pygame.MOUSEMOTION and dragging:
                if external is None and handle_material_overlay_event(event, viewer, material_overlay):
                    continue
                if external is None and handle_tuning_overlay_event(event, viewer, tuning_overlay, description, args.config):
                    continue
                if external is None and handle_ik_overlay_event(event, viewer, ik_overlay, description):
                    continue
                dx = event.pos[0] - last_mouse[0]
                dy = event.pos[1] - last_mouse[1]
                viewer.camera.yaw = wrap_angle(viewer.camera.yaw - dx * 0.008)
                viewer.camera.pitch = wrap_angle(viewer.camera.pitch - dy * 0.006)
                last_mouse = event.pos
            elif event.type == pygame.MOUSEMOTION and external is None:
                handle_material_overlay_event(event, viewer, material_overlay)
                handle_tuning_overlay_event(event, viewer, tuning_overlay, description, args.config)
                handle_ik_overlay_event(event, viewer, ik_overlay, description)

        external = urdf_states.get(selected_model)
        if external is not None:
            update_urdf_motion(external, dt, viewer.motion_paused)
            update_urdf_reach(external, viewer, rng, dt)
            draw_urdf_viewer(screen, font, small_font, viewer, external, selected_model)
        else:
            update_autoplay(viewer, description)
            set_joint_command_deg(viewer, description, "waist_yaw", joint_command_deg(viewer, description, "waist_yaw"))
            set_joint_command_deg(viewer, description, "waist_pitch", joint_command_deg(viewer, description, "waist_pitch"))

            screen.fill((12, 15, 19))
            live_catalog = live_catalog_with_material_overlay(base_catalog, material_overlay)
            telemetry = make_basic_motion_telemetry(description, viewer, live_catalog)
            if update_ik_reach_target(viewer, description, telemetry, rng, dt):
                telemetry = make_basic_motion_telemetry(description, viewer, live_catalog)
            commands, metrics = make_scene_commands(viewer, telemetry, screen.get_size())
            add_basic_motion_markers(commands, viewer, telemetry, screen.get_size())
            add_ik_target_markers(commands, viewer, telemetry, screen.get_size())
            render_commands(screen, commands)
            draw_text_panel(screen, font, small_font, viewer, metrics, telemetry, clock.get_fps())
            draw_tuning_overlay(screen, font, small_font, viewer, tuning_overlay, description)
            draw_material_overlay(screen, font, small_font, viewer, material_overlay, telemetry)
            draw_ik_overlay(screen, font, small_font, viewer, ik_overlay, description, telemetry)
        pygame.display.flip()

        if screenshot_path is not None:
            save_screenshot(screen, screenshot_path)
            screenshot_path = None

        frame += 1
        if args.headless and frame >= args.frames:
            running = False

    pygame.quit()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("chihuahua", "go2", "aibo", "pupper"), default="chihuahua")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1440)
    parser.add_argument("--waist", type=float, default=24.0)
    parser.add_argument("--waist-pitch", type=float, default=0.0)
    parser.add_argument("--paused", action="store_true", help="start with motion frozen")
    parser.add_argument("--no-babble", action="store_true", help="disable automatic joint motion")
    parser.add_argument("--dof-solo", action="store_true", help="animate one DOF of the selected model at a time")
    parser.add_argument("--dof-index", type=int, default=0, help="zero-based DOF index for --dof-solo")
    parser.add_argument("--babble-scale", type=float, default=1.0, help="scale for Chihuahua oscillation / URDF rotation speed")
    parser.add_argument("--no-ik-overlay", action="store_true", help="hide IK control joint command bars")
    parser.add_argument("--no-ik-reach", action="store_true", help="disable random head-claw target reach")
    parser.add_argument("--ik-target-radius-min-m", type=float, default=0.18)
    parser.add_argument("--ik-target-radius-max-m", type=float, default=0.34)
    parser.add_argument("--ik-target-period-s", type=float, default=1.4)
    parser.add_argument("--ik-arbitration-period-s", type=float, default=0.30)
    parser.add_argument("--ik-seed", type=int, default=7, help="random seed for IK control head-claw reach targets")
    parser.add_argument("--fps", type=int, default=30, help="viewer frame-rate cap")
    parser.add_argument("--headless", action="store_true", help="run with SDL dummy video driver")
    parser.add_argument("--frames", type=int, default=3, help="frames to render in headless mode")
    parser.add_argument("--screenshot", type=Path, default=None, help="save one screenshot and keep running unless headless")
    parser.add_argument("--out-dir", type=Path, default=Path("endpoint_outputs"))
    parser.add_argument("--config", type=Path, default=DEFAULT_DESCRIPTION_PATH, help="dog description YAML")
    parser.add_argument("--materials", type=Path, default=basic_motion.DEFAULT_MATERIALS_PATH, help="material catalog YAML")
    parser.add_argument("--actuators", type=Path, default=basic_motion.DEFAULT_ACTUATORS_PATH, help="actuator catalog YAML")
    parser.add_argument("--batteries", type=Path, default=basic_motion.DEFAULT_BATTERIES_PATH, help="battery/electronics catalog YAML")
    return parser.parse_args()


def main() -> None:
    run_viewer(parse_args())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
