#!/usr/bin/env python3
"""Load the dog/robot description Markdown tables used by the geometry tools."""

from __future__ import annotations

from collections.abc import Mapping
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.components.z_common.legacy_configuration import read_configuration, write_configuration


DEFAULT_DESCRIPTION_PATH = Path(__file__).resolve().parents[3] / "vendor/reference/urdf/chihuahua/lists.md"


@dataclass(frozen=True)
class JointRange:
    visual_tuning: bool
    bias_deg: float
    amp_deg: float
    min_deg: float
    max_deg: float


@dataclass
class GeometryDescription:
    body_length_total_m: float
    front_body_fraction: float
    waist_joint_spacing_m: float
    body_half_width_m: float
    hip_half_width_m: float
    foot_x_offset_m: float
    foot_lateral_outset_m: float
    min_reach_xy_m: float
    max_reach_xy_m: float
    min_foot_clearance_m: float
    front_body_rest_pitch_deg: float
    rear_body_rest_pitch_deg: float
    visual_tuning: dict[str, bool] = field(default_factory=dict)

    def robot_geometry_kwargs(self) -> dict[str, float]:
        body_length_without_waist = self.body_length_total_m - self.waist_joint_spacing_m
        front_body_length = body_length_without_waist * self.front_body_fraction
        rear_body_length = body_length_without_waist * (1.0 - self.front_body_fraction)
        return {
            "front_body_length": front_body_length,
            "rear_body_length": rear_body_length,
            "waist_joint_spacing": self.waist_joint_spacing_m,
            "body_half_width": self.body_half_width_m,
            "hip_half_width": self.hip_half_width_m,
            "foot_x_offset": self.foot_x_offset_m,
            "foot_lateral_outset": self.foot_lateral_outset_m,
            "min_reach_xy": self.min_reach_xy_m,
            "max_reach_xy": self.max_reach_xy_m,
            "min_foot_clearance": self.min_foot_clearance_m,
            "front_body_rise": front_body_length * math.tan(math.radians(self.front_body_rest_pitch_deg)),
            "rear_body_rise": rear_body_length * math.tan(math.radians(self.rear_body_rest_pitch_deg)),
        }


@dataclass
class LinkDescription:
    upper_m: float
    lower_m: float
    distal_endpoint_m: float
    visual_tuning: dict[str, bool] = field(default_factory=dict)


@dataclass
class HeadClawDescription:
    neck_length_m: float
    hinge_half_gap_m: float
    jaw_length_m: float
    neck_rest_pitch_deg: float
    visual_tuning: dict[str, bool] = field(default_factory=dict)


@dataclass
class ViewerDescription:
    body_z_m: float
    stance_toe_angle_deg: float
    links: LinkDescription
    head_claw: HeadClawDescription
    visual_tuning: dict[str, bool] = field(default_factory=dict)


# Where the actuators sit, as design parameters:
#   clearance_m       gap left between neighbouring actuators that are stacked or set side by side
#   knee_along_thigh  position of the knee actuator along the thigh (0 = hip, 1 = knee)
#   toe_along_shank   position of the toe actuator along the shank (0 = knee, 1 = toe joint)
ACTUATOR_MOUNT_FIELDS = ("clearance_m", "knee_along_thigh", "toe_along_shank")


@dataclass
class BuildDescription:
    """What this body is built from: selections into the vendor component lists."""

    structural_material: str
    elastomer_material: str
    # Directory of the STEP solids of the structural parts, one file per part. It is the only
    # source of the structure's geometry and mass properties.
    structure_geometry_dir: Path
    actuators: dict[str, str]
    # Battery slots: slot name -> {name, mount_frame, placement_m, feeds}.
    battery_mounts: Mapping[str, Mapping[str, Any]]
    electronics_mounts: Mapping[str, Mapping[str, Any]]
    knee_springs: Mapping[str, Mapping[str, Any]]
    actuator_mounts: Mapping[str, float]
    tendons: Mapping[str, Mapping[str, Any]]


@dataclass
class DogDescription:
    name: str
    geometry: GeometryDescription
    viewer: ViewerDescription
    joint_ranges: dict[str, JointRange]
    sources: Mapping[str, Any]
    build: BuildDescription

    def catalog_selection(self) -> dict[str, Any]:
        """Keyword arguments that select this body's parts in mass_model.load_catalog."""
        return {
            "structural_material": self.build.structural_material,
            "elastomer_material": self.build.elastomer_material,
            "actuator_assignments": dict(self.build.actuators),
            "battery_mounts": self.build.battery_mounts,
            "electronics_mounts": self.build.electronics_mounts,
            "knee_springs": self.build.knee_springs,
            "actuator_mounts": dict(self.build.actuator_mounts),
            "tendons": {joint: dict(item) for joint, item in self.build.tendons.items()},
        }


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def _required_mapping(parent: Mapping[str, Any], key: str, label: str) -> Mapping[str, Any]:
    if key not in parent:
        raise ValueError(f"{label}.{key} is required")
    return _mapping(parent[key], f"{label}.{key}")


def _required_float(parent: Mapping[str, Any], key: str, label: str) -> float:
    if key not in parent:
        raise ValueError(f"{label}.{key} is required")
    try:
        return float(parent[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}.{key} must be numeric") from exc


def _scalar_value_and_flag(parent: Mapping[str, Any], key: str, label: str) -> tuple[float, bool]:
    if key not in parent:
        raise ValueError(f"{label}.{key} is required")
    value = parent[key]
    if isinstance(value, Mapping):
        if "value" not in value:
            raise ValueError(f"{label}.{key}.value is required")
        return _required_float(value, "value", f"{label}.{key}"), _optional_bool(value, "visual_tuning", False)
    try:
        return float(value), False
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}.{key} must be numeric or a value mapping") from exc


def _optional_bool(parent: Mapping[str, Any], key: str, default: bool) -> bool:
    value = parent.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1", "on"}:
            return True
        if normalized in {"false", "no", "0", "off"}:
            return False
    raise ValueError(f"{key} must be boolean")


def _load_geometry(data: Mapping[str, Any]) -> GeometryDescription:
    geometry = _required_mapping(data, "geometry", "description")
    has_total_length = "body_length_total_m" in geometry
    has_front_fraction = "front_body_fraction" in geometry
    if has_total_length != has_front_fraction:
        raise ValueError("geometry.body_length_total_m and geometry.front_body_fraction must be provided together")
    if has_total_length:
        length_keys = ("body_length_total_m", "front_body_fraction")
    else:
        front_length, front_flag = _scalar_value_and_flag(geometry, "front_body_length_m", "geometry")
        rear_length, rear_flag = _scalar_value_and_flag(geometry, "rear_body_length_m", "geometry")
        total_length = front_length + rear_length
        front_fraction = 0.5 if abs(total_length) < 1e-12 else front_length / total_length
        length_values = {
            "body_length_total_m": total_length,
            "front_body_fraction": front_fraction,
        }
        length_flags = {
            "body_length_total_m": front_flag or rear_flag,
            "front_body_fraction": front_flag or rear_flag,
        }
        length_keys = ()

    keys = (
        "body_half_width_m",
        "hip_half_width_m",
        "foot_x_offset_m",
        "foot_lateral_outset_m",
        "min_reach_xy_m",
        "max_reach_xy_m",
        "min_foot_clearance_m",
        "front_body_rest_pitch_deg",
        "rear_body_rest_pitch_deg",
    )
    values: dict[str, float] = {}
    flags: dict[str, bool] = {}
    if length_keys:
        for key in length_keys:
            values[key], flags[key] = _scalar_value_and_flag(geometry, key, "geometry")
    else:
        values.update(length_values)
        flags.update(length_flags)

    for key in keys:
        values[key], flags[key] = _scalar_value_and_flag(geometry, key, "geometry")
    values["waist_joint_spacing_m"], flags["waist_joint_spacing_m"] = _scalar_value_and_flag(
        geometry, "waist_joint_spacing_m", "geometry"
    )

    if values["body_length_total_m"] <= 0.0:
        raise ValueError("geometry.body_length_total_m must be positive")
    if not 0.0 <= values["front_body_fraction"] <= 1.0:
        raise ValueError("geometry.front_body_fraction must be between 0 and 1")
    for key in ("front_body_rest_pitch_deg", "rear_body_rest_pitch_deg"):
        if not -60.0 <= values[key] <= 60.0:
            raise ValueError(f"geometry.{key} must be between -60 and 60")
    if values["waist_joint_spacing_m"] <= 0.0:
        raise ValueError("geometry.waist_joint_spacing_m must be positive")
    if values["waist_joint_spacing_m"] >= values["body_length_total_m"]:
        raise ValueError("geometry.waist_joint_spacing_m must be smaller than geometry.body_length_total_m")

    return GeometryDescription(
        body_length_total_m=values["body_length_total_m"],
        front_body_fraction=values["front_body_fraction"],
        waist_joint_spacing_m=values["waist_joint_spacing_m"],
        body_half_width_m=values["body_half_width_m"],
        hip_half_width_m=values["hip_half_width_m"],
        foot_x_offset_m=values["foot_x_offset_m"],
        foot_lateral_outset_m=values["foot_lateral_outset_m"],
        min_reach_xy_m=values["min_reach_xy_m"],
        max_reach_xy_m=values["max_reach_xy_m"],
        min_foot_clearance_m=values["min_foot_clearance_m"],
        front_body_rest_pitch_deg=values["front_body_rest_pitch_deg"],
        rear_body_rest_pitch_deg=values["rear_body_rest_pitch_deg"],
        visual_tuning=flags,
    )


def _load_viewer(data: Mapping[str, Any]) -> ViewerDescription:
    viewer = _required_mapping(data, "viewer", "description")
    links = _required_mapping(viewer, "links_m", "viewer")
    head_claw = _required_mapping(viewer, "head_claw", "viewer")
    body_z_m, body_z_flag = _scalar_value_and_flag(viewer, "body_z_m", "viewer")

    link_values: dict[str, float] = {}
    link_flags: dict[str, bool] = {}
    for field_key, attr_name in (
        ("upper", "upper_m"),
        ("lower", "lower_m"),
        ("distal_endpoint", "distal_endpoint_m"),
    ):
        link_values[attr_name], link_flags[attr_name] = _scalar_value_and_flag(links, field_key, "viewer.links_m")

    claw_keys = (
        "neck_length_m",
        "hinge_half_gap_m",
        "jaw_length_m",
        "neck_rest_pitch_deg",
    )
    claw_values: dict[str, float] = {}
    claw_flags: dict[str, bool] = {}
    for key in claw_keys:
        claw_values[key], claw_flags[key] = _scalar_value_and_flag(head_claw, key, "viewer.head_claw")

    stance_toe_angle_deg = _required_float(viewer, "stance_toe_angle_deg", "viewer")
    if not 0.0 <= stance_toe_angle_deg <= 90.0:
        raise ValueError("viewer.stance_toe_angle_deg must be between 0 and 90")
    return ViewerDescription(
        body_z_m=body_z_m,
        stance_toe_angle_deg=stance_toe_angle_deg,
        links=LinkDescription(
            upper_m=link_values["upper_m"],
            lower_m=link_values["lower_m"],
            distal_endpoint_m=link_values["distal_endpoint_m"],
            visual_tuning=link_flags,
        ),
        head_claw=HeadClawDescription(
            neck_length_m=claw_values["neck_length_m"],
            hinge_half_gap_m=claw_values["hinge_half_gap_m"],
            jaw_length_m=claw_values["jaw_length_m"],
            neck_rest_pitch_deg=claw_values["neck_rest_pitch_deg"],
            visual_tuning=claw_flags,
        ),
        visual_tuning={"body_z_m": body_z_flag},
    )


def _load_joint_ranges(data: Mapping[str, Any]) -> dict[str, JointRange]:
    ranges = _required_mapping(data, "joint_ranges_deg", "description")
    required = (
        "waist_yaw",
        "waist_pitch",
        "hip_ab",
        "hip_pitch",
        "knee_bend",
        "toe_bend",
        "neck_yaw",
        "neck_pitch",
        "head_claw",
    )
    loaded: dict[str, JointRange] = {}
    for name in required:
        item = _required_mapping(ranges, name, "joint_ranges_deg")
        min_deg = _required_float(item, "min_deg", f"joint_ranges_deg.{name}")
        max_deg = _required_float(item, "max_deg", f"joint_ranges_deg.{name}")
        if min_deg > max_deg:
            raise ValueError(f"joint_ranges_deg.{name}.min_deg must be <= max_deg")
        loaded[name] = JointRange(
            visual_tuning=_optional_bool(item, "visual_tuning", False),
            bias_deg=_required_float(item, "bias_deg", f"joint_ranges_deg.{name}"),
            amp_deg=_required_float(item, "amp_deg", f"joint_ranges_deg.{name}"),
            min_deg=min_deg,
            max_deg=max_deg,
        )
    return loaded


def _required_string(parent: Mapping[str, Any], key: str, label: str) -> str:
    value = parent.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}.{key} is required and must be a non-empty string")
    return value.strip()


def _load_build(data: Mapping[str, Any], base_dir: Path) -> BuildDescription:
    build = _required_mapping(data, "build", "description")
    actuators = _required_mapping(build, "actuators", "build")
    batteries = _required_mapping(build, "batteries", "build")
    electronics = _required_mapping(build, "electronics", "build")
    battery_mounts = {}
    for slot, item in batteries.items():
        label = f"build.batteries.{slot}"
        item = _mapping(item, label)
        battery_mounts[str(slot)] = {
            "name": _required_string(item, "name", label),
            "mount_frame": _required_string(item, "mount_frame", label),
            "placement_m": _required_mapping(item, "placement_m", label),
            "feeds": _required_string(item, "feeds", label),
        }
    if not battery_mounts:
        raise ValueError("build.batteries must define at least one battery slot")
    for name, item in electronics.items():
        _required_mapping(_mapping(item, f"build.electronics.{name}"), "placement_m", f"build.electronics.{name}")
    springs = _required_mapping(build, "knee_spring", "build")
    knee_springs = {side: _required_mapping(springs, side, "build.knee_spring") for side in ("front", "rear")}
    mounts = _required_mapping(build, "actuator_mounts", "build")
    tendons = _required_mapping(build, "tendons", "build")
    return BuildDescription(
        structural_material=_required_string(build, "structural_material", "build"),
        elastomer_material=_required_string(build, "elastomer_material", "build"),
        structure_geometry_dir=(base_dir / _required_string(build, "structure_geometry", "build")).resolve(),
        actuators={str(joint): _required_string(actuators, joint, "build.actuators") for joint in actuators},
        battery_mounts=battery_mounts,
        electronics_mounts={str(name): item for name, item in electronics.items()},
        knee_springs=knee_springs,
        actuator_mounts={name: _required_float(mounts, name, "build.actuator_mounts") for name in ACTUATOR_MOUNT_FIELDS},
        tendons={str(joint): _mapping(item, f"build.tendons.{joint}") for joint, item in tendons.items()},
    )


def load_dog_description(path: Path = DEFAULT_DESCRIPTION_PATH) -> DogDescription:
    path = Path(path)
    raw = read_configuration(path)

    data = _mapping(raw, "description")
    name = str(data.get("name", path.stem))
    sources = _mapping(data.get("sources", {}), "sources")
    return DogDescription(
        name=name,
        geometry=_load_geometry(data),
        viewer=_load_viewer(data),
        joint_ranges=_load_joint_ranges(data),
        sources=sources,
        build=_load_build(data, path.parent),
    )


def _tunable_scalar_record(value: float, visual_tuning: bool) -> dict[str, bool | float]:
    return {
        "visual_tuning": bool(visual_tuning),
        "value": float(value),
    }


def save_dog_description(path: Path, description: DogDescription) -> None:
    path = Path(path)
    raw = read_configuration(path)

    data = dict(_mapping(raw, "description"))

    geometry_keys = (
        "body_length_total_m",
        "front_body_fraction",
        "waist_joint_spacing_m",
        "body_half_width_m",
        "hip_half_width_m",
        "foot_x_offset_m",
        "foot_lateral_outset_m",
        "min_reach_xy_m",
        "max_reach_xy_m",
        "min_foot_clearance_m",
        "front_body_rest_pitch_deg",
        "rear_body_rest_pitch_deg",
    )
    geometry = dict(_required_mapping(data, "geometry", "description"))
    geometry.pop("front_body_length_m", None)
    geometry.pop("rear_body_length_m", None)
    for key in geometry_keys:
        geometry[key] = _tunable_scalar_record(
            getattr(description.geometry, key),
            description.geometry.visual_tuning.get(key, False),
        )
    data["geometry"] = geometry

    viewer = dict(_required_mapping(data, "viewer", "description"))
    viewer["body_z_m"] = _tunable_scalar_record(
        description.viewer.body_z_m,
        description.viewer.visual_tuning.get("body_z_m", False),
    )

    links = dict(_required_mapping(viewer, "links_m", "viewer"))
    for field_key, attr_name in (
        ("upper", "upper_m"),
        ("lower", "lower_m"),
        ("distal_endpoint", "distal_endpoint_m"),
    ):
        links[field_key] = _tunable_scalar_record(
            getattr(description.viewer.links, attr_name),
            description.viewer.links.visual_tuning.get(attr_name, False),
        )
    viewer["links_m"] = links

    head_claw = {}
    for key in (
        "neck_length_m",
        "hinge_half_gap_m",
        "jaw_length_m",
        "neck_rest_pitch_deg",
    ):
        head_claw[key] = _tunable_scalar_record(
            getattr(description.viewer.head_claw, key),
            description.viewer.head_claw.visual_tuning.get(key, False),
        )
    viewer["head_claw"] = head_claw
    data["viewer"] = viewer

    ranges = dict(_required_mapping(data, "joint_ranges_deg", "description"))
    for name, spec in description.joint_ranges.items():
        item = dict(_mapping(ranges.get(name, {}), f"joint_ranges_deg.{name}"))
        item["visual_tuning"] = bool(spec.visual_tuning)
        item["bias_deg"] = float(spec.bias_deg)
        item["amp_deg"] = float(spec.amp_deg)
        item["min_deg"] = float(spec.min_deg)
        item["max_deg"] = float(spec.max_deg)
        ranges[name] = item
    data["joint_ranges_deg"] = ranges

    write_configuration(path, data)
