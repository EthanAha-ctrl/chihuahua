"""Whole-body rod graph derived from the mass model.

The body, waist, hips, legs, neck and head claw as one connected graph of nodes and
straight members, with the non-structural masses lumped onto nodes. The MuJoCo export
uses it for geometry and payload sites; the FEM component builds its deck from it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.components.z_common.endpoint_geometry import LEG_ORDER
from src.components.z_common import mass_model as basic_motion


@dataclass(frozen=True)
class RodNode:
    name: str
    xyz_m: np.ndarray
    role: str
    contact_candidate: bool = False


@dataclass(frozen=True)
class RodMember:
    name: str
    node_a: str
    node_b: str
    group: str
    source: str
    mass_kg: float = 0.0
    nominal_radius_m: float = 0.006


@dataclass(frozen=True)
class LumpedMass:
    name: str
    kind: str
    mass_kg: float
    xyz_m: np.ndarray
    attached_node: str
    source: str


@dataclass(frozen=True)
class RodModel:
    case_name: str
    source_model: basic_motion.MassModel
    nodes: list[RodNode]
    members: list[RodMember]
    lumped_masses: list[LumpedMass]
    skipped_zero_length_members: list[str]

    @property
    def total_member_mass_kg(self) -> float:
        return sum(member.mass_kg for member in self.members)

    @property
    def total_lumped_mass_kg(self) -> float:
        return sum(mass.mass_kg for mass in self.lumped_masses)

    @property
    def total_mass_kg(self) -> float:
        return self.total_member_mass_kg + self.total_lumped_mass_kg

    @property
    def com_m(self) -> np.ndarray:
        total = self.total_mass_kg
        if total <= 0.0:
            return np.zeros(3)
        by_name = {node.name: node.xyz_m for node in self.nodes}
        weighted = np.zeros(3)
        for member in self.members:
            midpoint = 0.5 * (by_name[member.node_a] + by_name[member.node_b])
            weighted += member.mass_kg * midpoint
        for mass in self.lumped_masses:
            weighted += mass.mass_kg * mass.xyz_m
        return weighted / total


def structural_source_to_member_name(element_name: str) -> str | None:
    structural_links = {
        "front_body_shell": "front_body_spine",
        "rear_body_shell": "rear_body_spine",
        "waist_link_shell": "waist_yaw_pitch",
        "neck_link": "head_neck",
        "upper_claw_jaw": "head_upper_jaw",
        "lower_claw_jaw": "head_lower_jaw",
    }
    if element_name in structural_links:
        return structural_links[element_name]
    for leg_name in LEG_ORDER:
        prefix = f"{leg_name}_"
        if element_name == f"{prefix}upper_link":
            return f"{leg_name}_upper"
        if element_name == f"{prefix}lower_link":
            return f"{leg_name}_lower"
        if element_name == f"{prefix}toe_link":
            return f"{leg_name}_toe"
    return None


def build_whole_body_rod_model(model: basic_motion.MassModel) -> RodModel:
    nodes: dict[str, RodNode] = {}
    members: dict[str, RodMember] = {}
    skipped: list[str] = []

    def add_node(name: str, xyz_m: np.ndarray, role: str, contact_candidate: bool = False) -> str:
        nodes[name] = RodNode(
            name=name,
            xyz_m=np.array(xyz_m, dtype=float),
            role=role,
            contact_candidate=contact_candidate,
        )
        return name

    def add_member(
        name: str,
        node_a: str,
        node_b: str,
        group: str,
        source: str,
        nominal_radius_m: float = 0.006,
    ) -> None:
        length = float(np.linalg.norm(nodes[node_b].xyz_m - nodes[node_a].xyz_m))
        if length < 1e-9:
            skipped.append(name)
            return
        members[name] = RodMember(
            name=name,
            node_a=node_a,
            node_b=node_b,
            group=group,
            source=source,
            nominal_radius_m=nominal_radius_m,
        )

    pose = model.pose
    add_node("waist_yaw", pose.yaw_joint, "waist_joint")
    add_node("waist_pitch", pose.pitch_joint, "waist_joint")
    add_node("front_mid", pose.front_mid, "body_centerline")
    add_node("rear_mid", pose.rear_mid, "body_centerline")

    for leg_name in LEG_ORDER:
        chain = model.legs[leg_name]
        add_node(f"{leg_name}_hip", chain.hip, "hip")
        add_node(f"{leg_name}_knee", chain.knee, "knee")
        add_node(f"{leg_name}_toe_joint", chain.toe_joint, "toe_joint")
        add_node(f"{leg_name}_toe_endpoint", chain.toe_endpoint, "toe_endpoint", contact_candidate=True)

    head = model.head
    add_node("head_hinge", head.hinge, "head")
    add_node("head_upper_hinge", head.upper_hinge, "head")
    add_node("head_lower_hinge", head.lower_hinge, "head")
    add_node("head_upper_tip", head.upper_tip, "head")
    add_node("head_lower_tip", head.lower_tip, "head")

    add_member("waist_yaw_pitch", "waist_yaw", "waist_pitch", "waist", "viewer yaw->pitch", 0.010)
    add_member("front_body_spine", "waist_pitch", "front_mid", "body", "viewer pitch->front_mid", 0.012)
    add_member("rear_body_spine", "waist_yaw", "rear_mid", "body", "viewer yaw->rear_mid", 0.012)

    for leg_name in ("front_left", "front_right"):
        add_member(
            f"{leg_name}_hip_cross",
            "front_mid",
            f"{leg_name}_hip",
            "hip_cross",
            "viewer front hip cross-link split at body center",
            0.007,
        )
    for leg_name in ("rear_left", "rear_right"):
        add_member(
            f"{leg_name}_hip_cross",
            "rear_mid",
            f"{leg_name}_hip",
            "hip_cross",
            "viewer rear hip cross-link split at body center",
            0.007,
        )

    for leg_name in LEG_ORDER:
        add_member(f"{leg_name}_upper", f"{leg_name}_hip", f"{leg_name}_knee", "leg", "viewer hip->knee", 0.006)
        add_member(
            f"{leg_name}_lower",
            f"{leg_name}_knee",
            f"{leg_name}_toe_joint",
            "leg",
            "viewer knee->toe_joint",
            0.006,
        )
        add_member(
            f"{leg_name}_toe",
            f"{leg_name}_toe_joint",
            f"{leg_name}_toe_endpoint",
            "toe",
            "viewer toe_joint->toe_endpoint",
            0.0045,
        )

    add_member("head_neck", "front_mid", "head_hinge", "head", "viewer neck_origin->hinge", 0.0045)
    add_member("head_upper_hinge_mount", "head_hinge", "head_upper_hinge", "head", "solver hinge mount split", 0.003)
    add_member("head_lower_hinge_mount", "head_hinge", "head_lower_hinge", "head", "solver hinge mount split", 0.003)
    add_member("head_upper_jaw", "head_upper_hinge", "head_upper_tip", "head", "viewer upper jaw", 0.004)
    add_member("head_lower_jaw", "head_lower_hinge", "head_lower_tip", "head", "viewer lower jaw", 0.004)

    member_masses = {name: 0.0 for name in members}
    lumped_masses: list[LumpedMass] = []
    node_names = list(nodes)
    node_xyz = np.array([nodes[name].xyz_m for name in node_names])

    def nearest_node(point: np.ndarray) -> str:
        dists = np.linalg.norm(node_xyz - point, axis=1)
        return node_names[int(np.argmin(dists))]

    for element in model.elements:
        member_name = structural_source_to_member_name(element.name)
        if element.kind == "printed_structure" and member_name is not None and member_name in member_masses:
            member_masses[member_name] += element.mass_kg
            continue
        lumped_masses.append(
            LumpedMass(
                name=element.name,
                kind=element.kind,
                mass_kg=element.mass_kg,
                xyz_m=np.array(element.com_m, dtype=float),
                attached_node=nearest_node(element.com_m),
                source="basic_motion MassElement",
            )
        )

    members_with_mass = [
        RodMember(
            name=member.name,
            node_a=member.node_a,
            node_b=member.node_b,
            group=member.group,
            source=member.source,
            mass_kg=member_masses[member.name],
            nominal_radius_m=member.nominal_radius_m,
        )
        for member in members.values()
    ]

    return RodModel(
        case_name=model.case_name,
        source_model=model,
        nodes=list(nodes.values()),
        members=members_with_mass,
        lumped_masses=lumped_masses,
        skipped_zero_length_members=skipped,
    )
