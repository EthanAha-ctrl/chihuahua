#!/usr/bin/env python3
"""Select the FEM snapshots of a simulated motion and write them for the structural analysis.

A snapshot is the complete state of one instant: where every rod-graph node is, how it
accelerates, the ground forces, and the joint torques. Per episode two instants are kept:

1. the one where the joint-side actuation torque (`qfrc_actuator` on the driven hinge joints)
   has its largest magnitude; when several instants tie, as they do while actuators sit on
   their torque limit, the one with the largest sum of magnitudes over all driven joints;
2. the one where the resultant force on one contact surface is largest.

When both fall on the same instant only one snapshot is written. The selection reads MuJoCo
output only. Every quantity of a snapshot comes from one forward evaluation of that instant's
state and controls, so positions, accelerations and forces belong together.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.components.z_common.dog_description import DEFAULT_DESCRIPTION_PATH, load_dog_description
from src.components.z_common.endpoint_geometry import LEG_ORDER
from src.components.z_common import rod_graph as rods
from src.components.b_mujoco_sim import mujoco_contact as mujoco_model
from src.components.b_mujoco_sim import view_mujoco

SCHEMA = "chihuahua-fem-snapshot/1"
DEFAULT_OUT_DIR = Path("artifacts/mujoco/fem_snapshots")
JUMP_CROUCH_DROP_M = view_mujoco.JUMP_CROUCH_DROP_M
CRITERION_TORQUE = "peak_actuator_torque"
CRITERION_CONTACT = "peak_contact_force"
# Torque peaks closer than this (relative) count as tied; saturated actuators repeat the same value.
TORQUE_TIE_RELATIVE = 1.0e-9
# A rod node declared to sit on a body origin or on a foot contact centre must do so in the model.
NODE_PLACEMENT_TOLERANCE_M = 1.0e-6


def rod_node_bodies() -> dict[str, str]:
    """The MuJoCo body each rod-graph node is rigidly attached to."""
    bodies = {
        "waist_yaw": "waist_yaw_body",
        "waist_pitch": "waist_pitch_body",
        "front_mid": "waist_pitch_body",
        "rear_mid": "robot_free_root",
        "head_hinge": "head_hinge_body",
        "head_upper_hinge": "head_upper_jaw_body",
        "head_lower_hinge": "head_lower_jaw_body",
        "head_upper_tip": "head_upper_jaw_body",
        "head_lower_tip": "head_lower_jaw_body",
    }
    for leg in LEG_ORDER:
        bodies[f"{leg}_hip"] = f"{leg}_hip_ab_body"
        bodies[f"{leg}_knee"] = f"{leg}_knee_body"
        bodies[f"{leg}_toe_joint"] = f"{leg}_toe_body"
        bodies[f"{leg}_toe_endpoint"] = f"{leg}_toe_body"
    return bodies


@dataclass(frozen=True)
class StateCopy:
    """What one instant needs to be evaluated again: state, controls and applied forces."""

    time_s: float
    qpos: np.ndarray
    qvel: np.ndarray
    act: np.ndarray
    ctrl: np.ndarray
    qfrc_applied: np.ndarray

    @classmethod
    def of(cls, data: Any) -> "StateCopy":
        return cls(float(data.time), data.qpos.copy(), data.qvel.copy(), data.act.copy(),
                   data.ctrl.copy(), data.qfrc_applied.copy())

    def load(self, model: Any, data: Any) -> None:
        import mujoco

        data.time = self.time_s
        data.qpos[:] = self.qpos
        data.qvel[:] = self.qvel
        data.act[:] = self.act
        data.ctrl[:] = self.ctrl
        data.qfrc_applied[:] = self.qfrc_applied
        mujoco.mj_forward(model, data)
        # Body accelerations (cacc) are only filled in by this pass.
        mujoco.mj_rnePostConstraint(model, data)


class SnapshotRecorder:
    """Simulation `on_step` callback that keeps the two snapshot instants of an episode."""

    def __init__(self, rod_model: rods.RodModel, motion: str) -> None:
        self.rod_model = rod_model
        self.motion = motion
        self.steps = 0
        self.torque_state: StateCopy | None = None
        self.torque_peak_nm = 0.0
        self.torque_sum_nm = 0.0
        self.torque_joint = ""
        self.contact_state: StateCopy | None = None
        self.contact_peak_n = 0.0
        self.contact_surface = ""
        self._ready = False

    # -- model bookkeeping -------------------------------------------------------------------

    def _prepare(self, model: Any) -> None:
        import mujoco

        self._scratch = mujoco.MjData(model)
        mujoco.mj_forward(model, self._scratch)
        joint_ids, _torque_per_ctrl = mujoco_model.actuator_transmissions(model)
        for joint_id in joint_ids:
            if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError("every actuator is expected to drive a hinge joint")
        self._joint_ids = np.array(joint_ids, dtype=int)
        self._joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(j)) for j in joint_ids]
        self._joint_dofs = model.jnt_dofadr[self._joint_ids]
        self._world_geoms = {g for g in range(model.ngeom) if model.geom_bodyid[g] == 0}

        # Rod node -> (body, position in the body frame), read off the model's reference pose.
        node_bodies = rod_node_bodies()
        self._nodes: list[tuple[str, int, np.ndarray]] = []
        for node in self.rod_model.nodes:
            if node.name not in node_bodies:
                raise ValueError(f"rod node {node.name} has no MuJoCo body assigned")
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, node_bodies[node.name])
            if body < 0:
                raise ValueError(f"model has no body {node_bodies[node.name]} for rod node {node.name}")
            rotation = self._scratch.xmat[body].reshape(3, 3)
            self._nodes.append((node.name, body, rotation.T @ (node.xyz_m - self._scratch.xpos[body])))
        self._check_node_placement(model)
        # Lumped masses of the rod graph ride on the body that carries their mass element.
        elements = {element.name: element for element in self.rod_model.source_model.elements}
        self._lumped: list[tuple[str, float, int, np.ndarray]] = []
        for mass in self.rod_model.lumped_masses:
            body_name = mujoco_model.mass_element_body_name(elements[mass.name])
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if body < 0:
                raise ValueError(f"model has no body {body_name} for lumped mass {mass.name}")
            rotation = self._scratch.xmat[body].reshape(3, 3)
            self._lumped.append((mass.name, mass.mass_kg, body, rotation.T @ (mass.xyz_m - self._scratch.xpos[body])))
        self._foot_nodes = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_foot_contact"): f"{leg}_toe_endpoint"
            for leg in LEG_ORDER
        }
        self._ready = True

    def _check_node_placement(self, model: Any) -> None:
        """Joint nodes must lie on their joint anchors and toe endpoints on the foot contacts."""
        import mujoco

        world = {name: self._scratch.xpos[body] + self._scratch.xmat[body].reshape(3, 3) @ local
                 for name, body, local in self._nodes}
        anchors = {"waist_yaw": "waist_yaw", "waist_pitch": "waist_pitch"}
        for leg in LEG_ORDER:
            anchors[f"{leg}_hip"] = f"{leg}_hip_ab"
            anchors[f"{leg}_knee"] = f"{leg}_knee_bend"
            anchors[f"{leg}_toe_joint"] = f"{leg}_toe_bend"
        for node, joint in anchors.items():
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
            if joint_id < 0:
                raise ValueError(f"model has no joint {joint}")
            offset = float(np.linalg.norm(world[node] - self._scratch.xanchor[joint_id]))
            if offset > NODE_PLACEMENT_TOLERANCE_M:
                raise ValueError(f"rod node {node} is {offset * 1000:.4f} mm away from the anchor of joint {joint}")
        for leg in LEG_ORDER:
            geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_foot_contact")
            offset = float(np.linalg.norm(world[f"{leg}_toe_endpoint"] - self._scratch.geom_xpos[geom]))
            if offset > NODE_PLACEMENT_TOLERANCE_M:
                raise ValueError(f"rod node {leg}_toe_endpoint is {offset * 1000:.4f} mm away from its foot contact")

    # -- per-step selection ------------------------------------------------------------------

    def _surface_forces(self, model: Any, data: Any) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], list[dict]]:
        """Per robot geom touching the world: resultant force on the robot and its moment about the
        world origin (both in world axes). Contacts between two robot geoms are listed separately."""
        import mujoco

        forces: dict[int, np.ndarray] = {}
        moments: dict[int, np.ndarray] = {}
        internal: list[dict] = []
        wrench = np.zeros(6)
        for index in range(data.ncon):
            contact = data.contact[index]
            mujoco.mj_contactForce(model, data, index, wrench)
            # The contact frame's rows are its axes; this is the force on the second geom.
            on_second = contact.frame.reshape(3, 3).T @ wrench[:3]
            first_is_world = int(contact.geom1) in self._world_geoms
            second_is_world = int(contact.geom2) in self._world_geoms
            if first_is_world == second_is_world:
                if not first_is_world and float(np.linalg.norm(on_second)) > 0.0:
                    internal.append({
                        "geom_a": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)),
                        "geom_b": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)),
                        "force_n": float(np.linalg.norm(on_second)),
                    })
                continue
            geom = int(contact.geom2 if first_is_world else contact.geom1)
            force = on_second if first_is_world else -on_second
            forces[geom] = forces.get(geom, np.zeros(3)) + force
            moments[geom] = moments.get(geom, np.zeros(3)) + np.cross(contact.pos, force)
        return forces, moments, internal

    def __call__(self, model: Any, data: Any) -> None:
        import mujoco

        if not self._ready:
            self._prepare(model)
        state = StateCopy.of(data)
        state.load(model, self._scratch)
        self.steps += 1

        torques = np.abs(self._scratch.qfrc_actuator[self._joint_dofs])
        peak, total = float(torques.max()), float(torques.sum())
        tolerance = TORQUE_TIE_RELATIVE * max(self.torque_peak_nm, 1.0e-12)
        if self.torque_state is None or peak > self.torque_peak_nm + tolerance or (
                abs(peak - self.torque_peak_nm) <= tolerance and total > self.torque_sum_nm):
            self.torque_state, self.torque_peak_nm, self.torque_sum_nm = state, peak, total
            self.torque_joint = self._joint_names[int(torques.argmax())]

        forces, _moments, _internal = self._surface_forces(model, self._scratch)
        for geom, force in forces.items():
            magnitude = float(np.linalg.norm(force))
            if self.contact_state is None or magnitude > self.contact_peak_n:
                self.contact_state, self.contact_peak_n = state, magnitude
                self.contact_surface = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or f"geom_{geom}"

    # -- snapshot extraction -----------------------------------------------------------------

    def _point_kinematics(self, model: Any, data: Any, body: int, local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World position and proper acceleration (acceleration minus gravity) of a body-fixed point."""
        import mujoco

        offset = data.xmat[body].reshape(3, 3) @ local
        velocity = np.zeros(6)
        acceleration = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, body, velocity, 0)
        # mjOBJ_XBODY is the body frame (mjOBJ_BODY would be its inertial frame). Rows are [angular,
        # linear] of the body origin in world axes; MuJoCo's body accelerations
        # carry minus gravity, so a body at rest reads +g upward.
        mujoco.mj_objectAcceleration(model, data, mujoco.mjtObj.mjOBJ_XBODY, body, acceleration, 0)
        omega, alpha = velocity[:3], acceleration[:3]
        proper = acceleration[3:] + np.cross(alpha, offset) + np.cross(omega, np.cross(omega, offset))
        return data.xpos[body] + offset, proper

    def _snapshot(self, model: Any, state: StateCopy, criteria: list[dict]) -> dict:
        import mujoco

        data = self._scratch
        state.load(model, data)
        gravity = np.array(model.opt.gravity, dtype=float)

        nodes = {}
        node_body = {}
        for name, body, local in self._nodes:
            position, proper = self._point_kinematics(model, data, body, local)
            nodes[name] = {"xyz_m": position.tolist(), "proper_acceleration_m_s2": proper.tolist()}
            node_body[name] = body
        lumped_masses = []
        for name, mass_kg, body, local in self._lumped:
            position, proper = self._point_kinematics(model, data, body, local)
            lumped_masses.append({"name": name, "mass_kg": mass_kg, "xyz_m": position.tolist(),
                                  "proper_acceleration_m_s2": proper.tolist()})

        forces, moments, internal = self._surface_forces(model, data)
        contacts = []
        external_generalized = np.zeros(model.nv)
        jacobian = np.zeros((3, model.nv))
        for geom, force in forces.items():
            geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or f"geom_{geom}"
            body = int(model.geom_bodyid[geom])
            if geom in self._foot_nodes:
                node = self._foot_nodes[geom]
            else:
                on_body = [name for name, node_body_id in node_body.items() if node_body_id == body]
                if not on_body:
                    raise ValueError(f"contact on {geom_name}: its body carries no rod node to take the load")
                node = min(on_body, key=lambda name: float(np.linalg.norm(
                    np.array(nodes[name]["xyz_m"]) - data.geom_xpos[geom])))
            node_xyz = np.array(nodes[node]["xyz_m"])
            contacts.append({
                "surface": geom_name,
                "node": node,
                "force_n": force.tolist(),
                # Moment of the surface's contact forces about the node that takes them.
                "moment_about_node_nm": (moments[geom] - np.cross(node_xyz, force)).tolist(),
            })
        # Generalized force of the ground contacts, for the joint-torque check below.
        wrench = np.zeros(6)
        for index in range(data.ncon):
            contact = data.contact[index]
            first_is_world = int(contact.geom1) in self._world_geoms
            if first_is_world == (int(contact.geom2) in self._world_geoms):
                continue
            mujoco.mj_contactForce(model, data, index, wrench)
            on_second = contact.frame.reshape(3, 3).T @ wrench[:3]
            geom = int(contact.geom2 if first_is_world else contact.geom1)
            mujoco.mj_jac(model, data, jacobian, None, contact.pos, int(model.geom_bodyid[geom]))
            external_generalized += jacobian.T @ (on_second if first_is_world else -on_second)

        # What the joint transmits about its axis onto its child side: the child side's inertia
        # plus bias minus the ground contacts. Actuator, spring, damping, limits and couplings
        # are all inside it. The joint armature is the actuator rotor's own inertia; the torque
        # that accelerates it never reaches the structure, so it is taken out.
        inertia = np.zeros(model.nv)
        mujoco.mj_mulM(model, data, inertia, data.qacc)
        transmitted = inertia - model.dof_armature * data.qacc + data.qfrc_bias - external_generalized
        joints = {}
        for joint_id, name, dof in zip(self._joint_ids, self._joint_names, self._joint_dofs):
            child = int(model.jnt_bodyid[joint_id])
            subtree = {body for body in range(model.nbody) if self._in_subtree(model, body, child)}
            anchor = data.xanchor[joint_id]
            distal = [node for node, body in node_body.items()
                      if body in subtree and float(np.linalg.norm(np.array(nodes[node]["xyz_m"]) - anchor))
                      > NODE_PLACEMENT_TOLERANCE_M]
            joints[name] = {
                "anchor_xyz_m": anchor.tolist(),
                "axis": data.xaxis[joint_id].tolist(),
                "actuator_torque_nm": float(data.qfrc_actuator[dof]),
                "transmitted_torque_nm": float(transmitted[dof]),
                "distal_nodes": distal,
                "distal_lumped_masses": [lumped_name for lumped_name, _mass, body, _local in self._lumped
                                         if body in subtree],
            }

        total_mass = float(model.body_mass.sum())
        root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_free_root")
        contact_sum = sum((np.array(item["force_n"]) for item in contacts), np.zeros(3))
        # Newton for the whole robot: total mass times proper acceleration of the centre of mass.
        momentum_rate = sum(
            (model.body_mass[body] * self._point_kinematics(model, data, body, model.body_ipos[body])[1]
             for body in range(1, model.nbody)), np.zeros(3))
        return {
            "schema": SCHEMA,
            "motion": self.motion,
            "time_s": state.time_s,
            "criteria": criteria,
            "gravity_m_s2": gravity.tolist(),
            "total_mass_kg": total_mass,
            "com_xyz_m": data.subtree_com[root].tolist(),
            "nodes": nodes,
            "lumped_masses": lumped_masses,
            "contacts": contacts,
            "internal_contacts": internal,
            "joints": joints,
            "balance": {
                "contact_force_sum_n": contact_sum.tolist(),
                "mass_times_proper_acceleration_n": momentum_rate.tolist(),
                "residual_n": float(np.linalg.norm(contact_sum - momentum_rate)),
            },
        }

    @staticmethod
    def _in_subtree(model: Any, body: int, root: int) -> bool:
        while body != 0:
            if body == root:
                return True
            body = int(model.body_parentid[body])
        return False

    def snapshots(self, model: Any) -> list[dict]:
        """The episode's snapshots: one per criterion, merged when both chose the same instant."""
        if self.torque_state is None:
            raise ValueError("no simulation step was recorded")
        if self.contact_state is None:
            raise ValueError("the episode has no contact with the world; no contact-force snapshot exists")
        torque = {"criterion": CRITERION_TORQUE, "value": self.torque_peak_nm, "unit": "N·m",
                  "where": self.torque_joint, "sum_over_driven_joints_nm": self.torque_sum_nm}
        contact = {"criterion": CRITERION_CONTACT, "value": self.contact_peak_n, "unit": "N",
                   "where": self.contact_surface}
        if self.torque_state.time_s == self.contact_state.time_s:
            return [self._snapshot(model, self.torque_state, [torque, contact])]
        return [self._snapshot(model, self.torque_state, [torque]),
                self._snapshot(model, self.contact_state, [contact])]


def snapshot_file_name(snapshot: Mapping[str, Any]) -> str:
    criteria = "_and_".join(item["criterion"] for item in snapshot["criteria"])
    return f"{snapshot['motion']}_{criteria}.json"


def write_snapshots(snapshots: list[dict], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.json"):
        stale.unlink()
    paths = []
    for snapshot in snapshots:
        path = out_dir / snapshot_file_name(snapshot)
        path.write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
        paths.append(path)
    return paths


def export_jump_snapshots(out_dir: Path = DEFAULT_OUT_DIR, crouch_drop_m: float = JUMP_CROUCH_DROP_M) -> list[Path]:
    """Simulate the standing jump and write its FEM snapshots."""
    import mujoco


    case = view_mujoco.build_default_case()
    description = load_dog_description(DEFAULT_DESCRIPTION_PATH)
    recorder = SnapshotRecorder(case.rod_model, "jump")
    mujoco_model.simulate_jump(case.mjcf_path, description, crouch_drop_m, on_step=recorder)
    model = mujoco.MjModel.from_xml_path(str(case.mjcf_path))
    return write_snapshots(recorder.snapshots(model), out_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--crouch-mm", type=float, default=JUMP_CROUCH_DROP_M * 1000,
                        help="How far the body crouches before the push.")
    args = parser.parse_args(argv)
    for path in export_jump_snapshots(args.out_dir, args.crouch_mm / 1000.0):
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        for item in snapshot["criteria"]:
            print(f"{item['criterion']}: {item['value']:.4g} {item['unit']} at {item['where']}, "
                  f"t = {snapshot['time_s']:.3f} s")
        print(f"  ground forces: {len(snapshot['contacts'])} surfaces, "
              f"balance residual {snapshot['balance']['residual_n']:.3g} N")
        print(f"  wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
