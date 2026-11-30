import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.components.b_mujoco_sim import fem_snapshot

_SNAPSHOTS: dict[str, dict] | None = None
_TMP: tempfile.TemporaryDirectory | None = None


def jump_snapshots() -> dict[str, dict]:
    """The jump's snapshots by criterion; the jump is simulated once for the whole module."""
    global _SNAPSHOTS, _TMP
    if _SNAPSHOTS is None:
        _TMP = tempfile.TemporaryDirectory()
        paths = fem_snapshot.export_jump_snapshots(Path(_TMP.name))
        _SNAPSHOTS = {}
        for path in paths:
            snapshot = json.loads(path.read_text(encoding="utf-8"))
            for item in snapshot["criteria"]:
                _SNAPSHOTS[item["criterion"]] = snapshot
    return _SNAPSHOTS


def tearDownModule() -> None:
    if _TMP is not None:
        _TMP.cleanup()


class JumpSnapshotTest(unittest.TestCase):
    def test_both_criteria_have_a_snapshot(self):
        snapshots = jump_snapshots()
        self.assertEqual(set(snapshots), {fem_snapshot.CRITERION_TORQUE, fem_snapshot.CRITERION_CONTACT})
        for snapshot in snapshots.values():
            self.assertEqual(snapshot["schema"], fem_snapshot.SCHEMA)
            self.assertEqual(snapshot["motion"], "jump")
            self.assertEqual(snapshot["internal_contacts"], [])

    def test_torque_peak_is_the_actuator_limit_and_ties_are_broken_by_the_sum(self):
        snapshot = jump_snapshots()[fem_snapshot.CRITERION_TORQUE]
        criterion = next(item for item in snapshot["criteria"] if item["criterion"] == fem_snapshot.CRITERION_TORQUE)
        torques = np.abs([joint["actuator_torque_nm"] for joint in snapshot["joints"].values()])
        self.assertAlmostEqual(float(torques.max()), criterion["value"], places=9)
        # Several actuators sit on the same torque limit at this instant, so the peak alone
        # cannot single it out; the recorded sum is the one of this instant.
        self.assertGreater(int((torques > criterion["value"] * (1.0 - 1.0e-9)).sum()), 1)
        self.assertAlmostEqual(float(torques.sum()), criterion["sum_over_driven_joints_nm"], places=9)

    def test_contact_peak_is_the_largest_surface_resultant_of_its_instant(self):
        snapshot = jump_snapshots()[fem_snapshot.CRITERION_CONTACT]
        criterion = next(item for item in snapshot["criteria"] if item["criterion"] == fem_snapshot.CRITERION_CONTACT)
        magnitudes = {item["surface"]: float(np.linalg.norm(item["force_n"])) for item in snapshot["contacts"]}
        self.assertAlmostEqual(max(magnitudes.values()), criterion["value"], places=9)
        self.assertAlmostEqual(magnitudes[criterion["where"]], criterion["value"], places=9)

    def test_ground_forces_equal_mass_times_proper_acceleration(self):
        # Newton for the whole robot: positions, accelerations and forces belong to one instant.
        for snapshot in jump_snapshots().values():
            self.assertLess(snapshot["balance"]["residual_n"], 1.0e-6)

    def test_every_rod_node_and_lumped_mass_is_exported(self):
        from src.components.b_mujoco_sim import view_mujoco

        rod_model = view_mujoco.build_default_case().rod_model
        for snapshot in jump_snapshots().values():
            self.assertEqual(set(snapshot["nodes"]), {node.name for node in rod_model.nodes})
            self.assertEqual({item["name"] for item in snapshot["lumped_masses"]},
                             {mass.name for mass in rod_model.lumped_masses})
            lumped = sum(item["mass_kg"] for item in snapshot["lumped_masses"])
            members = sum(member.mass_kg for member in rod_model.members)
            self.assertAlmostEqual(lumped + members, snapshot["total_mass_kg"], places=9)

    def test_rigid_links_keep_their_length(self):
        from src.components.b_mujoco_sim import view_mujoco

        rod_model = view_mujoco.build_default_case().rod_model
        reference = {node.name: node.xyz_m for node in rod_model.nodes}
        for snapshot in jump_snapshots().values():
            for member in rod_model.members:
                before = np.linalg.norm(reference[member.node_b] - reference[member.node_a])
                after = np.linalg.norm(np.array(snapshot["nodes"][member.node_b]["xyz_m"])
                                       - np.array(snapshot["nodes"][member.node_a]["xyz_m"]))
                self.assertAlmostEqual(float(after), float(before), places=8, msg=member.name)

    def test_feet_take_the_ground_forces_at_their_toe_endpoints(self):
        for snapshot in jump_snapshots().values():
            for item in snapshot["contacts"]:
                leg = item["surface"].removesuffix("_foot_contact")
                self.assertEqual(item["node"], f"{leg}_toe_endpoint")
                self.assertGreater(item["force_n"][2], 0.0)


if __name__ == "__main__":
    unittest.main()
