import csv
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.components.z_common import mass_model
from src.components.a_basic_motion import ik_control as ik
REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_OUTPUTS = {
    "joint_commands.csv",
    "foot_targets.csv",
    "trajectory_frames.csv",
    "control_safety_summary.csv",
    "ik_ik_control_summary.yaml",
}


class IkIKControlTest(unittest.TestCase):
    def load_inputs(self):
        description = mass_model.load_dog_description(REPO_ROOT / "vendor/reference/urdf/chihuahua/lists.md")
        catalog = mass_model.load_catalog(
            REPO_ROOT / "vendor/components/material/lists.md",
            REPO_ROOT / "vendor/components/joint/lists.md",
            REPO_ROOT / "vendor/components/battery/lists.md",
            **description.catalog_selection(),
        )
        return description, catalog

    def test_cli_generates_required_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            result = subprocess.run(
                [
                    "uv",
                    "run",
                    "python",
                    "-m", "src.components.a_basic_motion.ik_control",
                    "--out-dir",
                    str(out_dir),
                    "--frame-count",
                    "2",
                ],
                cwd=REPO_ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            for filename in REQUIRED_OUTPUTS:
                self.assertTrue((out_dir / filename).is_file(), filename)

            with (out_dir / "trajectory_frames.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(row["safe_to_execute"] == "yes" for row in rows))

    def test_stand_ik_outputs_safe_joint_commands(self):
        description, catalog = self.load_inputs()
        case = ik.build_ik_case(
            description,
            catalog,
            out_dir=Path("/tmp/ik_test_unused"),
            primitive="stand",
            frame_count=1,
        )
        frame = case.frames[0]

        self.assertTrue(frame.safety.safe_to_execute, frame.safety.failure_reasons)
        self.assertLess(frame.safety.max_ik_residual_m, 1e-4)
        self.assertGreater(frame.safety.min_continuous_torque_margin, 1.0)
        self.assertGreaterEqual(frame.safety.support_polygon_margin_m, 0.0)

        for solution in frame.ik_solutions.values():
            for joint_type, angle_rad in solution.angles_rad.items():
                spec = description.joint_ranges[joint_type]
                angle_deg = np.degrees(angle_rad)
                self.assertGreaterEqual(angle_deg, spec.min_deg - 1e-8)
                self.assertLessEqual(angle_deg, spec.max_deg + 1e-8)

    def test_unreachable_foot_target_reports_residual(self):
        description, _catalog = self.load_inputs()
        geometry = mass_model.robot_geometry(description)
        pose = mass_model.make_body_pose(geometry, description.viewer.body_z_m, 0.0, 0.0)
        targets = ik.build_stand_targets(geometry)
        far_target = targets["front_left"] + np.array([1.0, 0.0, 0.0])

        solution = ik.solve_leg_ik(
            description,
            pose,
            "front_left",
            far_target,
            tolerance_m=1e-5,
            max_iterations=35,
        )

        self.assertFalse(solution.reached)
        self.assertGreater(solution.residual_m, 0.2)

    def test_support_polygon_margin_detects_inside_and_outside_com(self):
        square = [
            np.array([0.0, 0.0]),
            np.array([1.0, 0.0]),
            np.array([1.0, 1.0]),
            np.array([0.0, 1.0]),
        ]

        self.assertGreater(ik.support_polygon_margin(np.array([0.5, 0.5]), square), 0.0)
        self.assertLess(ik.support_polygon_margin(np.array([1.5, 0.5]), square), 0.0)

    def test_crawl_walk_keeps_the_com_inside_the_support_polygon(self):
        description, catalog = self.load_inputs()
        case = ik.build_ik_case(
            description,
            catalog,
            out_dir=Path("/tmp/ik_test_unused"),
            primitive="crawl_walk",
            cycles=1,
            step_length_m=0.030,
            step_height_m=0.018,  # the default crawl's foot lift, see view_mujoco.CRAWL_STEP_HEIGHT_M
        )
        self.assertEqual([frame.frame_index for frame in case.frames if not frame.safety.safe_to_execute], [])
        swing_frames = [frame for frame in case.frames if len(frame.support_legs) == 3]
        self.assertTrue(swing_frames)
        # While a leg is in the air the COM is well inside the triangle of the other three.
        self.assertGreater(min(frame.safety.support_polygon_margin_m for frame in swing_frames), 0.008)
        # Each leg took one step; the body ends one step ahead, back on the centre line.
        self.assertAlmostEqual(case.frames[-1].body_xy_m[0], 0.030, places=9)
        self.assertAlmostEqual(case.frames[-1].body_xy_m[1], 0.0, places=9)
        first, last = case.frames[0], case.frames[-1]
        for leg in mass_model.LEG_ORDER:
            # In the body frame the feet are back where they started.
            np.testing.assert_allclose(last.ik_solutions[leg].target_m, first.ik_solutions[leg].target_m, atol=1e-9)

    def test_front_and_rear_actuators_meeting_makes_a_frame_infeasible(self):
        description, catalog = self.load_inputs()
        geometry = mass_model.robot_geometry(description)
        targets = ik.build_stand_targets(geometry)

        def frame_with(toward_each_other_m, lift_m):
            moved = {leg: point.copy() for leg, point in targets.items()}
            moved["front_left"] += np.array([-toward_each_other_m, 0.0, lift_m])
            moved["rear_left"] += np.array([toward_each_other_m, 0.0, lift_m])
            return ik.build_trajectory_frame(
                description, catalog, 0, 0.0, "stand", 0.0, 0.0, moved, tuple(mass_model.LEG_ORDER), {},
                min_torque_margin=1.0, min_joint_limit_margin_deg=1.0, ik_tolerance_m=1e-4,
            )

        stand = frame_with(0.0, 0.0)
        self.assertGreater(stand.safety.front_rear_actuator_clearance_m, 0.05)
        self.assertNotIn("actuator_interference", stand.safety.failure_reasons)
        # Front foot far back and rear foot far forward, both lifted: the legs on that side cross.
        crossed = frame_with(0.18, 0.12)
        self.assertLess(crossed.safety.front_rear_actuator_clearance_m, 0.0)
        self.assertIn("actuator_interference", crossed.safety.failure_reasons)
        self.assertFalse(crossed.safety.safe_to_execute)

    def test_crawl_step_marks_unsupported_frames_unsafe(self):
        description, catalog = self.load_inputs()
        # Lifting a leg without shifting the body leaves a support triangle bounded by one body
        # diagonal. The COM is on one side of the body centre, so lifting either a front or a
        # rear leg on the same side must put it outside.
        unsafe = []
        for swing_leg in ("front_left", "rear_left"):
            case = ik.build_ik_case(
                description,
                catalog,
                out_dir=Path("/tmp/ik_test_unused"),
                primitive="crawl_step",
                frame_count=5,
                swing_leg=swing_leg,
            )
            unsafe.extend(frame for frame in case.frames if not frame.safety.safe_to_execute)
        self.assertTrue(unsafe)
        reasons = {reason for frame in unsafe for reason in frame.safety.failure_reasons}
        self.assertIn("support_polygon", reasons)


if __name__ == "__main__":
    unittest.main()
