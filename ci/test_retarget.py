import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from src.components.d_motion_annotation_and_ik.d1_prepare_dataset import viewer as datasets
from src.components.d_motion_annotation_and_ik.d2_retarget import metrics, retarget, view
from src.components.d_motion_annotation_and_ik.d2_retarget.keypoints import LEGS, SKELETONS, LegJoints, SkeletonMap
from src.components.d_motion_annotation_and_ik.d2_retarget.source import CONTACT, SWING, build_targets, target_names

# The synthetic animal is the robot itself, this many times larger.
ENLARGEMENT = 2.0
FPS = 60.0


@dataclass(frozen=True)
class Clip:
    name: str
    xyz: np.ndarray
    names: tuple
    fps: float
    up_axis: int = 2
    confidence: np.ndarray | None = None


class RetargetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = retarget.load_robot()
        cls.model = cls.robot.model
        cls.names = target_names()

    def joint_address(self, name: str) -> int:
        return int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)])

    def animal_clip(self, qpos: np.ndarray, name: str = "synthetic") -> Clip:
        """The robot's own keypoints along `qpos`, enlarged: an animal of the robot's proportions."""
        data = mujoco.MjData(self.model)
        xyz = np.empty((len(qpos), len(self.names), 3))
        for frame, pose in enumerate(qpos):
            data.qpos[:] = pose
            mujoco.mj_kinematics(self.model, data)
            for column, target in enumerate(self.names):
                xyz[frame, column] = ENLARGEMENT * self.robot.frame_position(data, target)
        return Clip(name=name, xyz=xyz, names=self.names, fps=FPS)

    def animal_skeleton(self) -> SkeletonMap:
        dimensions = self.robot.dimensions
        data = mujoco.MjData(self.model)
        mujoco.mj_kinematics(self.model, data)
        at = {target: self.robot.frame_position(data, target).copy() for target in self.names}

        def ratio(end: str, height: float) -> float:
            centre = 0.5 * (at[f"{end}_left_hip"] + at[f"{end}_right_hip"])
            leg = f"{end}_left"
            chain = (np.linalg.norm(at[f"{leg}_knee"] - centre) + np.linalg.norm(at[f"{leg}_ankle"] - at[f"{leg}_knee"])
                     + np.linalg.norm(at[f"{leg}_foot"] - at[f"{leg}_ankle"]))
            return height / chain

        return SkeletonMap(
            dataset="synthetic", metres_per_unit=1.0,
            rear_centre=("rear_left_hip", "rear_right_hip"), front_centre=("front_left_hip", "front_right_hip"),
            rear_left_right=("rear_left_hip", "rear_right_hip"), front_left_right=("front_left_hip", "front_right_hip"),
            legs={leg: LegJoints(f"{leg}_knee", f"{leg}_ankle", f"{leg}_foot") for leg in LEGS},
            head=("head",),
            rear_standing_ratio=ratio("rear", dimensions.rear_hip_height),
            front_standing_ratio=ratio("front", dimensions.front_hip_height),
        )

    def standing(self, frames: int) -> np.ndarray:
        return np.tile(self.model.qpos0, (frames, 1))

    def stepping(self, frames: int) -> np.ndarray:
        """Standing, with the front left foot lifted and set down once; it stands still for the
        first and the last ten frames."""
        qpos = self.standing(frames)
        lift = np.zeros(frames)
        lift[10:-10] = np.sin(np.linspace(0.0, np.pi, frames - 20)) ** 2
        qpos[:, self.joint_address("front_left_hip_pitch")] += 0.35 * lift
        qpos[:, self.joint_address("front_left_knee_bend")] += 0.70 * lift
        return qpos

    def test_standing_animal_becomes_standing_robot(self):
        result, derived, row = retarget.retarget_clip(self.robot, self.animal_clip(self.standing(20)), self.animal_skeleton())
        self.assertAlmostEqual(result.targets.scale, 1.0 / ENLARGEMENT, places=6)
        self.assertAlmostEqual(result.time_scale, np.sqrt(1.0 / ENLARGEMENT), places=6)
        self.assertAlmostEqual(result.fps, FPS / np.sqrt(1.0 / ENLARGEMENT), places=6)
        self.assertTrue((result.targets.contact == CONTACT).all())
        self.assertTrue(result.converged.all())
        self.assertLess(np.abs(result.qpos[:, 7:] - self.model.qpos0[7:]).max(), 0.02)
        self.assertLess(row["foot_error_max_mm"], 0.5)
        self.assertLess(row["foot_slip_max_mm"], 0.1)
        self.assertLess(row["limit_violation_max_rad"], 1.0e-9)

    def test_lifted_foot_is_followed_and_the_others_stay_put(self):
        qpos = self.stepping(60)
        result, derived, row = retarget.retarget_clip(self.robot, self.animal_clip(qpos), self.animal_skeleton())
        column = LEGS.index("front_left")
        contact = result.targets.contact
        self.assertEqual(contact[0, column], CONTACT)
        self.assertEqual(contact[30, column], SWING)
        self.assertEqual(contact[-1, column], CONTACT)
        others = [index for index in range(len(LEGS)) if index != column]
        self.assertTrue((contact[:, others] == CONTACT).all())
        self.assertLess(row["foot_error_max_mm"], 3.0)
        self.assertLess(row["foot_slip_max_mm"], 1.0)
        self.assertLess(row["limit_violation_max_rad"], 1.0e-9)
        # The lifted foot rises as far as the animal's did, at the robot's size.
        data = mujoco.MjData(self.model)
        data.qpos[:] = qpos[30]
        mujoco.mj_kinematics(self.model, data)
        wanted = self.robot.frame_position(data, "front_left_foot")[2]
        self.assertAlmostEqual(derived["reached"]["front_left_foot"][30, 2], wanted, delta=0.003)

    def test_recorded_timing_is_kept_on_request(self):
        result, _derived, _row = retarget.retarget_clip(
            self.robot, self.animal_clip(self.standing(5)), self.animal_skeleton(), time_scaling=False)
        self.assertEqual(result.time_scale, 1.0)
        self.assertEqual(result.fps, FPS)

    def test_written_motion_has_the_keys_the_tracking_task_reads(self):
        result, derived, _row = retarget.retarget_clip(self.robot, self.animal_clip(self.stepping(32)), self.animal_skeleton())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "motion.npz"
            retarget.write(self.robot, result, derived, path)
            with np.load(path, allow_pickle=False) as stored:
                frames, hinges, bodies = 32, self.model.njnt - 1, self.model.nbody - 1
                self.assertEqual(stored["joint_pos"].shape, (frames, hinges))
                self.assertEqual(stored["joint_vel"].shape, (frames, hinges))
                for key, width in (("body_pos_w", 3), ("body_quat_w", 4), ("body_lin_vel_w", 3), ("body_ang_vel_w", 3)):
                    self.assertEqual(stored[key].shape, (frames, bodies, width))
                self.assertEqual(stored["qpos"].shape, (frames, self.model.nq))
                self.assertEqual(stored["foot_contact"].shape, (frames, 4))
                self.assertEqual(len(stored["joint_names"]), hinges)
                self.assertEqual(len(stored["body_names"]), bodies)
                self.assertEqual(str(stored["geometry_stamp"]), self.robot.geometry_stamp)
                self.assertIn("head_claw", [str(name) for name in stored["label_missing"]])
                # Joint velocity is the change of joint angle over the output frame time.
                address = self.joint_address("front_left_knee_bend") - 7
                expected = (stored["joint_pos"][17, address] - stored["joint_pos"][15, address]) * float(stored["fps"]) / 2.0
                self.assertAlmostEqual(stored["joint_vel"][16, address], expected, places=6)

    def test_exchanged_left_and_right_are_refused(self):
        clip = self.animal_clip(self.standing(5))
        exchanged = tuple(name.replace("left", "LEFT").replace("right", "left").replace("LEFT", "right")
                          for name in clip.names)
        with self.assertRaises(ValueError) as raised:
            build_targets(Clip(clip.name, clip.xyz, exchanged, clip.fps), self.animal_skeleton(), self.robot.dimensions)
        self.assertIn("left and right", str(raised.exception))

    def test_clip_without_joint_names_is_refused(self):
        clip = self.animal_clip(self.standing(5))
        with self.assertRaises(ValueError) as raised:
            build_targets(Clip(clip.name, clip.xyz, None, clip.fps), self.animal_skeleton(), self.robot.dimensions)
        self.assertIn("no joint names", str(raised.exception))

    def test_unobserved_point_is_not_pulled_on(self):
        clip = self.animal_clip(self.standing(8))
        confidence = np.ones(clip.xyz.shape[:2])
        confidence[:, clip.names.index("front_left_foot")] = 0.0
        targets = build_targets(Clip(clip.name, clip.xyz, clip.names, clip.fps, confidence=confidence),
                                self.animal_skeleton(), self.robot.dimensions)
        self.assertTrue((targets.weights["front_left_foot"] == 0.0).all())
        self.assertTrue((targets.contact[:, LEGS.index("front_left")] == -1).all())
        self.assertTrue((targets.weights["rear_left_foot"] == 1.0).all())

    def test_metrics_csv_keeps_other_clips_when_merging(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.csv"
            metrics.write_csv([{"clip": "a", "frames": 1.0}], path, merge=False)
            metrics.write_csv([{"clip": "b", "frames": 2.0}], path, merge=True)
            self.assertEqual(path.read_text(encoding="utf-8").splitlines(), ["clip,frames", "a,1.0", "b,2.0"])

    def playlist(self, lengths, **options):
        paths = [Path(f"clip{index}.npz") for index in range(len(lengths))]
        opened = []

        def loader(path):
            opened.append(path.stem)
            return {"qpos": np.zeros((lengths[paths.index(path)], 1)), "fps": 60.0}, None

        return view.Playlist(paths, 0, loader, **options), opened

    def test_playback_moves_on_to_the_next_clip_by_itself(self):
        playlist, opened = self.playlist([3, 2])
        seen = []
        for _ in range(7):
            seen.append((playlist.index, playlist.frame))
            playlist.tick()
        # Three frames of the first clip, two of the second, then the first again.
        self.assertEqual(seen, [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (0, 0), (0, 1)])
        self.assertEqual(opened, ["clip0", "clip1", "clip0"])

    def test_playback_keys(self):
        playlist, _opened = self.playlist([5, 5, 5])
        playlist.key(view.KEY_RIGHT)
        playlist.tick()
        self.assertEqual((playlist.index, playlist.frame), (1, 0))
        playlist.key(view.KEY_LEFT)
        playlist.key(view.KEY_LEFT)
        playlist.tick()
        self.assertEqual(playlist.index, 2)  # before the first comes the last
        playlist.tick()
        playlist.key(view.KEY_SPACE)
        playlist.tick()
        playlist.tick()
        self.assertEqual(playlist.frame, 1)  # paused: time stands still
        playlist.key(view.KEY_PERIOD)
        playlist.tick()
        self.assertEqual(playlist.frame, 2)
        playlist.key(view.KEY_COMMA)
        playlist.tick()
        self.assertEqual(playlist.frame, 1)
        playlist.key(view.KEY_SPACE)
        playlist.key(view.KEY_R)
        playlist.tick()
        self.assertEqual((playlist.index, playlist.frame), (2, 0))
        self.assertIn("3/3  clip2", playlist.label()[0])

    def test_playback_stays_on_one_clip_on_request(self):
        playlist, opened = self.playlist([2, 2], repeat=True)
        for _ in range(5):
            playlist.tick()
        self.assertEqual(playlist.index, 0)
        self.assertEqual(opened, ["clip0"])

    def test_light_theme_changes_only_what_is_drawn(self):
        mjcf = retarget.robot_mjcf()
        light = mujoco.MjModel.from_xml_string(view.light_theme(mjcf))
        self.assertEqual((light.nq, light.nbody, light.ngeom), (self.model.nq, self.model.nbody, self.model.ngeom))
        np.testing.assert_array_equal(light.jnt_range, self.model.jnt_range)
        np.testing.assert_array_equal(light.body_pos, self.model.body_pos)
        ground = mujoco.mj_name2id(light, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        self.assertGreater(light.mat_rgba[light.geom_matid[ground], :3].min(), 0.9)

    @unittest.skipUnless(datasets.ARCHIVE.is_file(), f"MANN archive not downloaded: {datasets.ARCHIVE}")
    def test_recorded_dog_walk_is_retargeted_within_the_joint_limits(self):
        name = next(item for item in retarget.clip_names("mann") if item.endswith(datasets.DEFAULT_CLIP))
        clip = retarget.read_clip("mann", name)
        _result, _derived, row = retarget.retarget_clip(self.robot, clip, SKELETONS["mann"])
        self.assertLess(row["limit_violation_max_rad"], 1.0e-9)
        self.assertLess(row["foot_error_mean_mm"], 2.0)
        self.assertGreater(row["contact_fraction"], 0.3)

    @unittest.skipUnless((datasets.DOGML / "motion/dog").is_dir() and datasets.ARCHIVE.is_file(),
                         "DogML or MANN not downloaded")
    def test_dogml_joint_order_agrees_with_mann_on_their_shared_clip(self):
        name = next(item for item in retarget.clip_names("mann") if item.endswith(datasets.DEFAULT_CLIP))
        mann = build_targets(retarget.read_clip("mann", name), SKELETONS["mann"], self.robot.dimensions)
        dogml = build_targets(retarget.read_clip("dogml", datasets.DEFAULT_DOGML_CLIP), SKELETONS["dogml"],
                              self.robot.dimensions)
        # Same dog, same motion: the two skeletons give the same size and the same footfalls.
        self.assertAlmostEqual(mann.scale, dogml.scale, delta=0.01)
        frames = min(mann.frame_count, dogml.frame_count)
        agreement = (mann.contact[:frames] == dogml.contact[:frames]).mean()
        self.assertGreater(agreement, 0.9)


if __name__ == "__main__":
    unittest.main()
