"""d3's batched actuators against b's own control law, and the motion library against d2."""

import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np
import torch

from src.components.b_mujoco_sim import mujoco_contact
from src.components.d_motion_annotation_and_ik.d3_labelled_training import motions
from src.components.d_motion_annotation_and_ik.d3_labelled_training import robot as d3robot

WORLDS = 64
GAINS = ((d3robot.STIFFNESS, d3robot.DAMPING), (2.0, 0.1))


def b_joint_torques(model: mujoco.MjModel, qpos: np.ndarray, qvel: np.ndarray, target: np.ndarray,
                    kp: float, kd: float) -> np.ndarray:
    """Hinge torques from b's hold law and knee springs, in b's model with its tendons."""
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:] = qpos, qvel
    mujoco.mj_forward(model, data)
    transmissions = mujoco_contact.actuator_transmissions(model)
    data.ctrl[:] = mujoco_contact.position_hold_torques(model, data, target, kp, kd, True, transmissions)
    data.qfrc_applied[:] = 0.0
    mujoco_contact.KneeSpringField(model).apply(data)
    mujoco.mj_forward(model, data)
    return (data.qfrc_actuator + data.qfrc_applied)[6:].copy()


@unittest.skipUnless(torch.cuda.is_available(), "the parallel simulation needs an NVIDIA GPU")
class ActuatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = d3robot.load_robot_model()
        cls.b_model = mujoco.MjModel.from_xml_string(cls.robot.mjcf)

    def make_env(self, kp: float, kd: float):
        from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
        from mjlab.envs import mdp
        from mjlab.envs.mdp.actions import JointPositionActionCfg
        from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
        from mjlab.scene import SceneCfg
        from mjlab.sim import SimulationCfg

        cfg = ManagerBasedRlEnvCfg(
            scene=SceneCfg(num_envs=WORLDS, entities={"robot": d3robot.robot_entity_cfg(self.robot.mjcf, kp, kd)}),
            observations={"actor": ObservationGroupCfg(terms={"q": ObservationTermCfg(func=mdp.joint_pos_rel)})},
            actions={"joint_pos": JointPositionActionCfg(entity_name="robot", actuator_names=(".*",), scale=1.0,
                                                         use_default_offset=True)},
            sim=SimulationCfg(),
            decimation=1,
            episode_length_s=1.0,
        )
        return ManagerBasedRlEnv(cfg=cfg, device="cuda:0")

    def test_joint_torques_match_b(self):
        rng = np.random.default_rng(0)
        model = self.b_model
        hinge_range = model.jnt_range[1:]
        no_load = np.array([drive.no_load_speed_rad_s for drive in self.robot.drives])
        for kp, kd in GAINS:
            with self.subTest(kp=kp, kd=kd):
                env = self.make_env(kp, kd)
                entity = env.scene["robot"]
                self.assertEqual(tuple(entity.joint_names), self.robot.joint_names)
                joint_pos = rng.uniform(hinge_range[:, 0], hinge_range[:, 1], (WORLDS, len(hinge_range)))
                # Speeds up to twice the no-load speed, so every part of the torque-speed line is used.
                speed_scale = np.ones(len(hinge_range)) * no_load.max()
                for drive in self.robot.drives:
                    speed_scale[self.robot.joint_names.index(drive.joint)] = drive.no_load_speed_rad_s
                joint_vel = rng.uniform(-2.0, 2.0, (WORLDS, len(hinge_range))) * speed_scale
                targets = rng.uniform(hinge_range[:, 0], hinge_range[:, 1], (WORLDS, len(hinge_range)))

                entity.write_joint_state_to_sim(torch.tensor(joint_pos, dtype=torch.float, device="cuda:0"),
                                                torch.tensor(joint_vel, dtype=torch.float, device="cuda:0"))
                env.sim.forward()
                actuated = [self.robot.joint_names.index(drive.joint) for drive in self.robot.drives]
                # The action is ordered as the action term's targets; b's controls as its actuators.
                action_joints = [self.robot.joint_names.index(name)
                                 for name in env.action_manager.get_term("joint_pos").target_names]
                self.assertEqual(sorted(action_joints), sorted(actuated))
                action = torch.tensor(targets[:, action_joints], dtype=torch.float, device="cuda:0")
                env.action_manager.process_action(action)
                env.action_manager.apply_action()
                env.scene.write_data_to_sim()
                env.sim.forward()
                d3 = env.sim.data.qfrc_actuator.cpu().numpy()[:, 6:]

                qpos0 = model.qpos0.copy()
                for world in range(WORLDS):
                    qpos = qpos0.copy()
                    qpos[7:] = joint_pos[world]
                    qvel = np.zeros(model.nv)
                    qvel[6:] = joint_vel[world]
                    expected = b_joint_torques(model, qpos, qvel, targets[world, actuated], kp, kd)
                    # The jaw follower has no motor in either model.
                    np.testing.assert_allclose(d3[world], expected, atol=2.0e-3, rtol=1.0e-4,
                                               err_msg=f"world {world}")
                env.close()


    def test_thermal_state_follows_the_two_time_constant_model(self):
        """At the rated torque held for t seconds, θ = a(1 − e^(−t/t_f)) + (1 − a)(1 − e^(−t/t_s))."""
        env = self.make_env(*GAINS[0])
        dt = env.sim.mj_model.opt.timestep
        seconds = 30.0
        for actuator in d3robot.drive_actuators(env.scene["robot"]):
            actuator.motor_torque = torch.full_like(actuator.theta_fast, actuator.cfg.rated_torque_nm)
        for _ in range(int(round(seconds / dt))):
            env.scene["robot"].update(dt)
        for actuator in d3robot.drive_actuators(env.scene["robot"]):
            cfg = actuator.cfg
            expected = (cfg.fast_fraction * (1.0 - np.exp(-seconds / cfg.t_fast_s))
                        + (1.0 - cfg.fast_fraction) * (1.0 - np.exp(-seconds / cfg.t_slow_s)))
            np.testing.assert_allclose(actuator.theta.cpu().numpy(), expected, rtol=1.0e-3)  # float32 over 15 000 steps
        env.scene["robot"].reset()
        for actuator in d3robot.drive_actuators(env.scene["robot"]):
            self.assertEqual(float(actuator.theta.abs().max()), 0.0)
        env.close()


class SpringTableTest(unittest.TestCase):
    def test_table_reproduces_b_spring(self):
        robot = d3robot.load_robot_model()
        model = mujoco.MjModel.from_xml_string(robot.mjcf)
        field = mujoco_contact.KneeSpringField(model)
        data = mujoco.MjData(model)
        rng = np.random.default_rng(1)
        springs = [drive for drive in robot.drives if drive.spring_angle_rad]
        self.assertEqual(len(springs), 4)
        for drive in springs:
            joint = model.joint(drive.joint)
            for angle in rng.uniform(joint.range[0], joint.range[1], 50):
                mujoco.mj_resetData(model, data)
                data.qpos[joint.qposadr[0]] = angle
                mujoco.mj_kinematics(model, data)
                field.apply(data)
                expected = data.qfrc_applied[joint.dofadr[0]]
                table = np.interp(angle, drive.spring_angle_rad, drive.spring_torque_nm)
                self.assertAlmostEqual(table, expected, delta=1.0e-3)


class MotionLibraryTest(unittest.TestCase):
    def test_resampling_keeps_poses_and_rate(self):
        """A clip written by d2 and resampled: same poses at shared instants, lifted onto z = 0."""
        robot = d3robot.load_robot_model()
        model = mujoco.MjModel.from_xml_string(robot.mjcf)
        fps = 80.0
        frames = 161
        qpos = np.tile(model.qpos0, (frames, 1))
        t = np.arange(frames) / fps
        qpos[:, 0] = 0.3 * t
        qpos[:, 7:] += 0.2 * np.sin(2.0 * np.pi * t)[:, None]
        yaw = 0.5 * t
        qpos[:, 3], qpos[:, 6] = np.cos(yaw / 2.0), np.sin(yaw / 2.0)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "src"
            source.mkdir()
            np.savez(source / "clip.npz", qpos=qpos, fps=fps, geometry_stamp=robot.geometry_stamp,
                     foot_contact=np.ones((frames, 4), dtype=np.int8), joint_names=list(robot.joint_names),
                     body_names=list(robot.body_names), foot_names=list(d3robot.LEGS), label_missing=["head_claw"])
            out = motions.build_library("synthetic", fps=50.0, out=Path(tmp) / "lib.npz", source_dir=source)
            library = motions.load_library(out)
        self.assertEqual(int(library["clip_length"][0]), 101)  # 2 s at 50 Hz
        # 0.4 s is a frame of both rates.
        np.testing.assert_allclose(library["joint_pos"][20], qpos[32, 7:], atol=1.0e-6)
        root = list(library["body_names"]).index(d3robot.ROOT_BODY)
        np.testing.assert_allclose(library["body_pos_w"][20, root, :2], qpos[32, :2], atol=1.0e-6)
        self.assertAlmostEqual(float(library["body_pos_w"][20, root, 2]),
                               qpos[32, 2] - robot.ground_height_m + float(library["ground_lift"][20]), places=6)
        np.testing.assert_allclose(library["body_lin_vel_w"][50, root, 0], 0.3, atol=1.0e-4)
        np.testing.assert_allclose(library["body_ang_vel_w"][50, root, 2], 0.5, atol=1.0e-4)

    def test_lift_covers_penetration_without_steps(self):
        rng = np.random.default_rng(2)
        penetration = np.zeros(300)
        penetration[rng.integers(0, 300, 20)] = rng.uniform(0.0, 0.04, 20)
        lift = motions.smooth_lift(penetration)
        self.assertTrue(np.all(lift >= penetration - 1.0e-12))
        # A 4 cm spike spreads over 11 frames: no step exceeds a fifth of it.
        self.assertLess(float(np.abs(np.diff(lift)).max()), 0.04 / 5)

    def test_raised_frames_leave_nothing_below_the_ground(self):
        robot = d3robot.load_robot_model()
        model = mujoco.MjModel.from_xml_string(robot.mjcf)
        qpos = np.tile(model.qpos0, (60, 1))
        qpos[20:30, 2] -= 0.03  # sink the robot 3 cm for ten frames
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "src"
            source.mkdir()
            np.savez(source / "clip.npz", qpos=qpos, fps=50.0, geometry_stamp=robot.geometry_stamp,
                     foot_contact=np.ones((60, 4), dtype=np.int8), joint_names=list(robot.joint_names),
                     body_names=list(robot.body_names), foot_names=list(d3robot.LEGS), label_missing=["head_claw"])
            library = motions.load_library(motions.build_library("synthetic", fps=50.0, out=Path(tmp) / "lib.npz",
                                                                 source_dir=source))
        root = list(library["body_names"]).index(d3robot.ROOT_BODY)
        rebuilt = np.tile(model.qpos0, (60, 1))
        rebuilt[:, :3] = library["body_pos_w"][:, root]
        rebuilt[:, 2] += robot.ground_height_m  # back into b's frame for the geometry check
        lowest = motions.lowest_points(model, rebuilt) - robot.ground_height_m
        self.assertGreater(float(lowest.min()), -1.0e-6)
        self.assertAlmostEqual(float(lowest[0]), 0.0, places=6)  # untouched frames stay on the ground

    def test_stale_geometry_is_refused(self):
        robot = d3robot.load_robot_model()
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "src"
            source.mkdir()
            model = mujoco.MjModel.from_xml_string(robot.mjcf)
            np.savez(source / "clip.npz", qpos=np.tile(model.qpos0, (5, 1)), fps=50.0, geometry_stamp="0" * 16,
                     foot_contact=np.ones((5, 4), dtype=np.int8))
            with self.assertRaisesRegex(ValueError, "run d2 again"):
                motions.build_library("synthetic", out=Path(tmp) / "lib.npz", source_dir=source)


if __name__ == "__main__":
    unittest.main()
