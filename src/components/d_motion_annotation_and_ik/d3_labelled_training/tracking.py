"""Physics tracking of a motion library: the teacher's environment.

The task follows mjlab's motion tracking task (a re-implementation of BeyondMimic): the policy
gives joint position targets, and is rewarded for keeping its bodies on the reference. Three
changes adapt it to this robot and to many clips.

* The reference is a library of clips (`motions.py`). Each environment follows one clip; at the
  clip's last frame the episode ends as a time-out. Start points are drawn per one-second bin of
  every clip, more often where episodes failed (BeyondMimic's adaptive sampling, over the
  library instead of one clip).
* The policy sees the reference at several future frames, as the full-body tracker of
  MaskedMimic does; with one clip a policy can memorize what comes next, with thousands it cannot.
* Lengths, speeds and forces are scaled from the humanoid settings to a robot of 0.225 m hip
  height and 3.2 kg. Angles are kept.

The jaw is not recorded in any dataset (d2 marks it as missing): its joints are left out of the
reference the policy sees, and its bodies are not tracked.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs import mdp as env_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import CommandTerm, CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.tracking import mdp as tracking_mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import (
    quat_apply,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    subtract_frame_transforms,
    matrix_from_quat,
    yaw_quat,
)
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from . import robot as robot_module
from .motions import library_path, load_library

# Physical scale of this robot relative to the humanoid the mjlab settings were tuned for:
# hip height 0.225 m against about 0.8 m. Lengths scale with it, speeds with its square root
# (equal Froude number), angles not at all.
LENGTH_SCALE = 0.28
SPEED_SCALE = math.sqrt(LENGTH_SCALE)
MASS_SCALE = 3.2 / 35.0

ROOT_BODY = robot_module.ROOT_BODY
# The anchor is the trunk at the waist: mid-trunk and at hip height. The floating base's frame
# lies at ground level below it, where a small pitch error would swing the head by the trunk's
# length plus its height.
ANCHOR_BODY = "waist_yaw_body"
LEG_BODIES = tuple(f"{leg}_{part}_body" for leg in robot_module.LEGS for part in ("hip_pitch", "knee", "toe"))
TRACKED_BODIES = (ROOT_BODY, ANCHOR_BODY, robot_module.FRONT_BODY, *LEG_BODIES, "neck_pitch_body",
                  robot_module.HEAD_BODY)
END_BODIES = tuple(f"{leg}_toe_body" for leg in robot_module.LEGS) + (robot_module.HEAD_BODY,)
UNLABELLED_JOINTS = ("head_claw", "head_claw_lower")
FUTURE_STEPS = (0, 1, 2, 4, 8, 16)
CONTROL_DECIMATION = 10  # 0.002 s physics, 50 Hz control
EXPERIMENT = "d3_tracking"

PUSH_VELOCITY = {
    "x": (-0.5 * SPEED_SCALE, 0.5 * SPEED_SCALE),
    "y": (-0.5 * SPEED_SCALE, 0.5 * SPEED_SCALE),
    "z": (-0.2 * SPEED_SCALE, 0.2 * SPEED_SCALE),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
}


@dataclass
class Rk4MujocoCfg(MujocoCfg):
    """mjlab's MuJoCo options with b's integrator, which mjlab's settings do not list."""

    def apply(self, model: mujoco.MjModel) -> None:
        super().apply(model)
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4


class MotionLibraryCommand(CommandTerm):
    """The reference along a clip of the library, one frame per control step.

    Its attribute names follow mjlab's `MotionCommand`, so that mjlab's tracking rewards,
    terminations and observations apply to it unchanged.
    """

    cfg: "MotionLibraryCommandCfg"
    _env: ManagerBasedRlEnv

    def __init__(self, cfg: "MotionLibraryCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.entity_name]
        if cfg.body_names[0] != ROOT_BODY:
            raise ValueError(f"the first tracked body must be the floating base {ROOT_BODY}")
        if cfg.anchor_body_name not in cfg.body_names:
            raise ValueError(f"the anchor {cfg.anchor_body_name} must be a tracked body")
        self.robot_anchor_body_index = self.robot.body_names.index(cfg.anchor_body_name)
        self.motion_anchor_body_index = cfg.body_names.index(cfg.anchor_body_name)
        self.body_indexes = torch.tensor(self.robot.find_bodies(cfg.body_names, preserve_order=True)[0],
                                         dtype=torch.long, device=self.device)

        library = load_library(Path(cfg.motion_file))
        if abs(float(library["fps"]) - 1.0 / env.step_dt) > 1.0e-6:
            raise ValueError(f"{cfg.motion_file} is at {float(library['fps'])} Hz, the control rate is "
                             f"{1.0 / env.step_dt} Hz")
        if tuple(library["joint_names"]) != tuple(self.robot.joint_names):
            raise ValueError("the library's joint order differs from the robot's")
        library_bodies = list(library["body_names"])
        library_body_index = [library_bodies.index(name) for name in cfg.body_names]
        names = list(library["clip_names"])
        clips = range(len(names)) if not cfg.clip_names else [names.index(name) for name in cfg.clip_names]
        starts, lengths = library["clip_start"], library["clip_length"]
        frames = np.concatenate([np.arange(starts[c], starts[c] + lengths[c]) for c in clips])

        def tensor(key: str, index=None) -> torch.Tensor:
            array = library[key][frames]
            if index is not None:
                array = array[:, index]
            return torch.tensor(array, dtype=torch.float32, device=self.device)

        self.clip_names = [names[c] for c in clips]
        self.clip_length = torch.tensor([lengths[c] for c in clips], dtype=torch.long, device=self.device)
        self.clip_start = torch.cumsum(self.clip_length, 0) - self.clip_length
        self.motion_joint_pos = tensor("joint_pos")
        self.motion_joint_vel = tensor("joint_vel")
        self.motion_body_pos_w = tensor("body_pos_w", library_body_index)
        self.motion_body_quat_w = tensor("body_quat_w", library_body_index)
        self.motion_body_lin_vel_w = tensor("body_lin_vel_w", library_body_index)
        self.motion_body_ang_vel_w = tensor("body_ang_vel_w", library_body_index)
        self.labelled_joints = torch.tensor([i for i, name in enumerate(self.robot.joint_names)
                                             if name not in UNLABELLED_JOINTS], dtype=torch.long, device=self.device)

        self.next_clip = 0
        self.assignment = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.clip_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[:, :, 0] = 1.0

        # One-second bins of every clip, for the adaptive choice of start points.
        bin_frames = max(int(round(cfg.bin_seconds / env.step_dt)), 1)
        bins_per_clip = torch.div(self.clip_length + bin_frames - 1, bin_frames, rounding_mode="floor")
        self.bin_frames = bin_frames
        self.bin_count = int(bins_per_clip.sum())
        self.bin_offset = torch.cumsum(bins_per_clip, 0) - bins_per_clip
        self.bin_clip = torch.repeat_interleave(torch.arange(len(self.clip_names), device=self.device), bins_per_clip)
        self.bin_first_frame = (torch.arange(self.bin_count, device=self.device) - self.bin_offset[self.bin_clip]) * bin_frames
        self.bin_frame_count = torch.minimum(self.clip_length[self.bin_clip] - self.bin_first_frame,
                                             torch.full_like(self.bin_first_frame, bin_frames))
        self.bin_failed_count = torch.zeros(self.bin_count, device=self.device)
        self._current_bin_failed = torch.zeros(self.bin_count, device=self.device)

        for name in ("error_anchor_pos", "error_anchor_rot", "error_anchor_lin_vel", "error_anchor_ang_vel",
                     "error_body_pos", "error_body_rot", "error_joint_pos", "error_joint_vel",
                     "sampling_entropy", "sampling_top1_prob"):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

    # Indexing.

    @property
    def frame(self) -> torch.Tensor:
        return self.clip_start[self.clip_ids] + self.time_steps

    def future_frame(self, steps: int) -> torch.Tensor:
        last = self.clip_length[self.clip_ids] - 1
        return self.clip_start[self.clip_ids] + torch.minimum(self.time_steps + steps, last)

    @property
    def at_clip_end(self) -> torch.Tensor:
        return self.time_steps >= self.clip_length[self.clip_ids] - 1

    # The reference, as mjlab's MotionCommand names it.

    @property
    def command(self) -> torch.Tensor:
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    @property
    def joint_pos(self) -> torch.Tensor:
        return self.motion_joint_pos[self.frame]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self.motion_joint_vel[self.frame]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self.motion_body_pos_w[self.frame] + self._env.scene.env_origins[:, None, :]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self.motion_body_quat_w[self.frame]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self.motion_body_lin_vel_w[self.frame]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self.motion_body_ang_vel_w[self.frame]

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self.motion_body_pos_w[self.frame, self.motion_anchor_body_index] + self._env.scene.env_origins

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self.motion_body_quat_w[self.frame, self.motion_anchor_body_index]

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self.motion_body_lin_vel_w[self.frame, self.motion_anchor_body_index]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self.motion_body_ang_vel_w[self.frame, self.motion_anchor_body_index]

    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self.robot.data.joint_pos

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self.robot.data.joint_vel

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w[:, self.body_indexes]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_link_quat_w[:, self.body_indexes]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_lin_vel_w[:, self.body_indexes]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_ang_vel_w[:, self.body_indexes]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_link_quat_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_lin_vel_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_ang_vel_w[:, self.robot_anchor_body_index]

    # Command term.

    def _update_metrics(self) -> None:
        self.metrics["error_anchor_pos"] = torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_rot"] = quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_anchor_lin_vel"] = torch.norm(self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1)
        self.metrics["error_anchor_ang_vel"] = torch.norm(self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1)
        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(-1)
        self.metrics["error_body_rot"] = quat_error_magnitude(self.body_quat_relative_w,
                                                              self.robot_body_quat_w).mean(-1)
        joints = self.labelled_joints
        self.metrics["error_joint_pos"] = torch.norm(self.joint_pos[:, joints] - self.robot_joint_pos[:, joints], dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.joint_vel[:, joints] - self.robot_joint_vel[:, joints], dim=-1)

    def _current_bins(self) -> torch.Tensor:
        return self.bin_offset[self.clip_ids] + torch.div(self.time_steps, self.bin_frames, rounding_mode="floor")

    def _sample_start(self, env_ids: torch.Tensor) -> None:
        if self.cfg.sampling_mode == "sequential":
            # Evaluation: every clip once from its first frame, in library order.
            order = torch.arange(len(env_ids), device=self.device) + self.next_clip
            self.assignment[env_ids] = order
            self.clip_ids[env_ids] = order % len(self.clip_names)
            self.time_steps[env_ids] = 0
            self.next_clip += len(env_ids)
            return
        if self.cfg.sampling_mode == "start":
            self.clip_ids[env_ids] = torch.randint(0, len(self.clip_names), (len(env_ids),), device=self.device)
            self.time_steps[env_ids] = 0
            return
        if self.cfg.sampling_mode == "adaptive":
            failed = self._env.termination_manager.terminated[env_ids]
            if torch.any(failed):
                bins = self._current_bins()[env_ids][failed]
                self._current_bin_failed += torch.bincount(bins, minlength=self.bin_count).float()
            weights = self.bin_failed_count + self.cfg.adaptive_uniform_ratio / float(self.bin_count)
        else:
            weights = torch.ones(self.bin_count, device=self.device)
        # A bin's chance also grows with its length, so that short last bins are not oversampled.
        probabilities = weights * self.bin_frame_count / self.bin_frames
        probabilities = probabilities / probabilities.sum()
        bins = torch.multinomial(probabilities, len(env_ids), replacement=True)
        offset = (torch.rand(len(env_ids), device=self.device) * self.bin_frame_count[bins]).long()
        self.clip_ids[env_ids] = self.bin_clip[bins]
        self.time_steps[env_ids] = self.bin_first_frame[bins] + torch.minimum(offset, self.bin_frame_count[bins] - 1)
        entropy = -(probabilities * (probabilities + 1.0e-12).log()).sum()
        self.metrics["sampling_entropy"][:] = entropy / math.log(self.bin_count) if self.bin_count > 1 else 1.0
        self.metrics["sampling_top1_prob"][:] = probabilities.max()

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        self._sample_start(env_ids)
        root_pos = self.body_pos_w[env_ids, 0].clone()
        root_ori = self.body_quat_w[env_ids, 0].clone()
        root_lin_vel = self.body_lin_vel_w[env_ids, 0].clone()
        root_ang_vel = self.body_ang_vel_w[env_ids, 0].clone()

        def ranges(table: dict[str, tuple[float, float]]) -> torch.Tensor:
            bounds = torch.tensor([table.get(key, (0.0, 0.0)) for key in ("x", "y", "z", "roll", "pitch", "yaw")],
                                  device=self.device)
            return sample_uniform(bounds[:, 0], bounds[:, 1], (len(env_ids), 6), device=self.device)

        pose = ranges(self.cfg.pose_range)
        root_pos += pose[:, :3]
        root_ori = quat_mul(quat_from_euler_xyz(pose[:, 3], pose[:, 4], pose[:, 5]), root_ori)
        velocity = ranges(self.cfg.velocity_range)
        root_lin_vel += velocity[:, :3]
        root_ang_vel += velocity[:, 3:]
        joint_pos = self.joint_pos[env_ids].clone()
        joint_pos += sample_uniform(self.cfg.joint_position_range[0], self.cfg.joint_position_range[1],
                                    joint_pos.shape, device=self.device)
        limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos = torch.clip(joint_pos, limits[:, :, 0], limits[:, :, 1])
        self.robot.write_joint_state_to_sim(joint_pos, self.joint_vel[env_ids], env_ids=env_ids)
        self.robot.write_root_state_to_sim(torch.cat([root_pos, root_ori, root_lin_vel, root_ang_vel], dim=-1),
                                           env_ids=env_ids)
        self.robot.reset(env_ids=env_ids)

    def update_relative_body_poses(self) -> None:
        """The reference bodies moved so that the reference anchor lies under the robot's, facing its way."""
        count = len(self.cfg.body_names)
        anchor_pos = self.anchor_pos_w[:, None, :].expand(-1, count, -1)
        anchor_quat = self.anchor_quat_w[:, None, :].expand(-1, count, -1)
        delta_pos = self.robot_anchor_pos_w[:, None, :].expand(-1, count, -1).clone()
        delta_pos[..., 2] = anchor_pos[..., 2]
        delta_ori = yaw_quat(quat_mul(self.robot_anchor_quat_w[:, None, :].expand(-1, count, -1),
                                      quat_inv(anchor_quat)))
        self.body_quat_relative_w = quat_mul(delta_ori, self.body_quat_w)
        self.body_pos_relative_w = delta_pos + quat_apply(delta_ori, self.body_pos_w - anchor_pos)

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.time_steps += 1
        else:
            self.time_steps[env_ids] += 1
        # The episode ends at the clip's last frame (`motion_end`); never read past it.
        self.time_steps = torch.minimum(self.time_steps, self.clip_length[self.clip_ids] - 1)
        self.update_relative_body_poses()
        if env_ids is None and self.cfg.sampling_mode == "adaptive":
            self.bin_failed_count = (self.cfg.adaptive_alpha * self._current_bin_failed
                                     + (1.0 - self.cfg.adaptive_alpha) * self.bin_failed_count)
            self._current_bin_failed.zero_()


@dataclass(kw_only=True)
class MotionLibraryCommandCfg(CommandTermCfg):
    motion_file: str
    entity_name: str = "robot"
    anchor_body_name: str = ANCHOR_BODY
    body_names: tuple[str, ...] = TRACKED_BODIES
    clip_names: tuple[str, ...] = ()  # empty: every clip of the library
    pose_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    velocity_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    joint_position_range: tuple[float, float] = (-0.1, 0.1)
    bin_seconds: float = 1.0
    adaptive_uniform_ratio: float = 0.1
    adaptive_alpha: float = 0.001
    sampling_mode: Literal["adaptive", "uniform", "start", "sequential"] = "adaptive"

    def build(self, env: ManagerBasedRlEnv) -> MotionLibraryCommand:
        return MotionLibraryCommand(self, env)


# Observations and terminations specific to the library.


def _command(env: ManagerBasedRlEnv, command_name: str) -> MotionLibraryCommand:
    return cast(MotionLibraryCommand, env.command_manager.get_term(command_name))


def reference_future(env: ManagerBasedRlEnv, command_name: str, steps: tuple[int, ...] = FUTURE_STEPS,
                     ) -> torch.Tensor:
    """For each future step: the labelled reference joint angles, and the reference anchor's
    position and orientation (first two columns of its rotation) in the robot anchor's frame."""
    command = _command(env, command_name)
    anchor = command.motion_anchor_body_index
    parts = []
    for step in steps:
        frame = command.future_frame(step)
        parts.append(command.motion_joint_pos[frame][:, command.labelled_joints])
        pos, ori = subtract_frame_transforms(
            command.robot_anchor_pos_w, command.robot_anchor_quat_w,
            command.motion_body_pos_w[frame, anchor] + env.scene.env_origins, command.motion_body_quat_w[frame, anchor])
        parts.append(pos)
        parts.append(matrix_from_quat(ori)[..., :2].reshape(env.num_envs, -1))
    return torch.cat(parts, dim=-1)


def reference_joint_vel(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    command = _command(env, command_name)
    return command.joint_vel[:, command.labelled_joints]


def motion_end(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    return _command(env, command_name).at_clip_end


def _actuator_stack(env: ManagerBasedRlEnv, name: str) -> torch.Tensor:
    return torch.cat([getattr(actuator, name) for actuator in robot_module.drive_actuators(env.scene["robot"])],
                     dim=-1)


def thermal_peak(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Highest normalized temperature rise among the actuators."""
    return _actuator_stack(env, "theta").max(dim=-1).values


def thermal_over_fraction(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Share of actuators above the thermal limit θ = 1."""
    return (_actuator_stack(env, "theta") > 1.0).float().mean(dim=-1)


def torque_saturated_fraction(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Share of actuators whose PD torque was cut by the torque-speed line or the stall torque."""
    return _actuator_stack(env, "saturated").float().mean(dim=-1)


def make_env_cfg(motion_file: str | Path | None = None, clip_names: tuple[str, ...] = (),
                 gains: str = "hold", action_scale: float | str = "quarter_stall", num_envs: int = 4096,
                 play: bool = False) -> ManagerBasedRlEnvCfg:
    robot = robot_module.load_robot_model()
    motion_file = str(motion_file if motion_file is not None else library_path("dogml"))
    stiffness, damping = robot_module.gains_for(gains, robot)
    action_scale = robot_module.action_scales(robot, stiffness, action_scale)

    actor_terms = {
        "reference": ObservationTermCfg(func=reference_future, params={"command_name": "motion"}),
        "reference_joint_vel": ObservationTermCfg(func=reference_joint_vel, params={"command_name": "motion"}),
        "base_lin_vel": ObservationTermCfg(func=env_mdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"},
                                           noise=Unoise(n_min=-0.5 * SPEED_SCALE, n_max=0.5 * SPEED_SCALE)),
        "base_ang_vel": ObservationTermCfg(func=env_mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"},
                                           noise=Unoise(n_min=-0.2, n_max=0.2)),
        "projected_gravity": ObservationTermCfg(func=env_mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05)),
        "joint_pos": ObservationTermCfg(func=env_mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01),
                                        params={"biased": True}),
        "joint_vel": ObservationTermCfg(func=env_mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5)),
        "actions": ObservationTermCfg(func=env_mdp.last_action),
    }
    critic_terms = {
        **{name: ObservationTermCfg(func=term.func, params=term.params) for name, term in actor_terms.items()},
        "body_pos": ObservationTermCfg(func=tracking_mdp.robot_body_pos_b, params={"command_name": "motion"}),
        "body_ori": ObservationTermCfg(func=tracking_mdp.robot_body_ori_b, params={"command_name": "motion"}),
    }
    observations = {
        "actor": ObservationGroupCfg(terms=actor_terms, concatenate_terms=True, enable_corruption=not play),
        "critic": ObservationGroupCfg(terms=critic_terms, concatenate_terms=True, enable_corruption=False),
    }
    actions = {"joint_pos": JointPositionActionCfg(entity_name="robot", actuator_names=(".*",),
                                                   scale=action_scale, use_default_offset=True)}
    commands = {"motion": MotionLibraryCommandCfg(
        motion_file=motion_file,
        clip_names=clip_names,
        resampling_time_range=(1.0e9, 1.0e9),
        pose_range={} if play else {
            "x": (-0.05 * LENGTH_SCALE, 0.05 * LENGTH_SCALE), "y": (-0.05 * LENGTH_SCALE, 0.05 * LENGTH_SCALE),
            "z": (-0.01 * LENGTH_SCALE, 0.01 * LENGTH_SCALE),
            "roll": (-0.1, 0.1), "pitch": (-0.1, 0.1), "yaw": (-0.2, 0.2)},
        velocity_range={} if play else PUSH_VELOCITY,
        joint_position_range=(0.0, 0.0) if play else (-0.1, 0.1),
        sampling_mode="start" if play else "adaptive",
    )}
    events = {
        "base_com": EventTermCfg(mode="startup", func=dr.body_com_offset, params={
            "asset_cfg": SceneEntityCfg("robot", body_names=(ROOT_BODY,)), "operation": "add",
            "ranges": {0: (-0.025 * LENGTH_SCALE, 0.025 * LENGTH_SCALE),
                       1: (-0.05 * LENGTH_SCALE, 0.05 * LENGTH_SCALE),
                       2: (-0.05 * LENGTH_SCALE, 0.05 * LENGTH_SCALE)}}),
        "encoder_bias": EventTermCfg(mode="startup", func=dr.encoder_bias, params={
            "asset_cfg": SceneEntityCfg("robot"), "bias_range": (-0.01, 0.01)}),
        "foot_friction": EventTermCfg(mode="startup", func=dr.geom_friction, params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=robot_module.FOOT_GEOMS), "operation": "abs",
            "ranges": (0.3, 1.2), "shared_random": True}),
    }
    if not play:
        events["push_robot"] = EventTermCfg(func=env_mdp.push_by_setting_velocity, mode="interval",
                                            interval_range_s=(1.0, 3.0), params={"velocity_range": PUSH_VELOCITY})
    rewards = {
        "motion_global_root_pos": RewardTermCfg(func=tracking_mdp.motion_global_anchor_position_error_exp, weight=0.5,
                                                params={"command_name": "motion", "std": 0.3 * LENGTH_SCALE}),
        "motion_global_root_ori": RewardTermCfg(func=tracking_mdp.motion_global_anchor_orientation_error_exp,
                                                weight=0.5, params={"command_name": "motion", "std": 0.4}),
        "motion_body_pos": RewardTermCfg(func=tracking_mdp.motion_relative_body_position_error_exp, weight=1.0,
                                         params={"command_name": "motion", "std": 0.3 * LENGTH_SCALE}),
        "motion_body_ori": RewardTermCfg(func=tracking_mdp.motion_relative_body_orientation_error_exp, weight=1.0,
                                         params={"command_name": "motion", "std": 0.4}),
        "motion_body_lin_vel": RewardTermCfg(func=tracking_mdp.motion_global_body_linear_velocity_error_exp,
                                             weight=1.0, params={"command_name": "motion", "std": 1.0 * SPEED_SCALE}),
        "motion_body_ang_vel": RewardTermCfg(func=tracking_mdp.motion_global_body_angular_velocity_error_exp,
                                             weight=1.0, params={"command_name": "motion", "std": 3.14}),
        "action_rate_l2": RewardTermCfg(func=env_mdp.action_rate_l2, weight=-0.1),
        "joint_limit": RewardTermCfg(func=env_mdp.joint_pos_limits, weight=-10.0,
                                     params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))}),
        "self_collisions": RewardTermCfg(func=tracking_mdp.self_collision_cost, weight=-10.0, params={
            "sensor_name": "self_collision", "force_threshold": 10.0 * MASS_SCALE}),
    }
    terminations = {
        "time_out": TerminationTermCfg(func=env_mdp.time_out, time_out=True),
        "motion_end": TerminationTermCfg(func=motion_end, time_out=True, params={"command_name": "motion"}),
        "anchor_pos": TerminationTermCfg(func=tracking_mdp.bad_anchor_pos_z_only, params={
            "command_name": "motion", "threshold": 0.25 * LENGTH_SCALE}),
        "anchor_ori": TerminationTermCfg(func=tracking_mdp.bad_anchor_ori, params={
            "asset_cfg": SceneEntityCfg("robot"), "command_name": "motion", "threshold": 0.8}),
        "end_body_pos": TerminationTermCfg(func=tracking_mdp.bad_motion_body_pos_z_only, params={
            "command_name": "motion", "threshold": 0.25 * LENGTH_SCALE, "body_names": END_BODIES}),
    }
    self_collision = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern=ROOT_BODY, entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern=ROOT_BODY, entity="robot"),
        fields=("found", "force"), reduce="none", num_slots=1, history_length=CONTROL_DECIMATION)

    def ground_like_b(spec: mujoco.MjSpec) -> None:
        robot.apply_ground_contact(spec.geom("terrain"))

    # Recorded only: the thermal limit does not end an episode or enter the reward.
    metrics = {
        "thermal_peak": MetricsTermCfg(func=thermal_peak, reduce="max"),
        "thermal_over_fraction": MetricsTermCfg(func=thermal_over_fraction),
        "torque_saturated_fraction": MetricsTermCfg(func=torque_saturated_fraction, per_substep=True),
    }

    return ManagerBasedRlEnvCfg(
        metrics=metrics,
        scene=SceneCfg(terrain=TerrainEntityCfg(terrain_type="plane"), num_envs=num_envs,
                       entities={"robot": robot_module.robot_entity_cfg(robot.mjcf, stiffness, damping)},
                       sensors=(self_collision,), spec_fn=ground_like_b),
        observations=observations,
        actions=actions,
        commands=commands,
        events=events,
        rewards=rewards,
        terminations=terminations,
        viewer=ViewerConfig(origin_type=ViewerConfig.OriginType.ASSET_BODY, entity_name="robot",
                            body_name=ANCHOR_BODY, distance=0.9, fovy=55.0, elevation=-10.0, azimuth=120.0),
        sim=SimulationCfg(
            nconmax=48,
            njmax=320,
            mujoco=Rk4MujocoCfg(timestep=0.002, gravity=(0.0, 0.0, -9.80665)),
        ),
        decimation=CONTROL_DECIMATION,
        episode_length_s=int(1e9) if play else 10.0,
    )


def make_rl_cfg(max_iterations: int = 30_000, run_name: str = "") -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True,
                            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0,
                                              "std_type": "scalar"}),
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2,
                                       entropy_coef=0.005, num_learning_epochs=5, num_mini_batches=4,
                                       learning_rate=1.0e-3, schedule="adaptive", gamma=0.99, lam=0.95,
                                       desired_kl=0.01, max_grad_norm=1.0),
        experiment_name=EXPERIMENT,
        run_name=run_name,
        logger="tensorboard",
        upload_model=False,
        save_interval=500,
        num_steps_per_env=24,
        max_iterations=max_iterations,
    )
