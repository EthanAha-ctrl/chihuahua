"""MaskedMimic student: a policy conditioned on partial body targets, distilled from the teacher.

After Tessler et al. (2024) and its implementation in ProtoMotions v3.3
(`agents/supervised/masked_mimic_model.py`, `envs/control/masked_mimic_control.py`,
`examples/experiments/masked_mimic/transformer.py`):

* The prompt holds up to five future target frames. Each frame gives, for some of the
  conditionable bodies, a position and an orientation relative to the robot, and how far ahead it
  lies. Which bodies, which frames and how far apart are drawn per episode from three profiles,
  dense, intermediate and sparse, with ProtoMotions' weights (0.2, 0.6, 0.2), gap range 0.1 to 2 s
  and frame visibility 0.8.
* The prior reads proprioception and the prompt (a transformer over one state token and one token
  per visible target frame) and gives a Gaussian over a 64-dimensional latent. The encoder also
  reads the teacher's full future reference and gives a residual: the posterior mean is the
  prior's plus the encoder's. The decoder maps proprioception and a latent to joint targets.
* Training is online and supervised (DAgger): the student's posterior action drives the
  simulation, the frozen teacher labels every state, and the loss is the squared action error of
  the posterior plus a KL term between posterior and prior, whose weight rises from 1e-4 to 1e-2.
  At deployment the prior alone gives the latent.

Two departures, both forced by this robot: the conditionable bodies are the trunk, the front
trunk, the head and the four feet (the parts a high-level goal or the controller addresses); the
decoder is the 4 × 128 MLP that the top-level README fixes for the controller (decision #21).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import cast

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs import mdp as env_mdp
from mjlab.managers import CommandTerm, CommandTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply_inverse,
    quat_inv,
    quat_mul,
    yaw_quat,
)
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from rsl_rl.modules import EmpiricalNormalization
from torch import nn

from . import robot as robot_module
from . import tracking

CONDITIONABLE_BODIES = (tracking.ANCHOR_BODY, robot_module.FRONT_BODY, robot_module.HEAD_BODY,
                        *(f"{leg}_toe_body" for leg in robot_module.LEGS))
TARGET_FRAMES = 5
HISTORY_STEPS = 5
LATENT_DIM = 64
PROFILE_WEIGHTS = (0.2, 0.6, 0.2)  # dense, intermediate, sparse
PROFILE_GAP_BANDS = ((0.0, 0.25), (0.25, 0.65), (0.65, 1.0))  # fractions of the gap range
GAP_RANGE_S = (0.1, 2.0)
VISIBLE_FRAME_PROBABILITY = 0.8
ROTATION_PROBABILITY = 0.5
TARGET_FEATURES = 3 + 6  # position, two columns of the rotation matrix
BODY_FEATURES = TARGET_FEATURES + 2  # and the translation and rotation masks
FRAME_FEATURES = len(CONDITIONABLE_BODIES) * BODY_FEATURES + 2  # and the time ahead and visibility


@dataclass(frozen=True)
class FixedPrompt:
    """A prompt held for evaluation: these bodies, every frame visible, these offsets."""

    bodies: tuple[str, ...]
    rotation: bool = False
    offsets_s: tuple[float, ...] = (0.1, 0.2, 0.4, 0.8, 1.6)


class MaskedPromptCommand(CommandTerm):
    """The partial targets the student is asked to reach, drawn from the clip being tracked."""

    cfg: "MaskedPromptCommandCfg"
    _env: ManagerBasedRlEnv

    def __init__(self, cfg: "MaskedPromptCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        # The motion command is built in the same manager, before this term; the manager is
        # reachable from the environment only once all terms are built.
        motion_cfg = env.cfg.commands[cfg.motion_command]
        if not isinstance(motion_cfg, tracking.MotionLibraryCommandCfg):
            raise ValueError(f"command {cfg.motion_command!r} is not a motion library command")
        names = list(motion_cfg.body_names)
        missing = [b for b in CONDITIONABLE_BODIES if b not in names]
        if missing:
            raise ValueError(f"conditionable bodies not tracked by the motion command: {missing}")
        self.body_index = torch.tensor([names.index(b) for b in CONDITIONABLE_BODIES], device=self.device)
        self._motion: tracking.MotionLibraryCommand | None = None
        n, k, b = self.num_envs, TARGET_FRAMES, len(CONDITIONABLE_BODIES)
        self.offset_steps = torch.ones(n, k, dtype=torch.long, device=self.device)
        self.frame_visible = torch.ones(n, k, dtype=torch.bool, device=self.device)
        self.translation_mask = torch.ones(n, b, dtype=torch.bool, device=self.device)
        self.rotation_mask = torch.ones(n, b, dtype=torch.bool, device=self.device)
        self.prompt = torch.zeros(n, k * FRAME_FEATURES, device=self.device)
        self.metrics["visible_bodies"] = torch.zeros(n, device=self.device)

    @property
    def motion(self) -> tracking.MotionLibraryCommand:
        if self._motion is None:
            self._motion = cast(tracking.MotionLibraryCommand,
                                self._env.command_manager.get_term(self.cfg.motion_command))
        return self._motion

    @property
    def command(self) -> torch.Tensor:
        return self.prompt

    def _update_metrics(self) -> None:
        self.metrics["visible_bodies"] = (self.translation_mask | self.rotation_mask).float().sum(-1)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        count, k, b = len(env_ids), TARGET_FRAMES, len(CONDITIONABLE_BODIES)
        step_dt = self._env.step_dt
        fixed = self.cfg.fixed
        if fixed is not None:
            visible = torch.tensor([name in fixed.bodies for name in CONDITIONABLE_BODIES], device=self.device)
            self.translation_mask[env_ids] = visible
            self.rotation_mask[env_ids] = visible & fixed.rotation
            self.frame_visible[env_ids] = True
            offsets = torch.tensor(fixed.offsets_s, device=self.device)
            self.offset_steps[env_ids] = torch.clamp(torch.round(offsets / step_dt).long(), min=1)
            return
        profiles = torch.multinomial(torch.tensor(PROFILE_WEIGHTS, device=self.device), count, replacement=True)
        bands = torch.tensor(PROFILE_GAP_BANDS, device=self.device)[profiles]
        fraction = bands[:, :1] + (bands[:, 1:] - bands[:, :1]) * torch.rand(count, k, device=self.device)
        gaps = GAP_RANGE_S[0] + (GAP_RANGE_S[1] - GAP_RANGE_S[0]) * fraction
        self.offset_steps[env_ids] = torch.clamp(torch.round(torch.cumsum(gaps, -1) / step_dt).long(), min=1)

        dense, sparse = profiles == 0, profiles == 2
        # Intermediate: each body is kept with a probability drawn per episode, so prompts range
        # from one body to all of them. Sparse: one or two bodies. Dense: all bodies.
        keep = torch.rand(count, 1, device=self.device)
        bodies = torch.rand(count, b, device=self.device) < keep
        sparse_count = torch.randint(1, 3, (count, 1), device=self.device)
        ranks = torch.rand(count, b, device=self.device).argsort(-1).argsort(-1)
        bodies = torch.where(sparse[:, None], ranks < sparse_count, bodies)
        bodies[dense] = True
        rotation = bodies & (torch.rand(count, b, device=self.device) < ROTATION_PROBABILITY)
        rotation[dense] = True
        self.translation_mask[env_ids] = bodies
        self.rotation_mask[env_ids] = rotation
        frames = torch.rand(count, k, device=self.device) < VISIBLE_FRAME_PROBABILITY
        frames[dense] = True
        self.frame_visible[env_ids] = frames

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        motion = self.motion
        n, k, b = self.num_envs, TARGET_FRAMES, len(CONDITIONABLE_BODIES)
        # Targets are where the reference bodies will be, seen from the robot's anchor now: offset
        # in the ground plane and turned into its heading, heights above the ground. As in
        # MaskedMimic, drift from the reference shows in the prompt and is to be corrected.
        heading = yaw_quat(motion.robot_anchor_quat_w)[:, None, :].expand(-1, b, -1)
        robot_anchor = motion.robot_anchor_pos_w
        origins = self._env.scene.env_origins[:, None, :]
        features = []
        for j in range(k):
            frame = motion.future_frame(self.offset_steps[:, j])  # per-env offsets
            pos = motion.motion_body_pos_w[frame][:, self.body_index] + origins  # (n, b, 3)
            quat = motion.motion_body_quat_w[frame][:, self.body_index]
            relative = pos - robot_anchor[:, None, :]
            relative[..., 2] = pos[..., 2] - origins[..., 2]
            local_pos = quat_apply_inverse(heading, relative)
            local_rot = quat_mul(quat_inv(heading), quat)
            rot6 = matrix_from_quat(local_rot)[..., :2].reshape(n, b, 6)
            visible = self.frame_visible[:, j, None]
            t_mask = self.translation_mask & visible
            r_mask = self.rotation_mask & visible
            body = torch.cat([local_pos * t_mask[..., None], rot6 * r_mask[..., None],
                              t_mask[..., None].float(), r_mask[..., None].float()], dim=-1)
            features.append(torch.cat([body.reshape(n, -1),
                                       (self.offset_steps[:, j:j + 1] * self._env.step_dt),
                                       self.frame_visible[:, j:j + 1].float()], dim=-1))
        self.prompt = torch.cat(features, dim=-1)


@dataclass(kw_only=True)
class MaskedPromptCommandCfg(CommandTermCfg):
    motion_command: str = "motion"
    fixed: FixedPrompt | None = None
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

    def build(self, env: ManagerBasedRlEnv) -> MaskedPromptCommand:
        return MaskedPromptCommand(self, env)


def make_env_cfg(motion_file, clip_names: tuple[str, ...], gains: str, action_scale, num_envs: int,
                 play: bool = False, fixed: FixedPrompt | None = None) -> ManagerBasedRlEnvCfg:
    """The teacher's environment with the student's observations and the prompt added."""
    cfg = tracking.make_env_cfg(motion_file, clip_names, gains, action_scale, num_envs, play=play)
    cfg.commands["prompt"] = MaskedPromptCommandCfg(fixed=fixed)
    noise = not play
    cfg.observations["student"] = ObservationGroupCfg(
        terms={
            "base_ang_vel": ObservationTermCfg(func=env_mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"},
                                               noise=Unoise(n_min=-0.2, n_max=0.2)),
            "projected_gravity": ObservationTermCfg(func=env_mdp.projected_gravity,
                                                    noise=Unoise(n_min=-0.05, n_max=0.05)),
            "joint_pos": ObservationTermCfg(func=env_mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01),
                                            params={"biased": True}),
            "joint_vel": ObservationTermCfg(func=env_mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5)),
            "actions": ObservationTermCfg(func=env_mdp.last_action),
        },
        concatenate_terms=True, enable_corruption=noise, history_length=HISTORY_STEPS, flatten_history_dim=True)
    cfg.observations["prompt"] = ObservationGroupCfg(
        terms={"prompt": ObservationTermCfg(func=env_mdp.generated_commands, params={"command_name": "prompt"})},
        concatenate_terms=True, enable_corruption=False)
    cfg.observations["privileged"] = ObservationGroupCfg(
        terms={name: ObservationTermCfg(func=term.func, params=term.params)
               for name, term in cfg.observations["critic"].terms.items()},
        concatenate_terms=True, enable_corruption=False)
    return cfg


def _mlp(sizes: list[int], activation=nn.ELU, last_activation: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_activation:
            layers.append(activation())
    return nn.Sequential(*layers)


class MaskedMimicStudent(nn.Module):
    def __init__(self, student_dim: int, privileged_dim: int, prompt_dim: int, action_dim: int,
                 token: int = 256, layers: int = 4, heads: int = 4):
        super().__init__()
        if prompt_dim != TARGET_FRAMES * FRAME_FEATURES:
            raise ValueError(f"prompt has {prompt_dim} features, expected {TARGET_FRAMES * FRAME_FEATURES}")
        self.student_dim, self.privileged_dim, self.action_dim = student_dim, privileged_dim, action_dim
        self.current_dim = student_dim // HISTORY_STEPS
        self.student_norm = EmpiricalNormalization(student_dim)
        self.privileged_norm = EmpiricalNormalization(privileged_dim)
        # Prior.
        self.state_token = _mlp([student_dim, token, token])
        self.target_token = _mlp([FRAME_FEATURES, token, token])
        block = nn.TransformerEncoderLayer(token, heads, dim_feedforward=4 * token, dropout=0.0, batch_first=True)
        self.transformer = nn.TransformerEncoder(block, layers)
        self.prior_head = _mlp([token, 256, 128, 2 * LATENT_DIM])
        # Encoder.
        self.encoder = _mlp([student_dim + privileged_dim + prompt_dim, 512, 512, 512, 2 * LATENT_DIM])
        # Decoder: the controller of decision #21.
        self.decoder = _mlp([self.current_dim + LATENT_DIM, 128, 128, 128, 128, action_dim])

    def update_normalization(self, student: torch.Tensor, privileged: torch.Tensor) -> None:
        self.student_norm.update(student)
        self.privileged_norm.update(privileged)

    def prior(self, student: torch.Tensor, prompt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        frames = prompt.view(prompt.shape[0], TARGET_FRAMES, FRAME_FEATURES)
        tokens = torch.cat([self.state_token(student)[:, None], self.target_token(frames)], dim=1)
        hidden = torch.cat([torch.zeros_like(frames[:, :1, -1], dtype=torch.bool), frames[..., -1] < 0.5], dim=1)
        out = self.transformer(tokens, src_key_padding_mask=hidden)[:, 0]
        mu, logvar = self.prior_head(out).chunk(2, dim=-1)
        return mu, logvar.clamp(-10.0, 4.0)

    def decode(self, student: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        current = student[:, -self.current_dim:] if HISTORY_STEPS > 1 else student
        return self.decoder(torch.cat([current, latent], dim=-1))

    def forward(self, student_raw: torch.Tensor, privileged_raw: torch.Tensor | None, prompt: torch.Tensor,
                noise: torch.Tensor) -> dict[str, torch.Tensor]:
        student = self.student_norm(student_raw)
        prior_mu, prior_logvar = self.prior(student, prompt)
        out = {"prior_mu": prior_mu, "prior_logvar": prior_logvar,
               "action": self.decode(student, prior_mu + torch.exp(0.5 * prior_logvar) * noise)}
        if privileged_raw is not None:
            privileged = self.privileged_norm(privileged_raw)
            enc_mu, enc_logvar = self.encoder(torch.cat([student, privileged, prompt], -1)).chunk(2, dim=-1)
            enc_logvar = enc_logvar.clamp(-10.0, 4.0)
            post_mu = prior_mu + enc_mu
            out.update(post_mu=post_mu, post_logvar=enc_logvar,
                       privileged_action=self.decode(student, post_mu + torch.exp(0.5 * enc_logvar) * noise))
        return out

    def act(self, student_raw: torch.Tensor, prompt: torch.Tensor) -> torch.Tensor:
        """Deployment: the prior's mean, no noise."""
        student = self.student_norm(student_raw)
        mu, _ = self.prior(student, prompt)
        return self.decode(student, mu)


def kl_divergence(post_mu, post_logvar, prior_mu, prior_logvar) -> torch.Tensor:
    """KL(posterior ‖ prior) of diagonal Gaussians, summed over the latent."""
    return 0.5 * torch.sum(prior_logvar - post_logvar
                           + (torch.exp(post_logvar) + torch.square(post_mu - prior_mu)) / torch.exp(prior_logvar)
                           - 1.0, dim=-1)


@dataclass
class KlSchedule:
    """Linear rise of the KL weight between two iterations (ProtoMotions' MaskedMimic example)."""

    start: float = 1.0e-4
    end: float = 1.0e-2
    start_iteration: int = 500
    end_iteration: int = 2000

    def __call__(self, iteration: int) -> float:
        if iteration <= self.start_iteration:
            return self.start
        if iteration >= self.end_iteration:
            return self.end
        fraction = (iteration - self.start_iteration) / (self.end_iteration - self.start_iteration)
        return self.start + fraction * (self.end - self.start)
