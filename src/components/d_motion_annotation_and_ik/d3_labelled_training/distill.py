"""Distil the tracking teacher into the MaskedMimic student, online.

    uv run python -m src.components.d_motion_annotation_and_ik.d3_labelled_training.distill \\
        artifacts/d3/runs/d3_tracking/<teacher run> --iterations 6000 --run-name dogml

The environment, gains and action scale are the teacher's (its d3_settings.json). Runs are
written under artifacts/d3/runs/d3_student/<date>_<run name>/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Iterable

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from torch.utils.tensorboard import SummaryWriter

from . import masked_mimic, tracking
from .evaluate import latest_checkpoint, run_settings
from .motions import library_path
from .train import D3Runner

REPO_ROOT = Path(__file__).resolve().parents[4]
RUNS_DIR = REPO_ROOT / "artifacts/d3/runs/d3_student"


def load_teacher(run: Path, wrapped: RslRlVecEnvWrapper, device: str, checkpoint: Path | None = None):
    rl_cfg = tracking.make_rl_cfg()
    runner = D3Runner(wrapped, asdict(rl_cfg), device=device)
    runner.load(str(checkpoint or latest_checkpoint(run)), map_location=device)
    return runner.get_inference_policy(device=device)


def build(teacher_run: Path, num_envs: int, device: str, play: bool = False, clips: tuple[str, ...] | None = None,
          fixed: masked_mimic.FixedPrompt | None = None, dataset: str | None = None):
    settings = run_settings(teacher_run, None, None)
    dataset = dataset or settings["dataset"]
    clips = tuple(settings.get("clips", ())) if clips is None else clips
    cfg = masked_mimic.make_env_cfg(library_path(dataset), clips, settings["gains"], settings["action_scale"],
                                    num_envs, play=play, fixed=fixed)
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=tracking.make_rl_cfg().clip_actions)
    return settings, env, wrapped


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("teacher", type=Path, help="Teacher run directory.")
    parser.add_argument("--teacher-checkpoint", type=Path)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--steps-per-iteration", type=int, default=24)
    parser.add_argument("--iterations", type=int, default=6000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--minibatches", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--run-name", default="")
    parser.add_argument("--resume", type=Path, help="Student checkpoint to continue from.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(list(argv) if argv is not None else None)

    torch.manual_seed(args.seed)
    device = "cuda:0"
    settings, env, wrapped = build(args.teacher, args.num_envs, device)
    teacher = load_teacher(args.teacher, wrapped, device, args.teacher_checkpoint)
    obs = wrapped.get_observations()
    student = masked_mimic.MaskedMimicStudent(obs["student"].shape[-1], obs["privileged"].shape[-1],
                                              obs["prompt"].shape[-1], env.action_manager.total_action_dim).to(device)
    optimizer = torch.optim.Adam(student.parameters(), lr=args.learning_rate)
    first_iteration = 0
    if args.resume is not None:
        state = torch.load(args.resume, map_location=device)
        student.load_state_dict(state["student"])
        optimizer.load_state_dict(state["optimizer"])
        first_iteration = state["iteration"] + 1
    kl_weight = masked_mimic.KlSchedule()

    log_dir = RUNS_DIR / (datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{args.run_name}" if args.run_name else ""))
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "d3_student.json").write_text(json.dumps({
        "teacher": str(args.teacher.resolve()), **settings, **{k: str(v) for k, v in vars(args).items()},
    }, indent=1), encoding="utf-8")
    writer = SummaryWriter(str(log_dir))

    n, steps = args.num_envs, args.steps_per_iteration
    noise = torch.randn(n, masked_mimic.LATENT_DIM, device=device)
    buffers = {key: torch.zeros(steps, n, obs[key].shape[-1], device=device) for key in ("student", "privileged", "prompt")}
    buffers["teacher_action"] = torch.zeros(steps, n, env.action_manager.total_action_dim, device=device)
    buffers["noise"] = torch.zeros(steps, n, masked_mimic.LATENT_DIM, device=device)
    episode_length = torch.zeros(n, device=device)
    finished_lengths: list[float] = []
    for iteration in range(first_iteration, first_iteration + args.iterations):
        start = time.time()
        student.eval()
        log_sums: dict[str, float] = {}
        with torch.no_grad():
            for t in range(steps):
                for key in ("student", "privileged", "prompt"):
                    buffers[key][t] = obs[key]
                buffers["noise"][t] = noise
                buffers["teacher_action"][t] = teacher(obs)
                student.update_normalization(obs["student"], obs["privileged"])
                out = student(obs["student"], obs["privileged"], obs["prompt"], noise)
                obs, _, dones, extras = wrapped.step(out["privileged_action"])
                episode_length += 1
                done = dones.bool()
                if done.any():
                    finished_lengths.extend(episode_length[done].tolist())
                    episode_length[done] = 0
                    noise[done] = torch.randn(int(done.sum()), masked_mimic.LATENT_DIM, device=device)
                for key, value in extras.get("log", {}).items():
                    if key.startswith(("Episode_Termination", "Metrics")):
                        log_sums[key] = log_sums.get(key, 0.0) + float(value) / steps
        collect_time = time.time() - start

        student.train()
        flat = {key: value.reshape(steps * n, -1) for key, value in buffers.items()}
        batch = steps * n // args.minibatches
        weight = kl_weight(iteration)
        totals = {"action": 0.0, "kl": 0.0, "prior_action": 0.0}
        updates = 0
        for _ in range(args.epochs):
            order = torch.randperm(steps * n, device=device)
            for m in range(args.minibatches):
                index = order[m * batch:(m + 1) * batch]
                out = student(flat["student"][index], flat["privileged"][index], flat["prompt"][index],
                              flat["noise"][index])
                target = flat["teacher_action"][index]
                action_loss = torch.mean(torch.square(out["privileged_action"] - target))
                kl = masked_mimic.kl_divergence(out["post_mu"], out["post_logvar"], out["prior_mu"],
                                                out["prior_logvar"]).mean()
                loss = action_loss + weight * kl
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 50.0)
                optimizer.step()
                with torch.no_grad():
                    totals["action"] += float(action_loss)
                    totals["kl"] += float(kl)
                    totals["prior_action"] += float(torch.mean(torch.square(out["action"] - target)))
                updates += 1
        for key, value in totals.items():
            writer.add_scalar(f"Loss/{key}", value / updates, iteration)
        writer.add_scalar("Loss/kl_weight", weight, iteration)
        for key, value in log_sums.items():
            writer.add_scalar(key, value, iteration)
        mean_length = sum(finished_lengths) / len(finished_lengths) if finished_lengths else float("nan")
        writer.add_scalar("Train/mean_episode_length", mean_length, iteration)
        finished_lengths = finished_lengths[-2 * n:]
        if iteration % 10 == 0:
            print(f"iteration {iteration}: action loss {totals['action'] / updates:.4f}, prior action loss "
                  f"{totals['prior_action'] / updates:.4f}, kl {totals['kl'] / updates:.2f} (weight {weight:.1e}), "
                  f"episode length {mean_length:.1f}, collect {collect_time:.1f} s, "
                  f"learn {time.time() - start - collect_time:.1f} s", flush=True)
        if (iteration + 1) % args.save_interval == 0 or iteration == first_iteration + args.iterations - 1:
            torch.save({"student": student.state_dict(), "optimizer": optimizer.state_dict(), "iteration": iteration,
                        "dims": {"student": obs["student"].shape[-1], "privileged": obs["privileged"].shape[-1],
                                 "prompt": obs["prompt"].shape[-1],
                                 "action": env.action_manager.total_action_dim}},
                       log_dir / f"student_{iteration}.pt")
    writer.close()
    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
