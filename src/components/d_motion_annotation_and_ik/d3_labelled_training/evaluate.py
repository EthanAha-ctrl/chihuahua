"""Evaluate a tracking policy on every clip of a library, once each from its first frame.

    uv run python -m src.components.d_motion_annotation_and_ik.d3_labelled_training.evaluate \\
        artifacts/d3/runs/d3_tracking/<run> --dataset dogml

For a student run (artifacts/d3/runs/d3_student/<run>), the prior drives the robot under each
fixed prompt of EVALUATION_PROMPTS in turn. Without observation noise, pushes or start-state noise. A clip succeeds when the episode reaches
its last frame without a failure termination. Writes eval_<dataset>_<checkpoint>.csv (one row per
clip) and .json (the summary) into the run directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from . import robot as robot_module
from . import tracking
from .motions import library_path
from .train import SETTINGS_FILE, D3Runner, scale_arg


def _evaluation_prompts():
    from .masked_mimic import CONDITIONABLE_BODIES, FixedPrompt

    feet = tuple(f"{leg}_toe_body" for leg in robot_module.LEGS)
    return {
        "all": FixedPrompt(CONDITIONABLE_BODIES, rotation=True),
        "trunk": FixedPrompt((tracking.ANCHOR_BODY, robot_module.FRONT_BODY), rotation=True),
        "feet": FixedPrompt(feet),
        "head": FixedPrompt((robot_module.HEAD_BODY,)),
    }


EVALUATION_PROMPTS = _evaluation_prompts()


def latest_checkpoint(run: Path) -> Path:
    checkpoints = sorted(run.glob("model_*.pt"), key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))
    if not checkpoints:
        raise FileNotFoundError(f"no model_*.pt in {run}")
    return checkpoints[-1]


def run_settings(run: Path, gains: str | None, action_scale: float | str | None) -> dict:
    path = run / SETTINGS_FILE
    settings = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for key, value in (("gains", gains), ("action_scale", action_scale)):
        if value is None:
            if key not in settings:
                raise ValueError(f"{run} has no {SETTINGS_FILE}; pass --{key.replace('_', '-')}")
        elif key in settings and settings[key] != value:
            raise ValueError(f"--{key.replace('_', '-')} {value} differs from the run's {settings[key]}")
        else:
            settings[key] = value
    return settings


def evaluate(run: Path, checkpoint: Path, dataset: str, clips: tuple[str, ...], settings: dict,
             num_envs: int, device: str = "cuda:0", student: Path | None = None,
             prompt: str | None = None) -> tuple[list[dict], dict]:
    """The teacher at `checkpoint`; or, with `student`, that student checkpoint with a fixed prompt."""
    from . import masked_mimic

    if student is None:
        env_cfg = tracking.make_env_cfg(library_path(dataset), clips, settings["gains"], settings["action_scale"],
                                        num_envs, play=True)
    else:
        env_cfg = masked_mimic.make_env_cfg(library_path(dataset), clips, settings["gains"],
                                            settings["action_scale"], num_envs, play=True,
                                            fixed=EVALUATION_PROMPTS[prompt])
    env_cfg.commands["motion"].sampling_mode = "sequential"
    rl_cfg = tracking.make_rl_cfg()
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    command = env.command_manager.get_term("motion")
    clip_count = len(command.clip_names)
    if num_envs > clip_count:
        env.close()
        raise ValueError(f"{num_envs} environments for {clip_count} clips; use at most one per clip")
    wrapped = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    if student is None:
        runner = D3Runner(wrapped, asdict(rl_cfg), device=device)
        runner.load(str(checkpoint), map_location=device)
        policy = runner.get_inference_policy(device=device)
    else:
        state = torch.load(student, map_location=device)
        dims = state["dims"]
        model = masked_mimic.MaskedMimicStudent(dims["student"], dims["privileged"], dims["prompt"],
                                                dims["action"]).to(device)
        model.load_state_dict(state["student"])
        model.eval()

        def policy(observation):
            return model.act(observation["student"], observation["prompt"])
    actuators = robot_module.drive_actuators(env.scene["robot"])
    end_index = [command.cfg.body_names.index(name) for name in tracking.END_BODIES]
    joints = command.labelled_joints

    keys = ("r_mpkpe", "mpkpe", "end_error", "joint_error", "saturated")
    sums = {key: torch.zeros(num_envs, device=device) for key in keys}
    steps = torch.zeros(num_envs, device=device)
    thermal_peak = torch.zeros(num_envs, device=device)
    rows: list[dict | None] = [None] * clip_count
    obs = wrapped.get_observations()
    while any(row is None for row in rows):
        reference = (command.body_pos_relative_w.clone(), command.body_pos_w.clone(), command.joint_pos.clone())
        assignment = command.assignment.clone()
        clip_ids = command.clip_ids.clone()
        time_steps = command.time_steps.clone()
        with torch.no_grad():
            obs, _, dones, _ = wrapped.step(policy(obs))
        dones = dones.bool()
        live = ~dones
        robot_pos = command.robot_body_pos_w
        values = {
            "r_mpkpe": torch.norm(reference[0] - robot_pos, dim=-1).mean(-1),
            "mpkpe": torch.norm(reference[1] - robot_pos, dim=-1).mean(-1),
            "end_error": torch.norm(reference[0][:, end_index] - robot_pos[:, end_index], dim=-1).mean(-1),
            "joint_error": torch.norm(reference[2][:, joints] - command.robot_joint_pos[:, joints], dim=-1),
            "saturated": torch.cat([a.saturated for a in actuators], -1).float().mean(-1),
        }
        for key in keys:
            sums[key] += torch.where(live, values[key], 0.0)
        steps += live.float()
        thermal_peak = torch.maximum(thermal_peak, torch.where(live, torch.cat([a.theta for a in actuators], -1)
                                                                .max(-1).values, 0.0))
        if dones.any():
            terminated = env.termination_manager.terminated
            for env_id in dones.nonzero().flatten().tolist():
                index = int(assignment[env_id])
                if index < clip_count and rows[index] is None:
                    clip = int(clip_ids[env_id])
                    count = max(float(steps[env_id]), 1.0)
                    length = int(command.clip_length[clip])
                    rows[index] = {
                        "clip": command.clip_names[clip],
                        "frames": length,
                        "success": int(not bool(terminated[env_id])),
                        "completed": round((int(time_steps[env_id]) + 1) / length, 4),
                        **{key: round(float(sums[key][env_id]) / count, 5) for key in keys},
                        "thermal_peak": round(float(thermal_peak[env_id]), 4),
                    }
                for key in keys:
                    sums[key][env_id] = 0.0
                steps[env_id] = 0.0
                thermal_peak[env_id] = 0.0
    env.close()
    done_rows = [row for row in rows if row is not None]
    frames = np.array([row["frames"] for row in done_rows], dtype=float)
    success = np.array([row["success"] for row in done_rows], dtype=float)
    summary = {
        "checkpoint": str(checkpoint),
        "dataset": dataset,
        "clips": len(done_rows),
        "success_rate": float(success.mean()),
        "success_rate_frame_weighted": float((success * frames).sum() / frames.sum()),
        "completed_frame_weighted": float(sum(row["completed"] * row["frames"] for row in done_rows) / frames.sum()),
        **{f"{key}_mean": float(np.mean([row[key] for row in done_rows])) for key in keys},
        "thermal_peak_max": float(max(row["thermal_peak"] for row in done_rows)),
        "thermal_over_clips": int(sum(row["thermal_peak"] > 1.0 for row in done_rows)),
        "settings": settings,
    }
    return done_rows, summary


def latest_student(run: Path) -> Path:
    checkpoints = sorted(run.glob("student_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    if not checkpoints:
        raise FileNotFoundError(f"no student_*.pt in {run}")
    return checkpoints[-1]


def write_results(stem: Path, rows: list[dict], summary: dict) -> None:
    with open(stem.with_suffix(".csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stem.with_suffix(".json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for key, value in summary.items():
        if key != "settings":
            print(f"{key}: {value}")


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path, help="Teacher run under artifacts/d3/runs/d3_tracking, or student run "
                                               "under artifacts/d3/runs/d3_student.")
    parser.add_argument("--checkpoint", type=Path, help="Default: the run's latest checkpoint.")
    parser.add_argument("--dataset", help="Default: the dataset the run was trained on.")
    parser.add_argument("--clip", action="append", default=[], help="Evaluate this clip only; repeatable.")
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--prompt", action="append", choices=sorted(EVALUATION_PROMPTS),
                        help="Student runs: the fixed prompt; repeatable. Default: all of them.")
    parser.add_argument("--gains", choices=("hold", "natural"), help="Only for runs without d3_settings.json.")
    parser.add_argument("--action-scale", type=scale_arg, help="Only for runs without d3_settings.json.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    student_file = args.run / "d3_student.json"
    if student_file.exists():
        settings = json.loads(student_file.read_text(encoding="utf-8"))
        checkpoint = args.checkpoint or latest_student(args.run)
    else:
        settings = run_settings(args.run, args.gains, args.action_scale)
        checkpoint = args.checkpoint or latest_checkpoint(args.run)
    dataset = args.dataset or settings.get("dataset")
    if dataset is None:
        raise ValueError("pass --dataset")
    if args.clip:
        clips = tuple(args.clip)
    else:
        clips = () if args.dataset else tuple(settings.get("clips", ()))
    clip_count = len(clips) if clips else len(np.load(library_path(dataset))["clip_length"])
    num_envs = min(args.num_envs, clip_count)
    if not student_file.exists():
        rows, summary = evaluate(args.run, checkpoint, dataset, clips, settings, num_envs)
        write_results(args.run / f"eval_{dataset}_{checkpoint.stem}", rows, summary)
        return 0
    for prompt in args.prompt or sorted(EVALUATION_PROMPTS):
        print(f"prompt: {prompt}")
        rows, summary = evaluate(args.run, checkpoint, dataset, clips, settings, num_envs, student=checkpoint,
                                 prompt=prompt)
        summary["prompt"] = prompt
        write_results(args.run / f"eval_{dataset}_{checkpoint.stem}_{prompt}", rows, summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
