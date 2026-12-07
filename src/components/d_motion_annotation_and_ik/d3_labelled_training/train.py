"""Train the tracking teacher with mjlab's PPO runner.

    uv run python -m src.components.d_motion_annotation_and_ik.d3_labelled_training.train \\
        --dataset dogml --num-envs 4096 --iterations 20000 --run-name dogml

Runs are written under artifacts/d3/runs/d3_tracking/<date>_<run name>/; tensorboard reads them.
The settings that shape the environment are written to d3_settings.json in the run, where the
evaluation reads them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import ClassVar, Iterable

from mjlab.rl import MjlabOnPolicyRunner
from mjlab.scripts.train import TrainConfig, launch_training
from mjlab.tasks.registry import register_mjlab_task

from . import tracking
from .motions import library_path

REPO_ROOT = Path(__file__).resolve().parents[4]
RUNS_DIR = REPO_ROOT / "artifacts/d3/runs"
TASK = "Chihuahua-D3-Tracking"
SETTINGS_FILE = "d3_settings.json"


class D3Runner(MjlabOnPolicyRunner):
    """mjlab's runner, recording the d3 settings of the run next to its checkpoints."""

    settings: ClassVar[dict] = {}

    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        if log_dir is not None and self.settings:
            path = Path(log_dir) / SETTINGS_FILE
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.settings, indent=1), encoding="utf-8")


def scale_arg(text: str) -> float | str:
    return text if text == "quarter_stall" else float(text)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", default="dogml", help="Motion library: artifacts/d3/motions/<dataset>_50hz.npz.")
    parser.add_argument("--clip", action="append", default=[], help="Train on this clip only; repeatable.")
    parser.add_argument("--gains", choices=("hold", "natural"), default="hold")
    parser.add_argument("--action-scale", type=scale_arg, default="quarter_stall",
                        help="Radians per unit action, or 'quarter_stall'.")
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=20_000)
    parser.add_argument("--run-name", default="")
    parser.add_argument("--resume", type=Path, help="Run directory to continue from (its latest checkpoint).")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    motion_file = library_path(args.dataset)
    if not motion_file.exists():
        raise FileNotFoundError(f"{motion_file} does not exist; build it with motions.py --dataset {args.dataset}")
    env_cfg = tracking.make_env_cfg(motion_file, tuple(args.clip), args.gains, args.action_scale, args.num_envs)
    play_cfg = tracking.make_env_cfg(motion_file, tuple(args.clip), args.gains, args.action_scale, 1, play=True)
    rl_cfg = tracking.make_rl_cfg(args.iterations, args.run_name)
    rl_cfg.seed = args.seed
    if args.resume is not None:
        if not args.resume.is_dir():
            raise FileNotFoundError(f"{args.resume} is not a run directory")
        rl_cfg.resume = True
        rl_cfg.load_run = args.resume.name
    D3Runner.settings = {"dataset": args.dataset, "clips": list(args.clip), "gains": args.gains,
                         "action_scale": args.action_scale, "num_envs": args.num_envs}
    register_mjlab_task(TASK, env_cfg, play_cfg, rl_cfg, D3Runner)
    launch_training(TASK, TrainConfig(env=env_cfg, agent=rl_cfg, log_root=str(RUNS_DIR)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
