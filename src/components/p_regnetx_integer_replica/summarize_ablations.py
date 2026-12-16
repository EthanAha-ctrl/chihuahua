"""Tabulate the runs of run_ablations.sh from their log.jsonl.

    python summarize_ablations.py <output root> [dataset, default walking_tours] [eval or eval_ema]

For every run: the loss on the held-out videos at step 0, its minimum with the step it occurs at, and its value at
the last step; then every term at the last evaluation, and the mean of the training loss over the last fifth of the
steps. Prints Markdown tables.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TERMS = ("loss", "flow", "svreg", "slow", "dense", "pooled", "std_residual", "gate_mean", "gate_saturated")


def main() -> None:
    if len(sys.argv) not in (2, 3, 4):
        raise SystemExit(__doc__)
    dataset = sys.argv[2] if len(sys.argv) > 2 else "walking_tours"
    split = sys.argv[3] if len(sys.argv) > 3 else "eval"
    runs = sorted(p.parent for p in Path(sys.argv[1]).glob("*/log.jsonl"))
    if not runs:
        raise SystemExit(f"no log.jsonl under {sys.argv[1]}")
    print("| run | eval loss, step 0 | minimum (step) | last (step) | train loss, last fifth | grad norm, last fifth | clips/s |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    last_rows = []
    for run in runs:
        rows = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
        evals = [r for r in rows if r["split"] == split and r.get("dataset", dataset) == dataset]
        train = [r for r in rows if r["split"] == "train"]
        if not evals or not train:
            raise SystemExit(f"{run}: the log holds no complete run")
        best = min(evals, key=lambda r: r["loss"])
        tail = train[-max(1, len(train) // 5):]
        mean = lambda key: sum(r[key] for r in tail) / len(tail)  # noqa: E731
        print(f"| {run.name} | {evals[0]['loss']:.3f} | {best['loss']:.3f} ({best['step']}) | "
              f"{evals[-1]['loss']:.3f} ({evals[-1]['step']}) | {mean('loss'):.3f} | {mean('grad_norm'):.1f} | "
              f"{mean('clips_per_s'):.1f} |")
        last_rows.append((run.name, evals[-1]))
    print()
    print("| run | " + " | ".join(TERMS) + " |")
    print("| --- |" + " --- |" * len(TERMS))
    for name, row in last_rows:
        print(f"| {name} | " + " | ".join(f"{row[t]:.4g}" for t in TERMS) + " |")


if __name__ == "__main__":
    main()
