"""How well a retargeted motion kept to its targets and to the robot's limits."""

from __future__ import annotations

import csv
from pathlib import Path

import mujoco
import numpy as np

from .keypoints import LEGS
from .source import CONTACT, runs, target_names

# A joint counts as at its limit within this many radians of either end of its range.
LIMIT_MARGIN_RAD = 1.0e-3
PARTS = ("foot", "hip", "ankle", "knee", "head")


def evaluate(model: mujoco.MjModel, result, derived: dict) -> dict[str, float]:
    targets = result.targets
    wanted = {
        **{f"{leg}_hip": targets.hips[leg] for leg in LEGS},
        **{f"{leg}_knee": targets.knees[leg] for leg in LEGS},
        **{f"{leg}_ankle": targets.ankles[leg] for leg in LEGS},
        **{f"{leg}_foot": targets.feet[leg] for leg in LEGS},
        "head": targets.head,
    }
    row: dict[str, float] = {"frames": float(targets.frame_count), "fps": result.fps,
                             "scale": targets.scale, "time_scale": result.time_scale}
    for part in PARTS:
        errors = []
        for name in target_names():
            if name.rsplit("_", 1)[-1] != part:
                continue
            seen = targets.weights[name] > 0.0
            errors.append(np.linalg.norm(derived["reached"][name] - wanted[name], axis=1)[seen])
        errors = np.concatenate(errors)
        row[f"{part}_error_mean_mm"] = 1000.0 * float(errors.mean()) if len(errors) else float("nan")
        row[f"{part}_error_max_mm"] = 1000.0 * float(errors.max()) if len(errors) else float("nan")

    # A resting foot should not travel: the farthest it gets from where its rest began.
    slip = 0.0
    lowest = np.inf
    for column, leg in enumerate(LEGS):
        reached = derived["reached"][f"{leg}_foot"]
        lowest = min(lowest, float(reached[:, 2].min()))
        for start, end in runs(targets.contact[:, column] == CONTACT):
            slip = max(slip, float(np.linalg.norm(reached[start:end, :2] - reached[start, :2], axis=1).max()))
    row["foot_slip_max_mm"] = 1000.0 * slip
    # The foot centre rests at z = 0; below that the foot is in the ground.
    row["ground_penetration_max_mm"] = 1000.0 * max(0.0, -lowest)

    hinge = result.qpos[:, 7:]
    low, high = model.jnt_range[1:, 0], model.jnt_range[1:, 1]
    at_limit = (hinge <= low + LIMIT_MARGIN_RAD) | (hinge >= high - LIMIT_MARGIN_RAD)
    row["limit_violation_max_rad"] = float(np.maximum(low - hinge, hinge - high).max().clip(min=0.0))
    row["frames_at_joint_limit"] = float(at_limit.any(axis=1).mean())
    row["frames_in_self_contact"] = float(derived["self_contact"].mean())
    row["frames_not_converged"] = float((~result.converged).mean())
    row["contact_fraction"] = float((targets.contact == CONTACT).mean())
    return row


def one_line(row: dict[str, float]) -> str:
    return (f"{int(row['frames'])} frames, foot error {row['foot_error_mean_mm']:.1f} mm "
            f"(max {row['foot_error_max_mm']:.1f}), hip error {row['hip_error_mean_mm']:.1f} mm, "
            f"slip {row['foot_slip_max_mm']:.1f} mm, at limit {100 * row['frames_at_joint_limit']:.0f}%, "
            f"self-contact {100 * row['frames_in_self_contact']:.0f}%, "
            f"not converged {100 * row['frames_not_converged']:.0f}%")


def write_csv(rows: list[dict], path: Path, merge: bool) -> None:
    """Write one row per clip. With `merge`, rows of other clips already in the file are kept."""
    if not rows:
        raise ValueError("no clip was retargeted")
    kept: dict[str, dict] = {}
    if merge and path.is_file():
        with path.open(newline="", encoding="utf-8") as handle:
            kept = {row["clip"]: row for row in csv.DictReader(handle)}
    kept.update({row["clip"]: row for row in rows})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for clip in sorted(kept):
            writer.writerow(kept[clip])
