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
UPRIGHT_FRACTION = 0.7


def evaluate(model: mujoco.MjModel, result, derived: dict, standing_height: float | None = None) -> dict[str, float]:
    """`standing_height`: the robot's hip height when it stands, in metres."""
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
    # Upright: every hip is asked to be at least UPRIGHT_FRACTION of its standing height above
    # the ground. Sitting and lying ask the hips lower than the robot's legs can fold.
    standing = float(wanted["rear_left_hip"][:, 2].max()) if standing_height is None else standing_height
    upright = np.min([wanted[f"{leg}_hip"][:, 2] for leg in LEGS], axis=0) >= UPRIGHT_FRACTION * standing
    row["frames_upright"] = float(upright.mean())

    def error_mm(part: str, frames: np.ndarray) -> tuple[float, float]:
        errors = []
        for name in target_names():
            if name.rsplit("_", 1)[-1] != part:
                continue
            seen = (targets.weights[name] > 0.0) & frames
            errors.append(np.linalg.norm(derived["reached"][name] - wanted[name], axis=1)[seen])
        errors = np.concatenate(errors)
        if not len(errors):
            return float("nan"), float("nan")
        return 1000.0 * float(errors.mean()), 1000.0 * float(errors.max())

    everything = np.ones(targets.frame_count, dtype=bool)
    for part in PARTS:
        row[f"{part}_error_mean_mm"], row[f"{part}_error_max_mm"] = error_mm(part, everything)
    row["foot_error_mean_upright_mm"], row["foot_error_max_upright_mm"] = error_mm("foot", upright)
    row["hip_error_mean_upright_mm"], _ = error_mm("hip", upright)

    # A resting foot should not travel: the farthest it gets from where its rest began.
    slip = 0.0
    upright_slip = 0.0
    lowest = np.inf
    for column, leg in enumerate(LEGS):
        reached = derived["reached"][f"{leg}_foot"]
        lowest = min(lowest, float(reached[:, 2].min()))
        for start, end in runs(targets.contact[:, column] == CONTACT):
            travelled = float(np.linalg.norm(reached[start:end, :2] - reached[start, :2], axis=1).max())
            slip = max(slip, travelled)
            if upright[start:end].all():
                upright_slip = max(upright_slip, travelled)
    row["foot_slip_max_mm"] = 1000.0 * slip
    row["foot_slip_max_upright_mm"] = 1000.0 * upright_slip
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
    return (f"{int(row['frames'])} frames, {100 * row['frames_upright']:.0f}% upright, "
            f"foot error {row['foot_error_mean_mm']:.1f} mm "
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
