"""From a recorded animal skeleton to the points the robot is asked to reach.

The recorded joints are put in a z-up frame in metres with the ground at z = 0, reduced to the
points named in `keypoints`, and resized part by part to the robot (Peng et al. 2020; Kang et
al. 2025): the trunk keeps the robot's own length, each end of it is lowered to the robot's
standing height in proportion to the animal's, and the feet keep their place on the ground.
Feet that rest on the ground are held where they rest (Yoon et al. 2024).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .keypoints import LEGS, SkeletonMap

CONTACT = 1
SWING = 0
MISSING = -1

# A foot is taken to rest on the ground when, at the robot's size, it is lower than this and
# moves slower than this over the ground.
CONTACT_HEIGHT_M = 0.015
CONTACT_SPEED_M_S = 0.20
# A resting foot stays within this distance of where its rest began, for at least this long.
REST_DRIFT_M = 0.010
MIN_REST_S = 0.08
# Window of the majority vote that removes single-frame flicker from the contact labels.
CONTACT_VOTE_FRAMES = 5
# Below this confidence a recorded point is treated as not observed.
MIN_CONFIDENCE = 0.3


@dataclass(frozen=True)
class RobotDimensions:
    """Lengths of the robot in its standing pose, in metres."""

    rear_hip_height: float      # hip joints above the foot centres
    front_hip_height: float
    trunk_length: float         # between the midpoints of the two hip pairs
    rear_hip_half_width: float
    front_hip_half_width: float
    rear_foot_half_track: float   # foot centres to the midline, standing
    front_foot_half_track: float
    shank: Mapping[str, float]  # knee to ankle, per leg
    toe: Mapping[str, float]    # ankle to foot centre, per leg
    head_reach: float           # midpoint of the front hips to the head


@dataclass(frozen=True)
class Targets:
    """What the robot is asked to do, frame by frame, at the robot's size."""

    name: str
    dataset: str
    source_fps: float
    scale: float               # robot length over animal length; applies to travel and to the hind legs
    front_height_scale: float  # the same for the height of the fore quarters
    hips: Mapping[str, np.ndarray]    # (T, 3) each
    knees: Mapping[str, np.ndarray]
    ankles: Mapping[str, np.ndarray]
    feet: Mapping[str, np.ndarray]
    head: np.ndarray
    weights: Mapping[str, np.ndarray]  # (T,) in [0, 1] per target, keys as in `target_names`
    contact: np.ndarray               # (T, 4) of CONTACT, SWING, MISSING; columns follow LEGS

    @property
    def frame_count(self) -> int:
        return len(self.head)


def target_names() -> tuple[str, ...]:
    names = [f"{leg}_{part}" for part in ("hip", "knee", "ankle", "foot") for leg in LEGS]
    return (*names, "head")


def to_z_up(xyz: np.ndarray, up_axis: int) -> np.ndarray:
    if up_axis == 2:
        return np.array(xyz, dtype=float)
    if up_axis == 1:
        # A cyclic exchange of axes keeps the frame right-handed.
        return np.array(xyz[..., [2, 0, 1]], dtype=float)
    raise ValueError(f"unsupported up axis {up_axis}")


def unit(vectors: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if (lengths < 1.0e-9).any():
        raise ValueError("a direction of the source skeleton has zero length")
    return vectors / lengths


def smooth(values: np.ndarray, weights: np.ndarray, window: int) -> np.ndarray:
    """Moving average over time, each sample counted by its confidence."""
    if window <= 1:
        return values
    if window % 2 == 0:
        raise ValueError("the smoothing window must be odd")
    kernel = np.ones(window)
    weighted = np.apply_along_axis(lambda column: np.convolve(column, kernel, mode="same"), 0,
                                   values * weights[:, None])
    total = np.convolve(weights, kernel, mode="same")
    # Where nothing in the window was observed the recorded value stays; its weight is zero.
    observed = total > 1.0e-9
    result = values.copy()
    result[observed] = weighted[observed] / total[observed, None]
    return result


def majority(labels: np.ndarray, window: int) -> np.ndarray:
    half = window // 2
    padded = np.pad(labels.astype(float), half, mode="edge")
    counts = np.convolve(padded, np.ones(window), mode="valid")
    return counts > half


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start and one-past-the-end of every stretch of True."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(int), [0]))))
    return list(zip(edges[::2], edges[1::2]))


def resting_heights(foot: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Height at which the hind feet and the fore feet come to rest, each pair by itself."""
    return {end: float(np.percentile(np.minimum(foot[f"{end}_left"][:, 2], foot[f"{end}_right"][:, 2]), 2.0))
            for end in ("rear", "front")}


def scaled_skeleton(clip, skeleton: SkeletonMap, scale: float) -> np.ndarray:
    """Every recorded joint at the robot's size, z up, the ground at z = 0: (T, J, 3).

    One scale for the whole animal, so its own proportions are kept. This is the animal the
    robot is compared with by eye; the targets of `build_targets` differ from it where the
    robot's proportions do (the trunk length and the height of the fore quarters).
    """
    xyz = to_z_up(clip.xyz, clip.up_axis) * skeleton.metres_per_unit
    foot = {leg: xyz[:, clip.names.index(skeleton.legs[leg].foot)] for leg in LEGS}
    ground = min(resting_heights(foot).values())
    return scale * (xyz - np.array([0.0, 0.0, ground]))


def held_still(low_and_slow: np.ndarray, xy: np.ndarray, min_frames: int) -> np.ndarray:
    """The frames in which a foot rests: low, slow, and staying within REST_DRIFT_M of one spot.

    A foot that creeps along the ground is low and slow throughout, yet it is not at rest; holding
    it at one spot would drag the leg behind the body. Each stretch is therefore cut where the
    foot has left the spot it started from, the frame of the cut is given up as moving, and what
    remains counts as rest only if it lasts at least `min_frames`.
    """
    resting = np.zeros(len(low_and_slow), dtype=bool)
    for start, end in runs(low_and_slow):
        first = start
        while first < end:
            away = np.linalg.norm(xy[first:end] - xy[first], axis=1) > REST_DRIFT_M
            last = first + int(np.argmax(away)) if away.any() else end
            if last - first >= min_frames:
                resting[first:last] = True
            first = last + 1
    return resting


def build_targets(clip, skeleton: SkeletonMap, robot: RobotDimensions) -> Targets:
    """`clip` is a d1 MotionClip: `xyz` (T, J, 3), `names`, `fps`, `up_axis`, optional `confidence`."""
    if clip.names is None:
        raise ValueError(f"{clip.name}: the source clip carries no joint names")
    missing = [name for name in skeleton.joint_names() if name not in clip.names]
    if missing:
        raise ValueError(f"{clip.name}: the source skeleton lacks {missing}")
    xyz = to_z_up(clip.xyz, clip.up_axis) * skeleton.metres_per_unit
    if xyz.ndim != 3 or len(xyz) < 3 or not np.isfinite(xyz).all():
        raise ValueError(f"{clip.name}: the source motion must be at least 3 finite frames")
    frames = len(xyz)
    confidence = np.ones(xyz.shape[:2]) if clip.confidence is None else np.asarray(clip.confidence, dtype=float)
    index = {name: clip.names.index(name) for name in skeleton.joint_names()}

    def point(name: str) -> np.ndarray:
        return smooth(xyz[:, index[name]], confidence[:, index[name]], skeleton.smoothing_window)

    def weight(*names: str) -> np.ndarray:
        value = np.min([confidence[:, index[name]] for name in names], axis=0)
        return np.where(value >= MIN_CONFIDENCE, np.clip(value, 0.0, 1.0), 0.0)

    def centre(names: tuple[str, ...]) -> np.ndarray:
        return np.mean([point(name) for name in names], axis=0)

    rear = centre(skeleton.rear_centre)
    front = centre(skeleton.front_centre)
    rear_left = point(skeleton.rear_left_right[0]) - point(skeleton.rear_left_right[1])
    front_left = point(skeleton.front_left_right[0]) - point(skeleton.front_left_right[1])
    head = centre(skeleton.head)
    knee = {leg: point(skeleton.legs[leg].knee) for leg in LEGS}
    ankle = {leg: point(skeleton.legs[leg].ankle) for leg in LEGS}
    foot = {leg: point(skeleton.legs[leg].foot) for leg in LEGS}

    # "Left" has to be the animal's left, or the legs would be crossed over on the robot. The
    # test is made in the animal's own frame, back being the side away from its feet, so that
    # it also holds for an animal that sits up or rolls over.
    back = 0.5 * (rear + front) - np.mean([foot[leg] for leg in LEGS], axis=0)
    handed = np.einsum("ij,ij->i", np.cross(back, front - rear), rear_left)
    if np.median(handed) <= 0.0:
        raise ValueError(f"{clip.name}: left and right of the source skeleton are exchanged")

    # The ground is where the feet come to rest. The recorded foot point sits at some height
    # inside the paw, and not at the same height on fore and hind feet, so each pair of feet
    # has its own resting height; the lower of the two is taken as the ground under the trunk.
    rest = resting_heights(foot)
    ground = min(rest.values())

    def chain(origin: np.ndarray, leg: str) -> float:
        lengths = (np.linalg.norm(knee[leg] - origin, axis=1) + np.linalg.norm(ankle[leg] - knee[leg], axis=1)
                   + np.linalg.norm(foot[leg] - ankle[leg], axis=1))
        return float(np.median(lengths))

    rear_chain = 0.5 * (chain(rear, "rear_left") + chain(rear, "rear_right"))
    front_chain = 0.5 * (chain(front, "front_left") + chain(front, "front_right"))
    scale = robot.rear_hip_height / (skeleton.rear_standing_ratio * rear_chain)
    front_height_scale = robot.front_hip_height / (skeleton.front_standing_ratio * front_chain)

    # The trunk: its hind end follows the animal's, resized; its fore end sits one robot trunk
    # length ahead, in the direction the animal's trunk points over the ground, at the animal's
    # fore height resized by the fore legs.
    rear_target = np.column_stack((scale * rear[:, :2], scale * (rear[:, 2] - ground)))
    front_height = front_height_scale * (front[:, 2] - ground)
    rise = np.clip(front_height - rear_target[:, 2], -0.95 * robot.trunk_length, 0.95 * robot.trunk_length)
    heading = unit((front - rear)[:, :2])
    reach = np.sqrt(robot.trunk_length ** 2 - rise ** 2)
    front_target = np.column_stack((rear_target[:, :2] + reach[:, None] * heading, rear_target[:, 2] + rise))
    along = unit(front_target - rear_target)

    def sideways(left: np.ndarray) -> np.ndarray:
        return unit(left - np.einsum("ij,ij->i", left, along)[:, None] * along)

    rear_side = sideways(rear_left)
    front_side = sideways(front_left)
    hips = {
        "rear_left": rear_target + robot.rear_hip_half_width * rear_side,
        "rear_right": rear_target - robot.rear_hip_half_width * rear_side,
        "front_left": front_target + robot.front_hip_half_width * front_side,
        "front_right": front_target - robot.front_hip_half_width * front_side,
    }

    # The feet keep their place on the ground at the travel scale, so a foot at rest stays at
    # rest. The fore feet move with the fore end of the trunk, which the robot's trunk length
    # puts elsewhere than plain resizing would.
    front_shift = front_target[:, :2] - scale * front[:, :2]
    dt = 1.0 / float(clip.fps)
    left_over_ground = np.column_stack((-heading[:, 1], heading[:, 0]))
    source_centre = {"rear": rear, "front": front}
    heights = {leg: np.maximum(scale * (foot[leg][:, 2] - rest[leg.split("_")[0]]), 0.0) for leg in LEGS}
    speeds = {leg: np.linalg.norm(np.gradient(scale * foot[leg][:, :2], dt, axis=0), axis=1) for leg in LEGS}
    resting_at = {leg: majority((heights[leg] < CONTACT_HEIGHT_M) & (speeds[leg] < CONTACT_SPEED_M_S),
                                CONTACT_VOTE_FRAMES) for leg in LEGS}

    # The robot stands with its feet a fixed distance from its midline, the animal with its own.
    # Each pair of feet is moved sideways by the difference, so a standing animal becomes a
    # standing robot (the per-robot toe offset of Peng et al.).
    widen = {}
    for end, robot_track in (("rear", robot.rear_foot_half_track), ("front", robot.front_foot_half_track)):
        tracks = []
        for leg, sign in ((f"{end}_left", 1.0), (f"{end}_right", -1.0)):
            sideways_offset = sign * np.einsum("ij,ij->i", (foot[leg] - source_centre[end])[:, :2], left_over_ground)
            if resting_at[leg].any():
                tracks.append(np.median(sideways_offset[resting_at[leg]]))
        widen[end] = robot_track - scale * float(np.mean(tracks)) if tracks else 0.0

    contact = np.empty((frames, len(LEGS)), dtype=np.int8)
    feet: dict[str, np.ndarray] = {}
    weights: dict[str, np.ndarray] = {}
    for column, leg in enumerate(LEGS):
        joints = skeleton.legs[leg]
        end, side = leg.split("_")
        target = np.column_stack((scale * foot[leg][:, :2], heights[leg]))
        if end == "front":
            target[:, :2] += front_shift
        target[:, :2] += (widen[end] if side == "left" else -widen[end]) * left_over_ground
        observed = weight(joints.foot) > 0.0
        resting = resting_at[leg] & observed
        resting = held_still(resting, target[:, :2], max(int(round(MIN_REST_S * float(clip.fps))), 1))
        for start, end in runs(resting):
            target[start:end, :2] = target[start:end, :2].mean(axis=0)
            target[start:end, 2] = 0.0
        feet[leg] = target
        contact[:, column] = np.where(observed, np.where(resting, CONTACT, SWING), MISSING)
        weights[f"{leg}_foot"] = weight(joints.foot)
        weights[f"{leg}_ankle"] = weight(joints.foot, joints.ankle)
        weights[f"{leg}_knee"] = weight(joints.foot, joints.ankle, joints.knee)

    # The two joints above each foot are placed from the foot upward along the directions of
    # the animal's own segments, with the robot's segment lengths. They decide how the leg
    # folds; the foot itself is decided above.
    ankles = {leg: feet[leg] + robot.toe[leg] * unit(ankle[leg] - foot[leg]) for leg in LEGS}
    knees = {leg: ankles[leg] + robot.shank[leg] * unit(knee[leg] - ankle[leg]) for leg in LEGS}

    rear_weight = weight(*skeleton.rear_centre, *skeleton.rear_left_right)
    front_weight = weight(*skeleton.front_centre, *skeleton.front_left_right)
    for leg in LEGS:
        weights[f"{leg}_hip"] = rear_weight if leg.startswith("rear") else np.minimum(rear_weight, front_weight)
    head_target = front_target + robot.head_reach * unit(head - front)
    weights["head"] = np.minimum(weight(*skeleton.head), front_weight)

    return Targets(
        name=clip.name, dataset=skeleton.dataset, source_fps=float(clip.fps),
        scale=scale, front_height_scale=front_height_scale,
        hips=hips, knees=knees, ankles=ankles, feet=feet, head=head_target,
        weights=weights, contact=contact,
    )
