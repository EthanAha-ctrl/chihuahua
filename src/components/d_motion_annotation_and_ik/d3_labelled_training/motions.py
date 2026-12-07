"""The reference motions of one dataset, resampled to the control rate and joined into a library.

d2 writes one file per clip at the rate its time scaling gives (about 79 Hz for MANN and DogML).
The tracking policy advances the reference one frame per control step, so every clip is
resampled to the control rate here: the generalized coordinates are interpolated (linearly for
positions and hinges, spherically for the base orientation), and velocities and body poses are
recomputed from them the way d2 computes them. Heights are moved so the ground is at z = 0, which
is where the training scene puts it; in b's model the ground lies one foot radius below zero.
Frames in which part of the robot lies below the ground are raised until it does not; the lift
is smoothed over 0.1 s on either side so the reference gains no vertical jolts.

    uv run python -m src.components.d_motion_annotation_and_ik.d3_labelled_training.motions --dataset dogml
"""

from __future__ import annotations

import argparse
import multiprocessing
import sys
from pathlib import Path
from typing import Iterable

import mujoco
import numpy as np

from .robot import load_robot_model

REPO_ROOT = Path(__file__).resolve().parents[4]
RETARGET_DIR = REPO_ROOT / "artifacts/retarget"
LIBRARY_DIR = REPO_ROOT / "artifacts/d3/motions"
CONTROL_FPS = 50.0
BODY_KEYS = ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")

_model: mujoco.MjModel | None = None


def library_path(dataset: str, fps: float = CONTROL_FPS) -> Path:
    return LIBRARY_DIR / f"{dataset}_{fps:g}hz.npz"


def _slerp(q0: np.ndarray, q1: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Spherical interpolation of unit quaternions (w, x, y, z), row by row."""
    dot = np.sum(q0 * q1, axis=-1)
    q1 = np.where(dot[:, None] < 0.0, -q1, q1)
    dot = np.abs(dot)
    angle = np.arccos(np.clip(dot, -1.0, 1.0))
    small = angle < 1.0e-6
    sin = np.where(small, 1.0, np.sin(angle))
    a = np.where(small, 1.0 - weight, np.sin((1.0 - weight) * angle) / sin)
    b = np.where(small, weight, np.sin(weight * angle) / sin)
    out = a[:, None] * q0 + b[:, None] * q1
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def resample_qpos(qpos: np.ndarray, fps: float, new_fps: float) -> np.ndarray:
    """Generalized coordinates of a floating base plus hinges, at `new_fps` over the same span."""
    duration = (len(qpos) - 1) / fps
    frames = int(np.floor(duration * new_fps + 1.0e-9)) + 1
    position = np.arange(frames) / new_fps * fps
    lower = np.minimum(np.floor(position).astype(int), len(qpos) - 1)
    upper = np.minimum(lower + 1, len(qpos) - 1)
    weight = position - lower
    out = (1.0 - weight)[:, None] * qpos[lower] + weight[:, None] * qpos[upper]
    out[:, 3:7] = _slerp(qpos[lower, 3:7], qpos[upper, 3:7], weight)
    return out


def kinematics(model: mujoco.MjModel, qpos: np.ndarray, fps: float) -> dict[str, np.ndarray]:
    """Velocities by central differences and every body frame's pose and velocity."""
    data = mujoco.MjData(model)
    frames = len(qpos)
    dt = 1.0 / fps
    qvel = np.zeros((frames, model.nv))
    step = np.zeros(model.nv)
    for frame in range(frames):
        before, after = max(frame - 1, 0), min(frame + 1, frames - 1)
        if after > before:
            mujoco.mj_differentiatePos(model, step, (after - before) * dt, qpos[before], qpos[after])
            qvel[frame] = step
    bodies = model.nbody - 1
    out = {"qvel": qvel, **{key: np.empty((frames, bodies, 4 if key == "body_quat_w" else 3)) for key in BODY_KEYS}}
    velocity = np.zeros(6)
    for frame in range(frames):
        data.qpos[:] = qpos[frame]
        data.qvel[:] = qvel[frame]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)
        out["body_pos_w"][frame] = data.xpos[1:]
        out["body_quat_w"][frame] = data.xquat[1:]
        for body in range(1, model.nbody):
            # mjOBJ_XBODY: the velocity of the body frame's origin, which is what mjlab compares
            # it with (body_link_lin_vel_w). mjOBJ_BODY would give that of the centre of mass.
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, body, velocity, 0)
            out["body_ang_vel_w"][frame, body - 1] = velocity[:3]
            out["body_lin_vel_w"][frame, body - 1] = velocity[3:]
    return out


def _collision_geoms(model: mujoco.MjModel) -> np.ndarray:
    """The robot's colliding geoms: b's ground excluded."""
    geoms = [g for g in range(model.ngeom)
             if (model.geom_contype[g] or model.geom_conaffinity[g]) and model.geom_bodyid[g] != 0]
    kinds = {int(model.geom_type[g]) for g in geoms}
    supported = {int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE)}
    if not kinds <= supported:
        raise ValueError(f"colliding geom types {sorted(kinds - supported)} have no lowest-point formula here")
    return np.array(geoms)


def lowest_points(model: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    """Per frame, the height of the robot's lowest colliding surface point."""
    data = mujoco.MjData(model)
    geoms = _collision_geoms(model)
    radius = model.geom_size[geoms, 0]
    half_length = np.where(model.geom_type[geoms] == mujoco.mjtGeom.mjGEOM_CAPSULE, model.geom_size[geoms, 1], 0.0)
    out = np.empty(len(qpos))
    for frame, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        axis_z = data.geom_xmat[geoms].reshape(-1, 3, 3)[:, 2, 2]  # z component of the geom's own z axis
        out[frame] = np.min(data.geom_xpos[geoms, 2] - radius - half_length * np.abs(axis_z))
    return out


LIFT_HALF_WINDOW = 5  # frames: 0.1 s at 50 Hz


def smooth_lift(penetration: np.ndarray, half_window: int = LIFT_HALF_WINDOW) -> np.ndarray:
    """A lift that is at least `penetration` everywhere and has no frame-to-frame steps.

    A running maximum followed by a running mean of the same width: each value in the mean's
    window is a maximum over a window that contains the centre frame, so the mean cannot fall
    below that frame's penetration.
    """
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    size = 2 * half_window + 1
    lift = uniform_filter1d(maximum_filter1d(penetration, size=size, mode="nearest"), size=size, mode="nearest")
    if np.any(lift < penetration - 1.0e-12):
        raise AssertionError("the smoothed lift fell below the penetration")
    return lift


def _init_worker(mjcf: str) -> None:
    global _model
    _model = mujoco.MjModel.from_xml_string(mjcf)


def _convert(job: tuple[Path, str, float, float]) -> dict[str, np.ndarray]:
    path, stamp, lift, fps = job
    assert _model is not None
    clip = np.load(path, allow_pickle=False)
    if str(clip["geometry_stamp"]) != stamp:
        raise ValueError(f"{path.name}: retargeted to robot geometry {clip['geometry_stamp']}, the robot is now "
                         f"{stamp}; run d2 again")
    qpos = resample_qpos(clip["qpos"].astype(np.float64), float(clip["fps"]), fps)
    qpos[:, 2] += lift
    # d2 has no ground constraint: feet sink up to about 1.5 cm in some walking frames, and the
    # shanks up to 4 cm in sitting and lying poses. A simulated robot started there is thrown
    # upward by the contact, so those frames are raised until nothing penetrates.
    penetration = np.maximum(-lowest_points(_model, qpos), 0.0)
    lift = smooth_lift(penetration)
    qpos[:, 2] += lift
    derived = kinematics(_model, qpos, fps)
    source_frames = np.minimum(np.rint(np.arange(len(qpos)) / fps * float(clip["fps"])).astype(int),
                               len(clip["qpos"]) - 1)
    return {
        "joint_pos": qpos[:, 7:], "joint_vel": derived["qvel"][:, 6:],
        **{key: derived[key] for key in BODY_KEYS},
        "foot_contact": clip["foot_contact"][source_frames],
        "ground_lift": lift,
    }


def build_library(dataset: str, fps: float = CONTROL_FPS, jobs: int = 1, out: Path | None = None,
                  source_dir: Path | None = None) -> Path:
    """Resample every clip d2 wrote for `dataset` and join them into one file."""
    robot = load_robot_model()
    source_dir = source_dir if source_dir is not None else RETARGET_DIR / dataset
    paths = sorted(source_dir.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"no retargeted clips in {source_dir}; run d2 first")
    jobs_list = [(path, robot.geometry_stamp, -robot.ground_height_m, fps) for path in paths]
    if jobs > 1:
        with multiprocessing.get_context("spawn").Pool(jobs, _init_worker, (robot.mjcf,)) as pool:
            clips = pool.map(_convert, jobs_list, chunksize=8)
    else:
        _init_worker(robot.mjcf)
        clips = [_convert(job) for job in jobs_list]

    lengths = np.array([len(clip["joint_pos"]) for clip in clips])
    out = out if out is not None else library_path(dataset, fps)
    out.parent.mkdir(parents=True, exist_ok=True)
    first = np.load(paths[0], allow_pickle=False)
    arrays = {key: np.concatenate([clip[key] for clip in clips]).astype(np.int8 if key == "foot_contact" else np.float32)
              for key in clips[0]}
    np.savez(
        out,
        fps=fps, dataset=dataset, geometry_stamp=robot.geometry_stamp,
        clip_names=np.array([path.stem for path in paths]),
        clip_start=np.concatenate([[0], np.cumsum(lengths)[:-1]]), clip_length=lengths,
        joint_names=first["joint_names"], body_names=first["body_names"], foot_names=first["foot_names"],
        label_missing=first["label_missing"],
        **arrays,
    )
    return out


def load_library(path: Path) -> dict[str, np.ndarray]:
    library = dict(np.load(path, allow_pickle=False))
    robot = load_robot_model()
    if str(library["geometry_stamp"]) != robot.geometry_stamp:
        raise ValueError(f"{path}: built for robot geometry {library['geometry_stamp']}, the robot is now "
                         f"{robot.geometry_stamp}; run d2 and rebuild the library")
    return library


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, help="A directory under artifacts/retarget.")
    parser.add_argument("--fps", type=float, default=CONTROL_FPS)
    parser.add_argument("--jobs", type=int, default=16)
    args = parser.parse_args(list(argv) if argv is not None else None)
    out = build_library(args.dataset, args.fps, args.jobs)
    library = np.load(out)
    print(f"{out}: {len(library['clip_length'])} clips, {int(library['clip_length'].sum())} frames at "
          f"{float(library['fps']):g} Hz ({library['clip_length'].sum() / float(library['fps']) / 3600:.2f} h)")
    lift = library["ground_lift"]
    print(f"frames raised out of the ground: {np.mean(lift > 0):.1%}; lift median {np.median(lift[lift > 0]) * 1e3:.1f} mm, "
          f"max {lift.max() * 1e3:.1f} mm" if np.any(lift > 0) else "no frame penetrated the ground")
    return 0


if __name__ == "__main__":
    sys.exit(main())
