"""Retarget recorded animal motion onto the robot: a reference motion per clip.

Keypoint retargeting after Peng et al. (2020), solved on the robot's MuJoCo model with mink's
differential inverse kinematics. The result is kinematic: joint limits hold and resting feet
stay put, while forces, torques and balance are left to the physical tracking that follows.

    uv run python -m src.components.d_motion_annotation_and_ik.d2_retarget.retarget --dataset mann --all
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import multiprocessing
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from zipfile import ZipFile

import mink
import mujoco
import numpy as np

from ...b_mujoco_sim import view_mujoco
from ..d1_prepare_dataset import viewer as datasets
from . import metrics
from .keypoints import LEGS, SKELETONS, SkeletonMap
from .source import RobotDimensions, Targets, build_targets, target_names

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts/retarget"

HEAD_BODY = "head_hinge_body"
# How strongly each kind of target pulls, per metre of error. The feet decide; the hips place
# the trunk; knee and ankle only choose among the leg poses that reach the foot.
COSTS = {"foot": 10.0, "hip": 3.0, "ankle": 0.3, "knee": 0.3, "head": 1.0}
POSTURE_COST = 0.03
EQUALITY_COST = 10.0
SOLVER = "daqp"
SOLVER_DAMPING = 1.0e-6
FIRST_FRAME_ITERATIONS = 300
FRAME_ITERATIONS = 100
# Levenberg-Marquardt damping of the targets: steps shorten while the error is large, which
# keeps the solution from swinging between joint limits when a target is out of reach.
TASK_DAMPING = 1.0
# A frame has converged when one more step would move no coordinate by more than this.
CONVERGED_STEP = 1.0e-4


def frame_of(target: str) -> tuple[str, str]:
    """The model frame a target pulls on: (name, kind)."""
    if target == "head":
        return HEAD_BODY, "body"
    leg, part = target.rsplit("_", 1)
    if part == "foot":
        return f"{leg}_foot_contact", "geom"
    return {"hip": f"{leg}_hip_pitch_body", "knee": f"{leg}_knee_body", "ankle": f"{leg}_toe_body"}[part], "body"


@dataclass(frozen=True)
class Robot:
    model: mujoco.MjModel
    dimensions: RobotDimensions
    geometry_stamp: str
    rear_hip_centre_local: np.ndarray  # in the frame of the floating base

    def frame_position(self, data: mujoco.MjData, target: str) -> np.ndarray:
        name, kind = frame_of(target)
        if kind == "geom":
            return data.geom_xpos[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)]
        return data.xpos[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)]


def robot_mjcf() -> str:
    """b's model of the robot, built from the current body description and geometry."""
    case = view_mujoco.build_default_case()
    return Path(case.mjcf_path).read_text(encoding="utf-8")


def load_robot(text: str | None = None) -> Robot:
    """The robot from its MJCF text; built afresh from b when none is given."""
    text = robot_mjcf() if text is None else text
    model = mujoco.MjModel.from_xml_string(text)
    if model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE or (model.jnt_type[1:] != mujoco.mjtJoint.mjJNT_HINGE).any():
        raise ValueError("the robot model must be a floating base followed by hinge joints")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    stamp = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    robot = Robot(model, None, stamp, np.zeros(3))  # type: ignore[arg-type]
    at = {name: robot.frame_position(data, name).copy() for name in target_names()}

    def midpoint(end: str) -> np.ndarray:
        return 0.5 * (at[f"{end}_left_hip"] + at[f"{end}_right_hip"])

    def height(end: str) -> float:
        return float(midpoint(end)[2] - 0.5 * (at[f"{end}_left_foot"][2] + at[f"{end}_right_foot"][2]))

    dimensions = RobotDimensions(
        rear_hip_height=height("rear"),
        front_hip_height=height("front"),
        trunk_length=float(np.linalg.norm(midpoint("front") - midpoint("rear"))),
        rear_hip_half_width=0.5 * float(np.linalg.norm(at["rear_left_hip"] - at["rear_right_hip"])),
        front_hip_half_width=0.5 * float(np.linalg.norm(at["front_left_hip"] - at["front_right_hip"])),
        rear_foot_half_track=0.5 * float(np.linalg.norm(at["rear_left_foot"] - at["rear_right_foot"])),
        front_foot_half_track=0.5 * float(np.linalg.norm(at["front_left_foot"] - at["front_right_foot"])),
        shank={leg: float(np.linalg.norm(at[f"{leg}_knee"] - at[f"{leg}_ankle"])) for leg in LEGS},
        toe={leg: float(np.linalg.norm(at[f"{leg}_ankle"] - at[f"{leg}_foot"])) for leg in LEGS},
        head_reach=float(np.linalg.norm(at["head"] - midpoint("front"))),
    )
    # The base frame coincides with the world frame in the model's reference pose.
    return Robot(model, dimensions, stamp, midpoint("rear") - data.xpos[1])


@dataclass(frozen=True)
class Retargeted:
    targets: Targets
    qpos: np.ndarray          # (T, nq)
    converged: np.ndarray     # (T,) bool
    time_scale: float
    fps: float


def initial_qpos(robot: Robot, targets: Targets) -> np.ndarray:
    """Standing pose, placed and turned so the hind hips meet their first targets."""
    qpos = robot.model.qpos0.copy()
    rear = 0.5 * (targets.hips["rear_left"][0] + targets.hips["rear_right"][0])
    front = 0.5 * (targets.hips["front_left"][0] + targets.hips["front_right"][0])
    yaw = float(np.arctan2(front[1] - rear[1], front[0] - rear[0]))
    turn = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    qpos[:3] = rear - turn @ robot.rear_hip_centre_local
    qpos[3:7] = (np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw))
    return qpos


def solve(robot: Robot, targets: Targets, time_scaling: bool = True) -> Retargeted:
    model = robot.model
    configuration = mink.Configuration(model)
    configuration.update(initial_qpos(robot, targets))
    names = target_names()
    tasks = {}
    for name in names:
        frame, kind = frame_of(name)
        tasks[name] = mink.FrameTask(frame_name=frame, frame_type=kind, position_cost=1.0, orientation_cost=0.0,
                                     lm_damping=TASK_DAMPING)
    posture = mink.PostureTask(model, cost=POSTURE_COST)
    posture.set_target(model.qpos0)
    extra: list = [posture]
    if model.neq:
        extra.append(mink.EqualityConstraintTask(model, cost=EQUALITY_COST))
    limits = [mink.ConfigurationLimit(model)]
    series = {
        **{f"{leg}_hip": targets.hips[leg] for leg in LEGS},
        **{f"{leg}_knee": targets.knees[leg] for leg in LEGS},
        **{f"{leg}_ankle": targets.ankles[leg] for leg in LEGS},
        **{f"{leg}_foot": targets.feet[leg] for leg in LEGS},
        "head": targets.head,
    }
    frames = targets.frame_count
    qpos = np.empty((frames, model.nq))
    converged = np.zeros(frames, dtype=bool)
    for frame in range(frames):
        active = []
        for name in names:
            cost = COSTS[name.rsplit("_", 1)[-1]] * float(targets.weights[name][frame])
            if cost <= 0.0:
                continue  # not observed in this frame; the posture term and the neighbours decide
            tasks[name].set_position_cost(cost)
            tasks[name].set_target(mink.SE3.from_translation(series[name][frame]))
            active.append(tasks[name])
        for _ in range(FIRST_FRAME_ITERATIONS if frame == 0 else FRAME_ITERATIONS):
            step = mink.solve_ik(configuration, [*active, *extra], 1.0, SOLVER, damping=SOLVER_DAMPING, limits=limits)
            configuration.integrate_inplace(step, 1.0)
            if np.abs(step).max() < CONVERGED_STEP:
                converged[frame] = True
                break
        qpos[frame] = configuration.q
    time_scale = float(np.sqrt(targets.scale)) if time_scaling else 1.0
    return Retargeted(targets, qpos, converged, time_scale, targets.source_fps / time_scale)


def kinematics(robot: Robot, result: Retargeted) -> dict[str, np.ndarray]:
    """Velocities by differencing, and every body's pose and velocity in the world."""
    model = robot.model
    data = mujoco.MjData(model)
    frames = len(result.qpos)
    dt = 1.0 / result.fps
    qvel = np.zeros((frames, model.nv))
    step = np.zeros(model.nv)
    for frame in range(frames):
        before, after = max(frame - 1, 0), min(frame + 1, frames - 1)
        mujoco.mj_differentiatePos(model, step, (after - before) * dt, result.qpos[before], result.qpos[after])
        qvel[frame] = step
    bodies = range(1, model.nbody)
    out = {
        "qvel": qvel,
        "body_pos_w": np.empty((frames, len(bodies), 3)),
        "body_quat_w": np.empty((frames, len(bodies), 4)),
        "body_lin_vel_w": np.empty((frames, len(bodies), 3)),
        "body_ang_vel_w": np.empty((frames, len(bodies), 3)),
        "reached": {name: np.empty((frames, 3)) for name in target_names()},
        "self_contact": np.zeros(frames, dtype=bool),
    }
    ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
    velocity = np.zeros(6)
    for frame in range(frames):
        data.qpos[:] = result.qpos[frame]
        data.qvel[:] = qvel[frame]
        mujoco.mj_forward(model, data)
        out["body_pos_w"][frame] = data.xpos[1:]
        out["body_quat_w"][frame] = data.xquat[1:]
        for column, body in enumerate(bodies):
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
            out["body_ang_vel_w"][frame, column] = velocity[:3]
            out["body_lin_vel_w"][frame, column] = velocity[3:]
        for name in target_names():
            out["reached"][name][frame] = robot.frame_position(data, name)
        out["self_contact"][frame] = any(ground not in (contact.geom1, contact.geom2)
                                         for contact in data.contact[:data.ncon])
    return out


def names_of(model: mujoco.MjModel, kind: mujoco.mjtObj, ids: Iterable[int]) -> list[str]:
    return [mujoco.mj_id2name(model, kind, index) for index in ids]


def write(robot: Robot, result: Retargeted, derived: dict[str, np.ndarray], path: Path) -> None:
    model = robot.model
    targets = result.targets
    path.parent.mkdir(parents=True, exist_ok=True)
    # The jaw is the one actuated part no dataset here records.
    unlabelled = [name for name in names_of(model, mujoco.mjtObj.mjOBJ_JOINT, range(1, model.njnt))
                  if name.startswith("head_claw")]
    np.savez_compressed(
        path,
        fps=result.fps, time_scale=result.time_scale,
        qpos=result.qpos, qvel=derived["qvel"],
        joint_pos=result.qpos[:, 7:], joint_vel=derived["qvel"][:, 6:],
        body_pos_w=derived["body_pos_w"], body_quat_w=derived["body_quat_w"],
        body_lin_vel_w=derived["body_lin_vel_w"], body_ang_vel_w=derived["body_ang_vel_w"],
        joint_names=names_of(model, mujoco.mjtObj.mjOBJ_JOINT, range(1, model.njnt)),
        body_names=names_of(model, mujoco.mjtObj.mjOBJ_BODY, range(1, model.nbody)),
        foot_contact=targets.contact, foot_names=list(LEGS),
        label_missing=unlabelled,
        converged=result.converged,
        source=targets.name, dataset=targets.dataset, source_fps=targets.source_fps,
        scale=targets.scale, front_height_scale=targets.front_height_scale,
        geometry_stamp=robot.geometry_stamp,
        target_names=list(target_names()),
        target_positions=np.stack([{**{f"{leg}_hip": targets.hips[leg] for leg in LEGS},
                                    **{f"{leg}_knee": targets.knees[leg] for leg in LEGS},
                                    **{f"{leg}_ankle": targets.ankles[leg] for leg in LEGS},
                                    **{f"{leg}_foot": targets.feet[leg] for leg in LEGS},
                                    "head": targets.head}[name] for name in target_names()], axis=1),
        target_weights=np.stack([targets.weights[name] for name in target_names()], axis=1),
    )


def retarget_clip(robot: Robot, clip, skeleton: SkeletonMap, time_scaling: bool = True):
    targets = build_targets(clip, skeleton, robot.dimensions)
    result = solve(robot, targets, time_scaling)
    derived = kinematics(robot, result)
    standing = min(robot.dimensions.rear_hip_height, robot.dimensions.front_hip_height)
    return result, derived, metrics.evaluate(robot.model, result, derived, standing)


def clip_names(dataset: str) -> list[str]:
    if dataset == "mann":
        if not datasets.ARCHIVE.is_file():
            raise FileNotFoundError(f"MANN archive not found: {datasets.ARCHIVE}")
        with ZipFile(datasets.ARCHIVE) as archive:
            return sorted(name for name in archive.namelist() if name.lower().endswith(".bvh"))
    folder = {"dogml": datasets.DOGML / "motion/dog", "interpet4d": datasets.INTERPET}[dataset]
    if not folder.is_dir():
        raise FileNotFoundError(f"{dataset} motion folder not found: {folder}")
    return sorted(path.name for path in folder.glob("*.npy"))


def read_clip(dataset: str, name: str):
    if dataset == "mann":
        return datasets.read_archive(datasets.ARCHIVE, name)
    if dataset == "dogml":
        return datasets.read_dogml(datasets.DOGML / "motion/dog" / name, "dog")
    return datasets.read_interpet(datasets.INTERPET / name)


_WORKER_ROBOT: Robot | None = None


def _set_worker_robot(text: str) -> None:
    global _WORKER_ROBOT
    _WORKER_ROBOT = load_robot(text)


def _retarget_to_file(job: tuple[str, str, Path, bool]) -> dict:
    """Retarget one clip and write it, on the robot this process was given."""
    dataset, name, out_dir, time_scaling = job
    if _WORKER_ROBOT is None:
        raise RuntimeError("the worker has no robot model")
    try:
        clip = read_clip(dataset, name)
        result, derived, row = retarget_clip(_WORKER_ROBOT, clip, SKELETONS[dataset], time_scaling)
    except (FileNotFoundError, ValueError) as error:
        # This clip stops here; it is reported, listed in failures.csv, and fails the run.
        return {"clip": Path(name).stem, "error": str(error)}
    write(_WORKER_ROBOT, result, derived, out_dir / f"{Path(name).stem}.npz")
    return {"clip": Path(name).stem, **row}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Retarget recorded animal motion onto the robot.")
    parser.add_argument("--dataset", choices=sorted(SKELETONS), default="mann")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--clip", action="append", help="Clip name, or the end of one; repeatable.")
    which.add_argument("--all", action="store_true", help="Every clip of the dataset.")
    parser.add_argument("--list", action="store_true", help="List the clips and exit.")
    parser.add_argument("--no-time-scale", action="store_true",
                        help="Keep the recorded timing instead of shortening it by the square root of the length scale.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--jobs", type=int, default=1, help="Clips retargeted at the same time.")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    available = clip_names(args.dataset)
    if args.list:
        print("\n".join(available))
        print(f"Total: {len(available)}")
        return 0
    if args.all:
        chosen = available
    else:
        chosen = []
        for wanted in args.clip or [available[0]]:
            matches = [name for name in available if Path(name).name == wanted]
            matches = matches or [name for name in available if name.endswith(wanted)]
            if len(matches) != 1:
                raise SystemExit(f"FATAL: --clip {wanted} matches {len(matches)} clips of {args.dataset}")
            chosen.extend(matches)
    if args.jobs < 1:
        raise SystemExit("FATAL: --jobs must be at least 1")
    out_dir = args.out_dir / args.dataset
    jobs = [(args.dataset, name, out_dir, not args.no_time_scale) for name in chosen]
    rows = []
    # b writes the model to one file; it is built once here and handed to every worker as text.
    text = robot_mjcf()
    pool = None
    if args.jobs == 1:
        _set_worker_robot(text)
        finished = map(_retarget_to_file, jobs)
    else:
        pool = multiprocessing.get_context("spawn").Pool(args.jobs, initializer=_set_worker_robot, initargs=(text,))
        finished = pool.imap(_retarget_to_file, jobs)
    failures = []
    try:
        for number, row in enumerate(finished, start=1):
            if "error" in row:
                failures.append(row)
                print(f"[{number}/{len(chosen)}] {row['clip']}: FAILED: {row['error']}", file=sys.stderr, flush=True)
                continue
            rows.append(row)
            print(f"[{number}/{len(chosen)}] {row['clip']}: {metrics.one_line(row)}", flush=True)
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
    failed = out_dir / "failures.csv"
    if failures:
        out_dir.mkdir(parents=True, exist_ok=True)
        with failed.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["clip", "error"])
            writer.writeheader()
            writer.writerows(failures)
    elif args.all and failed.exists():
        failed.unlink()
    if not rows:
        raise SystemExit(f"FATAL: none of the {len(chosen)} clip(s) could be retargeted; see {failed}")
    summary = out_dir / "metrics.csv"
    metrics.write_csv(rows, summary, merge=not args.all)
    print(f"wrote {len(rows)} reference motion(s) to {out_dir} and the metrics to {summary}")
    if failures:
        print(f"FATAL: {len(failures)} clip(s) failed; listed in {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError) as error:
        print(f"FATAL: {error}", file=sys.stderr)
        raise SystemExit(1)
