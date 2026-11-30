"""Play a retargeted motion on the robot, with the points it was asked to reach.

    uv run python -m src.components.d_motion_annotation_and_ik.d2_retarget.view artifacts/retarget/mann/D1_007_KAN01_001.npz

Targets are drawn as spheres: feet red while they rest on the ground and orange while they
swing, hips blue, knees and ankles grey, head green. `--image PATH` writes still frames to one
picture without opening a window.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Iterable

import mujoco
import numpy as np

from . import retarget
from .keypoints import LEGS
from .source import CONTACT

COLOURS = {"hip": (0.2, 0.4, 0.9, 1.0), "knee": (0.6, 0.6, 0.6, 1.0), "ankle": (0.6, 0.6, 0.6, 1.0),
           "head": (0.2, 0.8, 0.3, 1.0), "foot": (1.0, 0.6, 0.1, 1.0), "resting": (0.9, 0.1, 0.1, 1.0)}
MARKER_RADIUS_M = 0.006


def load(path: Path, model: mujoco.MjModel) -> dict:
    with np.load(path, allow_pickle=False) as stored:
        motion = {key: stored[key] for key in stored.files}
    if motion["qpos"].shape[1] != model.nq:
        raise ValueError(f"{path} holds {motion['qpos'].shape[1]} coordinates; the robot model has {model.nq}")
    return motion


def draw_targets(scene: mujoco.MjvScene, motion: dict, frame: int) -> None:
    names = [str(name) for name in motion["target_names"]]
    for column, name in enumerate(names):
        if motion["target_weights"][frame, column] <= 0.0 or scene.ngeom >= scene.maxgeom:
            continue
        part = name.rsplit("_", 1)[-1]
        colour = COLOURS[part]
        if part == "foot" and motion["foot_contact"][frame, LEGS.index(name[:-len("_foot")])] == CONTACT:
            colour = COLOURS["resting"]
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([MARKER_RADIUS_M, 0.0, 0.0]), motion["target_positions"][frame, column],
                            np.eye(3).ravel(), np.array(colour, dtype=np.float32))
        scene.ngeom += 1


def write_image(model: mujoco.MjModel, motion: dict, frames: list[int], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 110.0, -12.0, 0.9
    figure, axes = plt.subplots(1, len(frames), figsize=(5 * len(frames), 4), squeeze=False)
    with mujoco.Renderer(model, height=480, width=600) as renderer:
        for axis, frame in zip(axes[0], frames):
            data.qpos[:] = motion["qpos"][frame]
            mujoco.mj_forward(model, data)
            camera.lookat[:] = (*data.subtree_com[1][:2], 0.12)
            renderer.update_scene(data, camera)
            draw_targets(renderer.scene, motion, frame)
            axis.imshow(renderer.render())
            axis.set_title(f"frame {frame}  t = {frame / float(motion['fps']):.2f} s")
            axis.axis("off")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=110)
    plt.close(figure)


def play(model: mujoco.MjModel, motion: dict) -> None:
    import mujoco.viewer

    data = mujoco.MjData(model)
    dt = 1.0 / float(motion["fps"])
    with mujoco.viewer.launch_passive(model, data) as window:
        frame = 0
        while window.is_running():
            started = time.monotonic()
            data.qpos[:] = motion["qpos"][frame]
            mujoco.mj_forward(model, data)
            window.user_scn.ngeom = 0
            draw_targets(window.user_scn, motion, frame)
            window.sync()
            frame = (frame + 1) % len(motion["qpos"])
            time.sleep(max(0.0, dt - (time.monotonic() - started)))


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Play a retargeted motion on the robot.")
    parser.add_argument("motion", type=Path, help="A .npz written by retarget.")
    parser.add_argument("--image", type=Path, help="Write still frames to this picture instead of opening a window.")
    parser.add_argument("--frames", type=int, nargs="+", help="With --image: the frames to draw; default five, evenly spaced.")
    args = parser.parse_args(argv)
    robot = retarget.load_robot()
    motion = load(args.motion, robot.model)
    if str(motion["geometry_stamp"]) != robot.geometry_stamp:
        raise ValueError(f"{args.motion} was retargeted to another robot geometry; retarget it again")
    if args.image:
        count = len(motion["qpos"])
        write_image(robot.model, motion, args.frames or [int(i) for i in np.linspace(0, count - 1, 5)], args.image)
        print(f"wrote {args.image}")
    else:
        play(robot.model, motion)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError) as error:
        print(f"FATAL: {error}", file=sys.stderr)
        raise SystemExit(1)
