"""Watch a policy in simulation, its reference drawn as a translucent green robot.

    uv run python -m src.components.d_motion_annotation_and_ik.d3_labelled_training.play \\
        artifacts/d3/runs/d3_tracking/<run>
    uv run python -m src.components.d_motion_annotation_and_ik.d3_labelled_training.play \\
        artifacts/d3/runs/d3_student/<run> --prompt feet --gif out.gif --seconds 20

The policy runs in the training simulation (one environment, on the GPU); its state is drawn in
b's model with d2's light theme. Clips follow one another by themselves: when one ends, or the
robot fails it, the next clip of the library starts. Keys: right arrow, next clip; space, pause.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from ..d2_retarget.view import CAMERA, light_theme
from . import masked_mimic, tracking
from .evaluate import EVALUATION_PROMPTS, latest_checkpoint, latest_student, run_settings
from .motions import library_path
from .robot import load_robot_model
from .train import D3Runner

GHOST_RGBA = np.array([0.30, 0.75, 0.40, 0.35], dtype=np.float32)
KEY_SPACE, KEY_RIGHT = 32, 262


class Session:
    """The simulation, the policy, and the two poses to draw: robot and reference."""

    def __init__(self, run: Path, checkpoint: Path | None, dataset: str | None, clips: tuple[str, ...],
                 prompt: str | None, device: str = "cuda:0"):
        student_file = run / "d3_student.json"
        is_student = student_file.exists()
        settings = (json.loads(student_file.read_text(encoding="utf-8")) if is_student
                    else run_settings(run, None, None))
        dataset = dataset or settings["dataset"]
        clips = clips or (() if dataset != settings["dataset"] else tuple(settings.get("clips", ())))
        if is_student:
            prompt = prompt or "all"
            cfg = masked_mimic.make_env_cfg(library_path(dataset), clips, settings["gains"], settings["action_scale"],
                                            1, play=True, fixed=EVALUATION_PROMPTS[prompt])
        else:
            if prompt is not None:
                raise ValueError("--prompt is for student runs")
            cfg = tracking.make_env_cfg(library_path(dataset), clips, settings["gains"], settings["action_scale"], 1,
                                        play=True)
        cfg.commands["motion"].sampling_mode = "sequential"
        self.env = ManagerBasedRlEnv(cfg=cfg, device=device)
        self.wrapped = RslRlVecEnvWrapper(self.env, clip_actions=tracking.make_rl_cfg().clip_actions)
        if is_student:
            state = torch.load(checkpoint or latest_student(run), map_location=device)
            dims = state["dims"]
            model = masked_mimic.MaskedMimicStudent(dims["student"], dims["privileged"], dims["prompt"],
                                                    dims["action"]).to(device)
            model.load_state_dict(state["student"])
            model.eval()
            self.policy = lambda obs: model.act(obs["student"], obs["prompt"])
        else:
            runner = D3Runner(self.wrapped, asdict(tracking.make_rl_cfg()), device=device)
            runner.load(str(checkpoint or latest_checkpoint(run)), map_location=device)
            self.policy = runner.get_inference_policy(device=device)
        self.command = self.env.command_manager.get_term("motion")
        self.robot = self.env.scene["robot"]
        self.obs = self.wrapped.get_observations()
        # b's frame has its ground one foot radius below zero; the training scene has it at zero.
        self.lift = load_robot_model().ground_height_m
        self.title = f"{'student, prompt ' + prompt if is_student else 'teacher'}"

    def step(self) -> bool:
        """One control step; True when a new clip started."""
        with torch.no_grad():
            self.obs, _, dones, _ = self.wrapped.step(self.policy(self.obs))
        return bool(dones[0])

    def next_clip(self) -> None:
        self.env.reset(env_ids=torch.tensor([0], device=self.env.device))
        self.obs = self.wrapped.get_observations()

    def robot_qpos(self) -> np.ndarray:
        qpos = self.env.sim.data.qpos[0].cpu().numpy().astype(np.float64)
        qpos[:3] -= self.env.scene.env_origins[0].cpu().numpy()
        qpos[2] += self.lift
        return qpos

    def reference_qpos(self) -> np.ndarray:
        command = self.command
        qpos = np.empty(7 + command.joint_pos.shape[1])
        qpos[:3] = command.motion_body_pos_w[command.frame[0], 0].cpu().numpy()
        qpos[2] += self.lift
        qpos[3:7] = command.motion_body_quat_w[command.frame[0], 0].cpu().numpy()
        qpos[7:] = command.joint_pos[0].cpu().numpy()
        return qpos

    def label(self) -> tuple[str, str]:
        command = self.command
        clip = int(command.clip_ids[0])
        return (f"{self.title}\nclip {clip + 1}/{len(command.clip_names)}",
                f"\n{command.clip_names[clip]}\n{int(command.time_steps[0]) * self.env.step_dt:.2f} s")


def add_ghost(model: mujoco.MjModel, ghost: mujoco.MjData, scene: mujoco.MjvScene) -> None:
    first = scene.ngeom
    mujoco.mjv_addGeoms(model, ghost, mujoco.MjvOption(), mujoco.MjvPerturb(), mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
    for index in range(first, scene.ngeom):
        scene.geoms[index].rgba[:] = GHOST_RGBA


def follow(camera: mujoco.MjvCamera, data: mujoco.MjData) -> None:
    camera.lookat[:] = (*data.subtree_com[1][:2], 0.12)


def render_gif(session: Session, model: mujoco.MjModel, path: Path, seconds: float, fps: float = 25.0) -> None:
    from PIL import Image

    data, ghost = mujoco.MjData(model), mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = CAMERA["azimuth"], CAMERA["elevation"], CAMERA["distance"]
    stride = max(int(round(1.0 / (fps * session.env.step_dt))), 1)
    pictures = []
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        for step in range(int(round(seconds / session.env.step_dt))):
            if step % stride == 0:
                data.qpos[:], ghost.qpos[:] = session.robot_qpos(), session.reference_qpos()
                mujoco.mj_forward(model, data)
                mujoco.mj_forward(model, ghost)
                follow(camera, data)
                renderer.update_scene(data, camera)
                add_ghost(model, ghost, renderer.scene)
                pictures.append(Image.fromarray(renderer.render().copy()))
            if session.step():
                print(f"next clip: {session.label()[1].split()[0]}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    pictures[0].save(path, save_all=True, append_images=pictures[1:],
                     duration=int(round(1000.0 * stride * session.env.step_dt)), loop=0)


def watch(session: Session, model: mujoco.MjModel) -> None:
    import mujoco.viewer

    data, ghost = mujoco.MjData(model), mujoco.MjData(model)
    state = {"paused": False, "skip": False}

    def key(code: int) -> None:
        if code == KEY_SPACE:
            state["paused"] = not state["paused"]
        elif code == KEY_RIGHT:
            state["skip"] = True

    print("right arrow: next clip   space: pause")
    with mujoco.viewer.launch_passive(model, data, key_callback=key, show_left_ui=False,
                                      show_right_ui=False) as window:
        window.cam.azimuth, window.cam.elevation = CAMERA["azimuth"], CAMERA["elevation"]
        window.cam.distance = CAMERA["distance"]
        while window.is_running():
            started = time.monotonic()
            if state["skip"]:
                state["skip"] = False
                session.next_clip()
            elif not state["paused"]:
                session.step()
            data.qpos[:], ghost.qpos[:] = session.robot_qpos(), session.reference_qpos()
            mujoco.mj_forward(model, data)
            mujoco.mj_forward(model, ghost)
            with window.lock():
                follow(window.cam, data)
                window.user_scn.ngeom = 0
                add_ghost(model, ghost, window.user_scn)
            window.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                              *session.label()))
            window.sync()
            time.sleep(max(0.0, session.env.step_dt - (time.monotonic() - started)))


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path, help="Teacher or student run directory.")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dataset", help="Default: the run's.")
    parser.add_argument("--clip", action="append", default=[], help="Only this clip; repeatable.")
    parser.add_argument("--prompt", choices=sorted(EVALUATION_PROMPTS), help="Student runs; default 'all'.")
    parser.add_argument("--gif", type=Path, help="Write a GIF instead of opening a window.")
    parser.add_argument("--seconds", type=float, default=20.0, help="Length of the GIF.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    session = Session(args.run, args.checkpoint, args.dataset, tuple(args.clip), args.prompt)
    model = mujoco.MjModel.from_xml_string(light_theme(load_robot_model().mjcf))
    if args.gif is not None:
        render_gif(session, model, args.gif, args.seconds)
        print(f"wrote {args.gif}")
    else:
        watch(session, model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
