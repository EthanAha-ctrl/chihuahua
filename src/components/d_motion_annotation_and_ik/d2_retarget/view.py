"""Play retargeted motions: the robot with the animal it follows drawn over it.

    uv run python -m src.components.d_motion_annotation_and_ik.d2_retarget.view artifacts/retarget/mann

Given a folder, the window plays its clips one after another by itself; given a file, it
starts there and goes on through the file's folder. Right and left arrows change clip, space
pauses, comma and period step a frame while paused, R restarts the clip.

The scene is light: white sky, pale floor. The recorded skeleton is drawn in it at the robot's
size (one scale for the whole animal), as retargeting tools commonly do. `--offset 0 0.3` moves
it aside for a side-by-side view. The small spheres are the points the robot was asked to reach: feet red
while they rest on the ground and orange while they swing, hips blue, knees and ankles grey,
head green. `--gif PATH` records the whole motion and `--image PATH` writes still frames,
both without opening a window.
"""

from __future__ import annotations

import argparse
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable

import mujoco
import numpy as np

from . import retarget
from .keypoints import LEGS, SKELETONS
from .source import CONTACT, scaled_skeleton

COLOURS = {"hip": (0.2, 0.4, 0.9, 1.0), "knee": (0.6, 0.6, 0.6, 1.0), "ankle": (0.6, 0.6, 0.6, 1.0),
           "head": (0.2, 0.8, 0.3, 1.0), "foot": (1.0, 0.6, 0.1, 1.0), "resting": (0.9, 0.1, 0.1, 1.0)}
SKELETON_COLOUR = (0.80, 0.10, 0.50, 1.0)
MARKER_RADIUS_M = 0.006
BONE_RADIUS_M = 0.003
CAMERA = {"azimuth": 110.0, "elevation": -12.0, "distance": 0.9}


def light_theme(mjcf: str) -> str:
    """The robot's MJCF with a white sky, a pale endless floor and even lighting.

    Only what is drawn changes; bodies, joints and geometry are those of b's model.
    """
    root = ET.fromstring(mjcf)
    asset = root.find("asset")
    ground = None if asset is None else asset.find("material[@name='ground']")
    floor = root.find("worldbody/geom[@name='ground']")
    if asset is None or ground is None or floor is None:
        raise ValueError("the robot model has no ground material or ground plane to restyle")
    ground.set("rgba", "0.95 0.96 0.97 1")
    ground.set("reflectance", "0")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1="1 1 1", rgb2="0.94 0.96 0.98",
                  width="64", height="64")
    floor.set("size", "0 0 0.02")  # endless, so the floor does not end under a travelling robot
    for light in root.findall("worldbody/light"):
        # From above and a little behind the camera, the same everywhere the robot goes; its
        # shadow shows which feet are on the floor.
        light.set("directional", "true")
        light.set("dir", "0.2 0.3 -1")
        light.set("diffuse", "0.40 0.40 0.40")
        light.set("specular", "0 0 0")
        light.set("castshadow", "true")
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", ambient="0.50 0.50 0.50", diffuse="0.20 0.20 0.20", specular="0 0 0")
    ET.SubElement(visual, "rgba", haze="1 1 1 1", fog="1 1 1 1")
    ET.SubElement(visual, "quality", shadowsize="4096")
    return ET.tostring(root, encoding="unicode")


def load(path: Path, model: mujoco.MjModel) -> dict:
    with np.load(path, allow_pickle=False) as stored:
        motion = {key: stored[key] for key in stored.files}
    if motion["qpos"].shape[1] != model.nq:
        raise ValueError(f"{path} holds {motion['qpos'].shape[1]} coordinates; the robot model has {model.nq}")
    return motion


def load_skeleton(motion: dict) -> tuple[np.ndarray, tuple]:
    """The recorded animal of this motion at the robot's size, and the joint pairs to connect."""
    dataset, source = str(motion["dataset"]), str(motion["source"])
    names = [name for name in retarget.clip_names(dataset) if Path(name).name == source]
    if len(names) != 1:
        raise ValueError(f"the source clip {source} of {dataset} was found {len(names)} times")
    clip = retarget.read_clip(dataset, names[0])
    xyz = scaled_skeleton(clip, SKELETONS[dataset], float(motion["scale"]))
    if len(xyz) != len(motion["qpos"]):
        raise ValueError(f"{source} has {len(xyz)} frames; the retargeted motion has {len(motion['qpos'])}")
    return xyz, clip.edges


def add_sphere(scene: mujoco.MjvScene, position: np.ndarray, radius: float, colour: tuple) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0.0, 0.0]),
                        position, np.eye(3).ravel(), np.array(colour, dtype=np.float32))
    scene.ngeom += 1


def add_bone(scene: mujoco.MjvScene, start: np.ndarray, end: np.ndarray, colour: tuple) -> None:
    if scene.ngeom >= scene.maxgeom or np.linalg.norm(end - start) < 1.0e-6:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                        np.array(colour, dtype=np.float32))
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, BONE_RADIUS_M, start, end)
    scene.ngeom += 1


class Overlay:
    def __init__(self, motion: dict, skeleton: tuple[np.ndarray, tuple] | None, targets: bool, offset: np.ndarray):
        self.motion = motion
        self.skeleton = skeleton
        self.targets = targets
        self.offset = offset
        self.target_names = [str(name) for name in motion["target_names"]]

    def draw(self, scene: mujoco.MjvScene, frame: int) -> None:
        if self.skeleton is not None:
            xyz, edges = self.skeleton
            for first, second in edges:
                add_bone(scene, xyz[frame, first] + self.offset, xyz[frame, second] + self.offset, SKELETON_COLOUR)
        if not self.targets:
            return
        for column, name in enumerate(self.target_names):
            if self.motion["target_weights"][frame, column] <= 0.0:
                continue
            part = name.rsplit("_", 1)[-1]
            colour = COLOURS[part]
            if part == "foot" and self.motion["foot_contact"][frame, LEGS.index(name[:-len("_foot")])] == CONTACT:
                colour = COLOURS["resting"]
            add_sphere(scene, self.motion["target_positions"][frame, column], MARKER_RADIUS_M, colour)


def follow(camera: mujoco.MjvCamera, data: mujoco.MjData, offset: np.ndarray) -> None:
    camera.lookat[:] = (*(data.subtree_com[1][:2] + 0.5 * offset[:2]), 0.12)


def offscreen_frames(model: mujoco.MjModel, motion: dict, overlay: Overlay, frames: Iterable[int],
                     width: int, height: int) -> list[np.ndarray]:
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation = CAMERA["azimuth"], CAMERA["elevation"]
    camera.distance = CAMERA["distance"] + float(np.linalg.norm(overlay.offset))
    model.vis.global_.offwidth, model.vis.global_.offheight = max(width, model.vis.global_.offwidth), max(height, model.vis.global_.offheight)
    pictures = []
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for frame in frames:
            data.qpos[:] = motion["qpos"][frame]
            mujoco.mj_forward(model, data)
            follow(camera, data, overlay.offset)
            renderer.update_scene(data, camera)
            overlay.draw(renderer.scene, frame)
            pictures.append(renderer.render().copy())
    return pictures


def write_image(model: mujoco.MjModel, motion: dict, overlay: Overlay, frames: list[int], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pictures = offscreen_frames(model, motion, overlay, frames, 600, 480)
    figure, axes = plt.subplots(1, len(frames), figsize=(5 * len(frames), 4), squeeze=False)
    for axis, frame, picture in zip(axes[0], frames, pictures):
        axis.imshow(picture)
        axis.set_title(f"frame {frame}  t = {frame / float(motion['fps']):.2f} s")
        axis.axis("off")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=110)
    plt.close(figure)


def write_gif(model: mujoco.MjModel, motion: dict, overlay: Overlay, path: Path, gif_fps: float) -> None:
    from PIL import Image

    fps = float(motion["fps"])
    if gif_fps <= 0.0:
        raise ValueError("--gif-fps must be positive")
    # The motion is shown at its own speed: frames are dropped, not slowed down.
    stride = max(int(round(fps / gif_fps)), 1)
    frames = list(range(0, len(motion["qpos"]), stride))
    pictures = [Image.fromarray(picture) for picture in offscreen_frames(model, motion, overlay, frames, 640, 480)]
    path.parent.mkdir(parents=True, exist_ok=True)
    pictures[0].save(path, save_all=True, append_images=pictures[1:], duration=int(round(1000.0 * stride / fps)), loop=0)


# Key codes of the window (GLFW).
KEY_SPACE, KEY_COMMA, KEY_PERIOD, KEY_R, KEY_RIGHT, KEY_LEFT = 32, 44, 46, 82, 262, 263
KEYS_HELP = "right/left: next/previous clip   space: pause   , .: step a frame   R: restart clip"


class Playlist:
    """Which clip and which frame are on show; clips follow one another by themselves.

    A clip that reaches its end gives way to the next one, and the last to the first. Keys ask
    for a change; the change is made by `tick`, in the loop that draws, so that a clip is never
    replaced while it is being drawn.
    """

    def __init__(self, paths: list[Path], start: int, loader, repeat: bool = False):
        if not paths:
            raise ValueError("there is no retargeted motion to play")
        self.paths = paths
        self.loader = loader   # path -> (motion, overlay)
        self.repeat = repeat   # stay on one clip instead of moving on at its end
        self.index = start
        self.frame = 0
        self.paused = False
        self._jump = 0         # clips to move by, asked for by a key
        self._step = 0         # frames to move by while paused
        self._restart = False
        self.motion, self.overlay = loader(paths[start])

    def key(self, code: int) -> None:
        if code == KEY_RIGHT:
            self._jump += 1
        elif code == KEY_LEFT:
            self._jump -= 1
        elif code == KEY_SPACE:
            self.paused = not self.paused
        elif code == KEY_PERIOD:
            self._step += 1
        elif code == KEY_COMMA:
            self._step -= 1
        elif code == KEY_R:
            self._restart = True

    @property
    def frame_count(self) -> int:
        return len(self.motion["qpos"])

    def _show(self, index: int) -> None:
        self.index = index % len(self.paths)
        self.motion, self.overlay = self.loader(self.paths[self.index])
        self.frame = 0

    def tick(self) -> None:
        """Move on by one drawn frame."""
        if self._jump:
            jump, self._jump = self._jump, 0
            self._show(self.index + jump)
            return
        if self._restart:
            self._restart = False
            self.frame = 0
            return
        if self.paused:
            step, self._step = self._step, 0
            self.frame = int(np.clip(self.frame + step, 0, self.frame_count - 1))
            return
        self._step = 0
        if self.frame + 1 < self.frame_count:
            self.frame += 1
        elif self.repeat or len(self.paths) == 1:
            self.frame = 0
        else:
            self._show(self.index + 1)

    def label(self) -> tuple[str, str]:
        seconds = self.frame / float(self.motion["fps"])
        state = "paused" if self.paused else "playing"
        return (f"{self.index + 1}/{len(self.paths)}  {self.paths[self.index].stem}",
                f"frame {self.frame + 1}/{self.frame_count}  {seconds:.2f} s  {state}")


def play(model: mujoco.MjModel, playlist: Playlist) -> None:
    import mujoco.viewer

    data = mujoco.MjData(model)
    print(KEYS_HELP)
    with mujoco.viewer.launch_passive(model, data, key_callback=playlist.key,
                                      show_left_ui=False, show_right_ui=False) as window:
        window.cam.azimuth, window.cam.elevation = CAMERA["azimuth"], CAMERA["elevation"]
        shown = None
        while window.is_running():
            started = time.monotonic()
            if shown != playlist.index:
                shown = playlist.index
                print(f"[{playlist.index + 1}/{len(playlist.paths)}] {playlist.paths[playlist.index].name}", flush=True)
                window.cam.distance = CAMERA["distance"] + float(np.linalg.norm(playlist.overlay.offset))
            data.qpos[:] = playlist.motion["qpos"][playlist.frame]
            mujoco.mj_forward(model, data)
            with window.lock():
                follow(window.cam, data, playlist.overlay.offset)
                window.user_scn.ngeom = 0
                playlist.overlay.draw(window.user_scn, playlist.frame)
            window.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, *playlist.label()))
            window.sync()
            dt = 1.0 / float(playlist.motion["fps"])
            playlist.tick()
            time.sleep(max(0.0, dt - (time.monotonic() - started)))


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Play a retargeted motion with the recorded animal drawn over the robot.")
    parser.add_argument("motion", type=Path,
                        help="A .npz written by retarget, or a folder of them. In a window, play goes on "
                             "through the folder by itself, from this file onward.")
    parser.add_argument("--repeat", action="store_true", help="Stay on one clip instead of moving on at its end.")
    parser.add_argument("--offset", type=float, nargs=2, default=(0.0, 0.0), metavar=("X", "Y"),
                        help="Move the recorded skeleton this far over the ground, in metres; 0 0 overlays it.")
    parser.add_argument("--no-skeleton", action="store_true", help="Do not draw the recorded skeleton.")
    parser.add_argument("--no-targets", action="store_true", help="Do not draw the target points.")
    parser.add_argument("--gif", type=Path, help="Record the whole motion to this GIF instead of opening a window.")
    parser.add_argument("--gif-fps", type=float, default=20.0, help="Frame rate of the GIF.")
    parser.add_argument("--image", type=Path, help="Write still frames to this picture instead of opening a window.")
    parser.add_argument("--frames", type=int, nargs="+", help="With --image: the frames to draw; default five, evenly spaced.")
    args = parser.parse_args(argv)
    mjcf = retarget.robot_mjcf()
    robot = retarget.load_robot(mjcf)
    model = mujoco.MjModel.from_xml_string(light_theme(mjcf))
    offset = np.array([*args.offset, 0.0])

    def open_clip(path: Path) -> tuple[dict, Overlay]:
        motion = load(path, model)
        if str(motion["geometry_stamp"]) != robot.geometry_stamp:
            raise ValueError(f"{path} was retargeted to another robot geometry; retarget it again")
        skeleton = None if args.no_skeleton else load_skeleton(motion)
        return motion, Overlay(motion, skeleton, not args.no_targets, offset)

    if not args.gif and not args.image:
        folder = args.motion if args.motion.is_dir() else args.motion.parent
        paths = sorted(folder.glob("*.npz"))
        if not paths:
            raise FileNotFoundError(f"no retargeted motion (.npz) in {folder}")
        if not args.motion.exists():
            raise FileNotFoundError(f"no such retargeted motion: {args.motion}")
        start = 0 if args.motion.is_dir() else [path.name for path in paths].index(args.motion.name)
        play(model, Playlist(paths, start, open_clip, repeat=args.repeat))
        return 0
    if args.motion.is_dir():
        raise ValueError("--gif and --image take one .npz file, not a folder")
    motion, overlay = open_clip(args.motion)
    if args.gif:
        write_gif(model, motion, overlay, args.gif, args.gif_fps)
        print(f"wrote {args.gif}")
    if args.image:
        count = len(motion["qpos"])
        write_image(model, motion, overlay, args.frames or [int(i) for i in np.linspace(0, count - 1, 5)], args.image)
        print(f"wrote {args.image}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError) as error:
        print(f"FATAL: {error}", file=sys.stderr)
        raise SystemExit(1)
