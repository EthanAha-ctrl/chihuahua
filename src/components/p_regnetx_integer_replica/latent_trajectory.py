"""The trajectory of the pooled latent along a continuous video, in its top two principal components.

    python latent_trajectory.py --checkpoint <run>/checkpoint.pt --video <768x768 mp4> --out <dir>
                                [--start 1] [--seconds 60] [--warmup 1] [--gpu 0] [--fps 15]

Follows the visualization of Ren et al. (2026), "The Content-Geometry Tradeoff in World Models": the camera beside
the latent of every frame in the leading principal components, here two. The encoder runs over the video at the
resolution of the global view (384), the recurrence z(t) = gamma z(t-1) + (1 - gamma) g(t) runs without a reset over
the whole segment after a warm-up from z = 0 that is left out, z(t) is averaged over the 24 x 24 positions, and the principal components are fitted on the
segment itself. The same is done for the encoder at its initialization, as the control.

Two numbers of the paper accompany each trajectory. Jaggedness J: the length of the path of the pooled latent over
its length after a moving average of SMOOTH frames; a smooth path gives J near 1. Effective dimension: the
participation ratio of the covariance of the pooled latent.

Writes trajectory.png (the two trajectories coloured by time, with sampled frames) and trajectory.mp4 (the camera
beside the trained trajectory in two and in three principal components, the current frame marked), and trajectory.json with the numbers.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import LineCollection

from dyt_regnet import DyTRegNetXEncoder
from nf_regnet import NFRegNetXEncoder
from pretrain import FRAME_SIDE, GLOBAL_SIDE, MEAN, STD
from pretrain_loss import DT0, LossConfig

SMOOTH = 9  # frames of the moving average of the jaggedness
CHUNK = 64  # frames decoded and encoded at a time


def probe_rate(video: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                          "-of", "default=nw=1:nk=1", str(video)], capture_output=True, text=True, check=True)
    numerator, denominator = out.stdout.split()[0].split("/")
    return float(numerator) / float(denominator)


def frames_of(video: Path, start: float, seconds: float):
    """Yields uint8 arrays (n, 768, 768, 3), n <= CHUNK, of the segment, decoded by ffmpeg."""
    size = FRAME_SIDE * FRAME_SIDE * 3
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(seconds), "-i", str(video),
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    while True:
        data = proc.stdout.read(size * CHUNK)
        if not data:
            break
        if len(data) % size:
            raise RuntimeError(f"{video}: ffmpeg returned a partial frame; is the video {FRAME_SIDE} x {FRAME_SIDE}?")
        yield np.frombuffer(data, np.uint8).reshape(-1, FRAME_SIDE, FRAME_SIDE, 3)
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed on {video}")


def make_encoder(args: dict, device: torch.device) -> torch.nn.Module:
    if args["norm"] == "nf":
        encoder = NFRegNetXEncoder(args["width"])
    else:
        encoder = DyTRegNetXEncoder(args["width"], placement=args["norm"].removeprefix("dyt_"),
                                    attention=args.get("attention", 0), stage4=args.get("stage4_width", 912))
    return encoder.to(device).to(memory_format=torch.channels_last).eval()


@torch.no_grad()
def pooled_latents(encoders: dict[str, torch.nn.Module], video: Path, start: float, seconds: float, dt: float,
                   gamma_max: float, device: torch.device
                   ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """Returns, per encoder, the pooled z and the pooled gate relative to its upper bound, (T, D) and (T,), and the
    frames at a small size for display, (T, 192, 192, 3)."""
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1) * 255.0
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1) * 255.0
    state = {name: None for name in encoders}
    pooled = {name: [] for name in encoders}
    gates = {name: [] for name in encoders}
    previous, small = None, []
    for chunk in frames_of(video, start, seconds):
        frames = torch.from_numpy(chunk.copy()).to(device).permute(0, 3, 1, 2).float()
        small.append(F.interpolate(frames, size=192, mode="bilinear", antialias=True).permute(0, 2, 3, 1)
                     .round().clamp(0, 255).byte().cpu().numpy())
        frames = F.interpolate(frames, size=GLOBAL_SIDE, mode="bilinear", antialias=True, align_corners=False)
        frames = (frames - mean) / std
        if previous is None:  # the first frame has no predecessor; it only serves as one
            previous, frames, small[-1] = frames[:1], frames[1:], small[-1][1:]
            if not len(frames):
                continue
        earlier = torch.cat([previous, frames[:-1]])
        previous = frames[-1:]
        pairs = torch.cat([frames, earlier], dim=1).contiguous(memory_format=torch.channels_last)
        for name, encoder in encoders.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                head = encoder(pairs)
            g, a = head.float().permute(0, 2, 3, 1).chunk(2, dim=-1)
            gamma = (gamma_max * torch.sigmoid(a)).pow(dt / DT0)
            z = torch.zeros_like(g[0]) if state[name] is None else state[name]
            for t in range(g.shape[0]):
                z = gamma[t] * z + (1.0 - gamma[t]) * g[t]
                pooled[name].append(z.mean(dim=(0, 1)))
            state[name] = z
            gates[name].append((gamma / gamma_max ** (dt / DT0)).mean(dim=(1, 2, 3)))
    if previous is None:
        raise RuntimeError(f"{video}: no frame in the segment")
    return ({name: torch.stack(v).cpu().numpy() for name, v in pooled.items()},
            {name: torch.cat(v).cpu().numpy() for name, v in gates.items()}, np.concatenate(small))


def principal(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Projection on the top three principal components, the fraction of variance of each, the participation
    ratio."""
    centred = x - x.mean(axis=0)
    _, s, vt = np.linalg.svd(centred, full_matrices=False)
    variance = s ** 2
    return centred @ vt[:3].T, variance[:3] / variance.sum(), float(variance.sum() ** 2 / (variance ** 2).sum())


def jaggedness(x: np.ndarray) -> float:
    kernel = np.ones(SMOOTH) / SMOOTH
    smooth = np.stack([np.convolve(x[:, d], kernel, mode="valid") for d in range(x.shape[1])], axis=1)
    inner = x[SMOOTH // 2: len(x) - SMOOTH // 2]  # the same span as the smoothed path
    return float(np.linalg.norm(np.diff(inner, axis=0), axis=1).sum()
                 / np.linalg.norm(np.diff(smooth, axis=0), axis=1).sum())


def coloured_path(ax, xy: np.ndarray, seconds: np.ndarray, alpha: float = 1.0):
    segments = np.stack([xy[:-1], xy[1:]], axis=1)
    lines = LineCollection(segments, cmap="viridis", array=seconds[:-1], linewidths=1.0, alpha=alpha)
    ax.add_collection(lines)
    pad = 0.05 * (xy.max(axis=0) - xy.min(axis=0))
    ax.set_xlim(xy[:, 0].min() - pad[0], xy[:, 0].max() + pad[0])
    ax.set_ylim(xy[:, 1].min() - pad[1], xy[:, 1].max() + pad[1])
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--video", required=True, help="a 768 x 768 clip written by prepare_clips.sh")
    parser.add_argument("--out", required=True)
    parser.add_argument("--start", type=float, default=1.0, help="seconds; at least the warm-up")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--warmup", type=float, default=1.0, help="seconds run before the segment and left out")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--fps", type=int, default=15, help="frame rate of trajectory.mp4, which plays in real time")
    args = parser.parse_args()
    device = torch.device("cuda", args.gpu)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    video = Path(args.video)
    rate = probe_rate(video)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    torch.manual_seed(checkpoint["args"]["seed"])
    control = make_encoder(checkpoint["args"], device)  # at its initialization
    trained = make_encoder(checkpoint["args"], device)
    trained.load_state_dict(checkpoint["encoder"])
    # gamma_max belongs to the model; a checkpoint written before pretrain.py had the option used the default
    gamma_max = checkpoint["args"]["gamma_max"] if "gamma_max" in checkpoint["args"] else LossConfig.gamma_max
    names = {"trained": f"trained, step {checkpoint['step']}", "control": "at initialization (control)"}
    pooled, gates, small = pooled_latents({"trained": trained, "control": control}, video, args.start - args.warmup,
                                          args.seconds + args.warmup, 1.0 / rate, gamma_max, device)
    skip = round(args.warmup * rate)  # the recurrence starts from z = 0; its transient is left out
    if skip >= len(small) - SMOOTH:
        raise SystemExit("the segment is shorter than the warm-up")
    small = small[skip:]
    pooled = {name: x[skip:] for name, x in pooled.items()}
    gates = {name: x[skip:] for name, x in gates.items()}
    count = len(small)
    seconds = np.arange(count) / rate

    numbers, projected = {}, {}
    for name, x in pooled.items():
        projected[name], explained, ratio = principal(x)
        numbers[name] = {"jaggedness": jaggedness(x), "effective_dimension": ratio,
                         "variance_pc1": float(explained[0]), "variance_pc2": float(explained[1]),
                         "gate_mean": float(gates[name].mean())}
    title = {name: f"{names[name]}\nJ = {n['jaggedness']:.2f}, eff. dim {n['effective_dimension']:.1f}, "
                   f"PC1+PC2 {100 * (n['variance_pc1'] + n['variance_pc2']):.0f}% of variance"
             for name, n in numbers.items()}
    (out / "trajectory.json").write_text(json.dumps(
        {"checkpoint": str(args.checkpoint), "video": video.name, "start": args.start, "frames": count,
         "frame_rate": rate, "smooth": SMOOTH, **numbers}, indent=2))

    # the figure: sampled frames above, the two trajectories below
    picks = np.linspace(0, count - 1, 8).astype(int)
    fig = plt.figure(figsize=(13, 7.6), dpi=130)
    grid = fig.add_gridspec(2, 8, height_ratios=[1, 3.6], hspace=0.28)
    for i, pick in enumerate(picks):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(small[pick])
        ax.set_title(f"{seconds[pick]:.0f} s", fontsize=9, color=plt.cm.viridis(pick / max(1, count - 1)))
        ax.axis("off")
    for column, name in enumerate(("trained", "control")):
        ax = fig.add_subplot(grid[1, 4 * column: 4 * column + 4])
        lines = coloured_path(ax, projected[name][:, :2], seconds)
        ax.scatter(*projected[name][picks, :2].T, c=seconds[picks], cmap="viridis", vmin=0, vmax=seconds[-1], s=36,
                   edgecolors="black", linewidths=0.6, zorder=3)
        ax.set_title(title[name], fontsize=10)
        if column == 1:
            fig.colorbar(lines, ax=ax, label="time (s)", fraction=0.046, pad=0.03)
    fig.suptitle(f"Pooled latent along {video.name}, {args.start:.0f} s to {args.start + count / rate:.0f} s",
                 fontsize=11)
    fig.savefig(out / "trajectory.png", bbox_inches="tight")
    plt.close(fig)

    # the animation: the camera beside the two trajectories
    stride = max(1, round(rate / args.fps))
    path = projected["trained"]
    fig = plt.figure(figsize=(14.4, 4.8), dpi=100)
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1.1, 1.25], left=0.01, right=0.99, top=0.86, bottom=0.17,
                            wspace=0.16)
    camera = fig.add_subplot(grid[0])
    image = camera.imshow(small[0])
    camera.axis("off")
    camera.set_title("camera (encoder input)", fontsize=10)
    flat = fig.add_subplot(grid[1])
    coloured_path(flat, path[:, :2], seconds, alpha=0.3)
    flat.set_title("pooled latent, PC1 and PC2", fontsize=10)
    trail_flat, = flat.plot([], [], color="black", linewidth=1.6)
    head_flat = flat.scatter([], [], s=60, c="gold", edgecolors="black", zorder=3)
    solid = fig.add_subplot(grid[2], projection="3d")
    solid.scatter(*path.T, c=seconds, cmap="viridis", s=2, alpha=0.3)
    solid.set_xlabel("PC1")
    solid.set_ylabel("PC2")
    solid.set_zlabel("PC3")
    solid.set_title("pooled latent, PC1 to PC3", fontsize=10)
    trail_solid, = solid.plot([], [], [], color="black", linewidth=1.6)
    head_solid, = solid.plot([], [], [], marker="o", markersize=8, color="gold", markeredgecolor="black")
    fig.suptitle(title["trained"].replace("\n", ": ") + f"; {video.name}", fontsize=10)
    clock = fig.text(0.5, 0.02, "", ha="center", fontsize=10)
    writer = FFMpegWriter(fps=round(rate / stride), codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-crf", "23", "-preset", "slow", "-movflags", "+faststart"])
    with writer.saving(fig, str(out / "trajectory.mp4"), dpi=100):
        for t in range(0, count, stride):
            image.set_data(small[t])
            recent = path[max(0, t - int(2 * rate)): t + 1]  # the last two seconds
            trail_flat.set_data(recent[:, 0], recent[:, 1])
            head_flat.set_offsets(path[t: t + 1, :2])
            trail_solid.set_data_3d(recent[:, 0], recent[:, 1], recent[:, 2])
            head_solid.set_data_3d(path[t: t + 1, 0], path[t: t + 1, 1], path[t: t + 1, 2])
            solid.view_init(elev=22, azim=-60 + 90 * t / count)  # a quarter turn over the segment
            clock.set_text(f"{seconds[t]:.1f} s; colour: time; black: the last two seconds")
            writer.grab_frame()
    plt.close(fig)
    print(json.dumps(numbers, indent=2))


if __name__ == "__main__":
    main()
