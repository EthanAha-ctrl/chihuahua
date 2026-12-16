"""What the dense latent of a checkpoint of pretrain.py holds at each position, beyond its top three components.

    python dense_probe.py --checkpoint <run>/checkpoint.pt --out <dir> --cache <dir> [--imagenette <imagenette2-320>]
                          [--clips <data root>] [--references regnetx vjepa21 dinov3] [--gpu 0]

The image sets, the 64 images per set and the dense latents of the reference encoders are those of
compare_encoders.py, which has to be run first with the same --cache; all the encoders give a 24 x 24 grid at 384.
The sets read here are `imagenette` (two equal frames) and `video_pairs` (a frame and the frame that precedes it).

Linear probe. For every encoder, a ridge regression reads its latent at one position and predicts, at the same
position, (a) the mean colour of the 16 x 16 pixels of the cell, (b) the top 16 principal components of the dense
latent of each reference encoder. The regression is fitted on 48 images and scored on the other 16, four folds; the
score is R^2 over all the dimensions of the target. The latent is standardized per channel and the penalty is 0.01
times the mean eigenvalue of its covariance. A region that the top components of a latent do not show but that a
linear read-out recovers is present in directions of lower variance.

Statistics of the dense latent, per encoder: the share of its variance that lies within an image (the rest lies
between the means of the images), the share of that within-image variance held by the top 3 and the top 12 principal
components, the participation ratio of the within-image spectrum, and the cosine similarity between the latents of
horizontally adjacent cells after the mean of the image is removed (high for a latent that is constant over a region,
low for one that marks edges).

The script writes dense_probe.md, dense_probe.json and, per set, components_<set>.png: for the checkpoint and its
initialization, principal components 1-3, 4-6, 7-9 and 10-12 of the dense latent as red, green, blue.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from compare_encoders import LABELS, imagenette, load_ours, video_frames

FOLDS = 4
TARGET_COMPONENTS = 16
PENALTY = 0.01
SHOWN = [0, 9, 18, 27, 36, 45, 54, 63]
TRIPLES = [0, 3, 6, 9]


def principal(x: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Projections of the rows of x (M, C) on its top `count` principal components, and all the eigenvalues."""
    centred = torch.from_numpy(x).double().cuda()
    centred = centred - centred.mean(dim=0)
    values, vectors = torch.linalg.eigh(centred.T @ centred / len(centred))
    order = torch.argsort(values, descending=True)
    return (centred @ vectors[:, order[:count]]).cpu().numpy(), values[order].clamp(min=0).cpu().numpy()


def ridge_r2(source: np.ndarray, target: np.ndarray) -> float:
    """source (N, H, W, C), target (N, H, W, T); folds over the images."""
    images = len(source)
    scores = []
    for fold in range(FOLDS):
        held = np.arange(images) % FOLDS == fold
        x = torch.from_numpy(source[~held]).double().cuda().flatten(0, 2)
        y = torch.from_numpy(target[~held]).double().cuda().flatten(0, 2)
        xt = torch.from_numpy(source[held]).double().cuda().flatten(0, 2)
        yt = torch.from_numpy(target[held]).double().cuda().flatten(0, 2)
        mean, std = x.mean(dim=0), x.std(dim=0)
        if bool((std == 0).any()):
            raise RuntimeError(f"{int((std == 0).sum())} channels of the latent are constant over the training images")
        x, xt = (x - mean) / std, (xt - mean) / std
        centre = y.mean(dim=0)
        gram = x.T @ x / len(x)
        penalty = PENALTY * gram.diagonal().mean()
        weights = torch.linalg.solve(gram + penalty * torch.eye(len(gram), dtype=gram.dtype, device=gram.device),
                                     x.T @ (y - centre) / len(x))
        residual = yt - centre - xt @ weights
        scores.append(1.0 - float(residual.square().sum() / (yt - centre).square().sum()))
    return float(np.mean(scores))


def statistics(maps: np.ndarray) -> dict:
    flat = maps.reshape(len(maps), -1, maps.shape[-1]).astype(np.float64)
    total = flat.reshape(-1, flat.shape[-1]).var(axis=0).sum()
    inside = flat - flat.mean(axis=1, keepdims=True)  # the mean of each image removed
    _, values = principal(inside.reshape(-1, inside.shape[-1]), 1)
    grid = inside.reshape(maps.shape)
    left, right = grid[:, :, :-1], grid[:, :, 1:]
    cosine = (left * right).sum(-1) / (np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1))
    return {"within_image": float(values.sum() / total), "top3": float(values[:3].sum() / values.sum()),
            "top12": float(values[:12].sum() / values.sum()),
            "participation_ratio": float(values.sum() ** 2 / (values ** 2).sum()),
            "adjacent_cosine": float(cosine.mean())}


def cell_colour(images: np.ndarray, grid: int) -> np.ndarray:
    n, side = len(images), images.shape[1]
    cell = side // grid
    return images.reshape(n, grid, cell, grid, cell, 3).astype(np.float64).mean(axis=(2, 4)) / 255.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache", required=True, help="the --cache of compare_encoders.py")
    parser.add_argument("--imagenette", help="the directory imagenette2-320")
    parser.add_argument("--clips", help="data root written by prepare_clips.sh")
    parser.add_argument("--datasets", nargs="+", help="directories of the data root whose held-out videos are read; "
                                                      "all of them by default")
    parser.add_argument("--references", nargs="+", default=["regnetx", "vjepa21", "dinov3"],
                        choices=["regnetx", "vjepa21", "dinov3"])
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if not args.imagenette and not args.clips:
        raise SystemExit("give --imagenette, --clips, or both")
    torch.cuda.set_device(args.gpu)
    device = torch.device("cuda", args.gpu)
    out, cache = Path(args.out), Path(args.cache)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    sets = {}  # name -> (images, the second frame of the input)
    if args.imagenette:
        images = imagenette(Path(args.imagenette))[0]
        sets["imagenette"] = (images, images)
    if args.clips:
        sets["video_pairs"] = video_frames(Path(args.clips), cache, args.datasets)

    dense = {s: {} for s in sets}
    for s, (images, earlier) in sets.items():
        digest = hashlib.sha1(images.numpy().tobytes() + earlier.numpy().tobytes()).hexdigest()
        for name in args.references:
            file = cache / f"{s}_{name}.npz"
            if not file.exists():
                raise SystemExit(f"{file} is missing; run compare_encoders.py with --cache {cache} and {name}")
            stored = np.load(file)
            if str(stored["digest"]) != digest:
                raise SystemExit(f"{file} was computed on other images")
            dense[s][name] = stored["dense"]
    for name in ("ours", "control"):
        encode, _ = load_ours(checkpoint, name == "ours", device)
        for s, (images, earlier) in sets.items():
            picks = torch.from_numpy(np.linspace(0, len(images) - 1, 64).astype(int))
            with torch.no_grad():
                maps = [encode(images[picks[i:i + 16]].to(device), earlier[picks[i:i + 16]].to(device)).cpu()
                        for i in range(0, 64, 16)]
            dense[s][name] = torch.cat(maps).numpy()
        del encode
        torch.cuda.empty_cache()

    names = ["ours", "control"] + args.references
    numbers = {"checkpoint": str(args.checkpoint), "step": checkpoint["step"]}
    text = [f"# Dense latent, checkpoint at step {checkpoint['step']}"]
    for s, (images, _) in sets.items():
        picks = np.linspace(0, len(images) - 1, 64).astype(int)
        shown_images = images[picks].numpy()
        grid = dense[s]["ours"].shape[1]
        for name in names:
            if dense[s][name].shape[:3] != (64, grid, grid):
                raise RuntimeError(f"{s}, {name}: dense latent of shape {dense[s][name].shape}")
        targets = {"colour": cell_colour(shown_images, grid)}
        for name in args.references:
            maps = dense[s][name]
            projections, _ = principal(maps.reshape(-1, maps.shape[-1]), TARGET_COMPONENTS)
            targets[name] = projections.reshape(64, grid, grid, TARGET_COMPONENTS)
        probe = {name: {t: None if t == name else ridge_r2(dense[s][name], targets[t]) for t in targets}
                 for name in names}
        stats = {name: statistics(dense[s][name]) for name in names}
        numbers[s] = {"probe_r2": probe, "statistics": stats,
                      "channels": {name: int(dense[s][name].shape[-1]) for name in names}}

        heads = ["mean colour of the cell"] + [f"{LABELS[t]}, top {TARGET_COMPONENTS} components"
                                               for t in args.references]
        text += ["", f"## {s}", "", f"Linear probe per position, R^2 on held-out images ({FOLDS} folds over 64 images)",
                 "", "| latent read | channels | " + " | ".join(heads) + " |", "| --- |" + " --- |" * (len(heads) + 1)]
        for name in names:
            cells = ["—" if probe[name][t] is None else f"{probe[name][t]:.3f}" for t in targets]
            text.append(f"| {LABELS[name]} | {dense[s][name].shape[-1]} | " + " | ".join(cells) + " |")
        text += ["", "Statistics of the dense latent", "",
                 "| encoder | variance within an image | of which top 3 components | top 12 | participation ratio | "
                 "cosine of adjacent cells |", "| --- | --- | --- | --- | --- | --- |"]
        for name in names:
            v = stats[name]
            text.append(f"| {LABELS[name]} | {v['within_image']:.3f} | {v['top3']:.3f} | {v['top12']:.3f} | "
                        f"{v['participation_ratio']:.1f} | {v['adjacent_cosine']:.3f} |")

        columns = [(name, first) for name in ("ours", "control") for first in TRIPLES]
        fig, axes = plt.subplots(len(SHOWN), 1 + len(columns), figsize=(1.9 * (1 + len(columns)), 1.9 * len(SHOWN)),
                                 dpi=120)
        for column, (name, first) in enumerate(columns):
            maps = dense[s][name]
            projections, _ = principal(maps.reshape(-1, maps.shape[-1]), TRIPLES[-1] + 3)
            projections = projections[:, first:first + 3]
            low, high = np.percentile(projections, [1, 99], axis=0)
            colours = np.clip((projections - low) / (high - low), 0.0, 1.0).reshape(64, grid, grid, 3)
            for row, index in enumerate(SHOWN):
                axes[row, column + 1].imshow(colours[index], interpolation="nearest")
                axes[row, column + 1].axis("off")
            axes[0, column + 1].set_title(f"{LABELS[name]}\ncomponents {first + 1}-{first + 3}", fontsize=7)
        for row, index in enumerate(SHOWN):
            axes[row, 0].imshow(shown_images[index])
            axes[row, 0].axis("off")
        axes[0, 0].set_title("input", fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"components_{s}.png")
        plt.close(fig)

    (out / "dense_probe.md").write_text("\n".join(text) + "\n")
    (out / "dense_probe.json").write_text(json.dumps(numbers, indent=2))
    print("\n".join(text), flush=True)


if __name__ == "__main__":
    main()
