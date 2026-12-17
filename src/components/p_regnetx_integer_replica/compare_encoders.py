"""Compare the latent of a checkpoint of pretrain.py with other encoders on still images.

    python compare_encoders.py --checkpoint <run>/checkpoint.pt --out <dir> [--imagenette <imagenette2-320>]
                               [--clips <data root>] [--encoders ours control regnetx vjepa21] [--cache <dir>]
                               [--gpu 0]

Every image is fed at 384 x 384. The checkpoint reads two frames, so a still image is fed as two equal frames; under
the recurrence z(t) = gamma z(t-1) + (1 - gamma) g(t) a still input has z = g, and g is taken as the latent.

Encoders:
    ours      the checkpoint
    control   the same network at its initialization
    regnetx   RegNetX-1.6GF trained with labels on ImageNet (timm, regnetx_016.tv2_in1k)
    vjepa21   V-JEPA 2.1 ViT-B/16 at 384, distilled from ViT-G (torch.hub, facebookresearch/vjepa2); two equal frames
    dinov3    DINOv3 ViT-S/16 (timm, vit_small_patch16_dinov3.lvd1689m; the weights need an accepted licence on
              Hugging Face and HF_TOKEN in the environment)

Image sets: `imagenette`, 50 validation images of each of the 10 classes of Imagenette; `video`, 500 frames spread
over the held-out videos of the data root, each fed as a still image; and `video_pairs`, the same 500 frames, each
with the frame that precedes it in its video. In `video_pairs` the checkpoint reads (frame, preceding frame) as in
training and g is taken as the latent, V-JEPA 2.1 reads the two frames as one tubelet, and the encoders of single
images read the frame alone; the set tells how much of a result on `video` comes from the two equal frames. For each
set the script writes

    pca_<set>.png          the dense latent of sample images, top three principal components as red, green, blue;
                           the components are fitted per encoder over the positions of 64 images of the set
    similarity_<set>.png   per encoder, the matrix of cosine similarities between the pooled, centred latents of all
                           pairs of images (Imagenette in the order of the classes)
    agreement_<set>.md     encoder by encoder: linear CKA of the pooled latents, and the Spearman correlation of the
                           pairwise similarities; for Imagenette also, per encoder, the accuracy of a leave-one-out
                           10-nearest-neighbour classifier and the mean similarity within and between classes
    numbers.json           the same numbers

With both `video` and `video_pairs`, agreement_video_pairs.md also gives, per encoder, the linear CKA between its
latents of the two sets, which hold the same frames.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr

SIDE = 384
PER_CLASS = 50
VIDEO_FRAMES = 500
BATCH = 25
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
LABELS = {"ours": "ours", "control": "ours at initialization", "regnetx": "RegNetX-1.6GF, ImageNet labels",
          "vjepa21": "V-JEPA 2.1 ViT-B", "dinov3": "DINOv3 ViT-S"}


def normalized(images: torch.Tensor) -> torch.Tensor:
    """uint8 (N, H, W, 3) -> float (N, 3, H, W), ImageNet statistics, which all the encoders here use."""
    mean = torch.tensor(MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=images.device).view(1, 3, 1, 1)
    return (images.permute(0, 3, 1, 2).float() / 255.0 - mean) / std


def load_ours(checkpoint: dict, trained: bool, device: torch.device):
    from dyt_regnet import DyTRegNetXEncoder
    from nf_regnet import NFRegNetXEncoder
    args = checkpoint["args"]
    torch.manual_seed(args["seed"])
    if args["norm"] == "nf":
        encoder = NFRegNetXEncoder(args["width"])
    else:
        encoder = DyTRegNetXEncoder(args["width"], placement=args["norm"].removeprefix("dyt_"),
                                    attention=args.get("attention", 0), stage4=args.get("stage4_width", 912))
    if trained:
        encoder.load_state_dict(checkpoint["encoder"])
    encoder = encoder.to(device).to(memory_format=torch.channels_last).eval()

    def dense(images: torch.Tensor, earlier: torch.Tensor) -> torch.Tensor:
        pairs = torch.cat([normalized(images), normalized(earlier)], dim=1).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            head = encoder(pairs)
        return head.float().permute(0, 2, 3, 1)[..., :args["width"]]  # g

    return dense, None


def load_regnetx(device: torch.device):
    import timm
    model = timm.create_model("regnetx_016.tv2_in1k", pretrained=True, features_only=True, out_indices=(3, 4))
    model = model.to(device).eval()
    last = {}

    def dense(images: torch.Tensor, earlier: torch.Tensor) -> torch.Tensor:  # stride 16, 24 x 24 x 408
        stage3, stage4 = model(normalized(images))
        last["pooled"] = stage4.mean(dim=(2, 3))
        return stage3.permute(0, 2, 3, 1)

    return dense, lambda: last["pooled"]  # pooled: the last stage, stride 32, 912 channels


def load_vjepa21(device: torch.device):
    # The hub entry of the repository fetches its weights from http://localhost:8300 (its VJEPA_BASE_URL at the time
    # of writing), so the network is built without weights and the checkpoint the README of the repository lists is
    # loaded here, with the key and the cleaning of names that the hub entry uses.
    encoder, _ = torch.hub.load("facebookresearch/vjepa2", "vjepa2_1_vit_base_384", pretrained=False,
                                trust_repo=True)
    state = torch.hub.load_state_dict_from_url(
        "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt", map_location="cpu")["ema_encoder"]
    state = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state.items()}
    encoder.load_state_dict(state, strict=True)
    encoder = encoder.to(device).eval()

    def dense(images: torch.Tensor, earlier: torch.Tensor) -> torch.Tensor:
        video = torch.stack([normalized(earlier), normalized(images)], dim=2)  # (N, 3, 2, H, W): one tubelet
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = encoder(video)
        tokens = tokens.float()
        grid = SIDE // 16
        if tokens.shape[1] != grid * grid:
            raise RuntimeError(f"V-JEPA 2.1 returned {tuple(tokens.shape)}; expected {grid * grid} tokens")
        return tokens.unflatten(1, (grid, grid))

    return dense, None


def load_dinov3(device: torch.device):
    import timm
    model = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=True, img_size=SIDE).to(device).eval()
    grid = SIDE // 16

    def dense(images: torch.Tensor, earlier: torch.Tensor) -> torch.Tensor:
        tokens = model.forward_features(normalized(images))
        return tokens[:, -grid * grid:].float().unflatten(1, (grid, grid))  # the patch tokens come last

    return dense, None


def imagenette(root: Path) -> tuple[torch.Tensor, np.ndarray, list[str]]:
    classes = sorted(p.name for p in (root / "val").iterdir() if p.is_dir())
    if len(classes) != 10:
        raise SystemExit(f"{root}/val holds {len(classes)} classes, expected the 10 of Imagenette")
    images, labels = [], []
    for index, name in enumerate(classes):
        files = sorted((root / "val" / name).glob("*.JPEG"))[:PER_CLASS]
        if len(files) < PER_CLASS:
            raise SystemExit(f"{root}/val/{name} holds {len(files)} images, fewer than {PER_CLASS}")
        for file in files:
            image = Image.open(file).convert("RGB")
            scale = SIDE / min(image.size)
            image = image.resize((max(SIDE, round(image.width * scale)), max(SIDE, round(image.height * scale))),
                                 Image.BICUBIC)
            left, top = (image.width - SIDE) // 2, (image.height - SIDE) // 2
            images.append(np.asarray(image.crop((left, top, left + SIDE, top + SIDE))))
            labels.append(index)
    return torch.from_numpy(np.stack(images)), np.array(labels), classes


def video_frames(root: Path, cache: Path | None,
                 datasets: list[str] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Frames of the held-out videos and, for each, the frame that precedes it in its video; `datasets` names the
    directories of the data root to read, all of them when None."""
    videos = []
    indices = sorted(root.glob("*/index.csv"))
    if datasets is not None:
        missing = sorted(set(datasets) - {index.parent.name for index in indices})
        if missing:
            raise SystemExit(f"{root} holds no dataset named {missing}")
        indices = [index for index in indices if index.parent.name in datasets]
    for index in indices:
        with open(index) as f:
            for row in csv.DictReader(f):
                if row["split"] == "eval":
                    videos.append((index.parent / row["file"], float(row["frames"]) / float(row["fps"])))
    if not videos:
        raise SystemExit(f"no held-out video under {root}")
    listing = json.dumps([str(v) for v, _ in videos])
    if cache and (cache / "video_frames.npz").exists():
        stored = np.load(cache / "video_frames.npz")
        if str(stored["listing"]) != listing:
            raise SystemExit(f"{cache}/video_frames.npz holds the frames of another list of held-out videos; "
                             "give an empty directory to --cache")
        return torch.from_numpy(stored["frames"]), torch.from_numpy(stored["preceding"])
    each = -(-VIDEO_FRAMES // len(videos))
    frames = []
    for video, seconds in videos:
        for k in range(each):  # one seek per pair; decoding a whole video for a few frames is slow
            out = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{(k + 0.5) * seconds / each:.3f}", "-i", str(video),
                                  "-vf", f"scale={SIDE}:{SIDE}:flags=area", "-frames:v", "2", "-f", "rawvideo",
                                  "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
            if len(out) != 2 * SIDE * SIDE * 3:
                raise RuntimeError(f"{video}: no two frames at {(k + 0.5) * seconds / each:.3f} s")
            frames.append(np.frombuffer(out, np.uint8).reshape(1, 2, SIDE, SIDE, 3))
    frames = np.concatenate(frames)
    keep = np.linspace(0, len(frames) - 1, min(VIDEO_FRAMES, len(frames))).astype(int)
    frames = frames[keep]
    if cache:
        np.savez(cache / "video_frames.npz", frames=frames[:, 1], preceding=frames[:, 0], listing=listing)
    return torch.from_numpy(frames[:, 1].copy()), torch.from_numpy(frames[:, 0].copy())


def centred_cosine(x: np.ndarray) -> np.ndarray:
    x = x - x.mean(axis=0)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    return x @ x.T


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    x, y = x - x.mean(axis=0), y - y.mean(axis=0)
    return float(np.linalg.norm(x.T @ y) ** 2 / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


def pca_colours(fit: np.ndarray, apply: np.ndarray) -> np.ndarray:
    """Top three principal components of `fit` (M, C), applied to `apply` (..., C), scaled to [0, 1] between the
    1st and the 99th percentile of each component on `fit`."""
    mean = fit.mean(axis=0)
    _, _, vt = np.linalg.svd(fit - mean, full_matrices=False)
    low, high = np.percentile((fit - mean) @ vt[:3].T, [1, 99], axis=0)
    return np.clip(((apply - mean) @ vt[:3].T - low) / (high - low), 0.0, 1.0)


def table(names: list[str], matrix: np.ndarray) -> str:
    lines = ["| | " + " | ".join(LABELS[n] for n in names) + " |", "| --- |" + " --- |" * len(names)]
    lines += [f"| {LABELS[a]} | " + " | ".join(f"{matrix[i, j]:.3f}" for j in range(len(names))) + " |"
              for i, a in enumerate(names)]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--imagenette", help="the directory imagenette2-320")
    parser.add_argument("--clips", help="data root written by prepare_clips.sh, for the frames of held-out videos")
    parser.add_argument("--datasets", nargs="+", help="directories of the data root whose held-out videos are read; "
                                                      "all of them by default")
    parser.add_argument("--encoders", nargs="+", default=["ours", "control", "regnetx", "vjepa21"],
                        choices=list(LABELS))
    parser.add_argument("--cache", help="directory that keeps the frames of the held-out videos and the latents of "
                                        "the encoders other than the checkpoint, for runs on further checkpoints")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if not args.imagenette and not args.clips:
        raise SystemExit("give --imagenette, --clips, or both")
    device = torch.device("cuda", args.gpu)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cache = Path(args.cache) if args.cache else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)

    sets, earlier = {}, {}  # earlier: per set, the second frame of the input; the image itself for a still set
    if args.imagenette:
        sets["imagenette"] = imagenette(Path(args.imagenette))
        earlier["imagenette"] = sets["imagenette"][0]
    if args.clips:
        frames, preceding = video_frames(Path(args.clips), cache, args.datasets)
        sets["video"] = sets["video_pairs"] = (frames, None, None)
        earlier["video"], earlier["video_pairs"] = frames, preceding
    print("image sets: " + ", ".join(f"{name} {len(v[0])}" for name, v in sets.items()), flush=True)

    digest = {s: hashlib.sha1(sets[s][0].numpy().tobytes() + earlier[s].numpy().tobytes()).hexdigest() for s in sets}
    dense, pooled = {s: {} for s in sets}, {s: {} for s in sets}
    for name in args.encoders:  # one encoder on the GPU at a time
        kept = cache is not None and name not in ("ours", "control")  # these latents do not depend on the checkpoint
        if kept and all((cache / f"{s}_{name}.npz").exists() for s in sets):
            for s in sets:
                stored = np.load(cache / f"{s}_{name}.npz")
                if str(stored["digest"]) != digest[s]:
                    raise SystemExit(f"{cache}/{s}_{name}.npz was computed on other images; give an empty "
                                     "directory to --cache")
                dense[s][name], pooled[s][name] = stored["dense"], stored["pooled"]
            print(f"latents of {name} read from {cache}", flush=True)
            continue
        if name in ("ours", "control"):
            encode, pool = load_ours(checkpoint, name == "ours", device)
        else:
            encode, pool = {"regnetx": load_regnetx, "vjepa21": load_vjepa21, "dinov3": load_dinov3}[name](device)
        for set_name, (images, _, _) in sets.items():
            maps, vectors = [], []
            picks = torch.from_numpy(np.linspace(0, len(images) - 1, 64).astype(int))  # spread over the set
            with torch.no_grad():
                for start in range(0, len(images), BATCH):
                    features = encode(images[start:start + BATCH].to(device),
                                      earlier[set_name][start:start + BATCH].to(device))
                    vectors.append((pool() if pool else features.mean(dim=(1, 2))).float().cpu())
                    inside = picks[(picks >= start) & (picks < start + BATCH)] - start
                    maps.append(features[inside.to(device)].cpu())
            dense[set_name][name] = torch.cat(maps).numpy()  # of 64 images spread over the set
            pooled[set_name][name] = torch.cat(vectors).numpy()
            if kept:
                np.savez(cache / f"{set_name}_{name}.npz", dense=dense[set_name][name],
                         pooled=pooled[set_name][name], digest=digest[set_name])
        del encode, pool
        torch.cuda.empty_cache()
        print(f"encoded with {name}", flush=True)

    numbers = {"checkpoint": str(args.checkpoint), "step": checkpoint["step"]}
    names = args.encoders
    for set_name, (images, labels, classes) in sets.items():
        count = len(images)
        picks = np.linspace(0, count - 1, 64).astype(int)  # the images of the dense maps
        shown = [0, 9, 18, 27, 36, 45, 54, 63]
        fig, axes = plt.subplots(len(shown), 1 + len(names), figsize=(2.1 * (1 + len(names)), 2.1 * len(shown)),
                                 dpi=120)
        for column, name in enumerate(names):
            maps = dense[set_name][name]
            colours = pca_colours(maps.reshape(-1, maps.shape[-1]), maps[shown])
            for row in range(len(shown)):
                axes[row, column + 1].imshow(colours[row], interpolation="nearest")
                axes[row, column + 1].axis("off")
            axes[0, column + 1].set_title(LABELS[name], fontsize=8)
        for row, index in enumerate(shown):
            axes[row, 0].imshow(images[picks[index]].numpy())
            axes[row, 0].axis("off")
        axes[0, 0].set_title("input", fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"pca_{set_name}.png")
        plt.close(fig)

        similarity = {name: centred_cosine(pooled[set_name][name]) for name in names}
        fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.7), dpi=120)
        for ax, name in zip(np.atleast_1d(axes), names):
            image = ax.imshow(similarity[name], cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
            ax.set_title(LABELS[name], fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([] if classes is None else np.arange(PER_CLASS // 2, count, PER_CLASS),
                          [] if classes is None else [str(i) for i in range(len(classes))], fontsize=6)
        fig.colorbar(image, ax=axes, fraction=0.015, label="cosine similarity of centred pooled latents")
        fig.savefig(out / f"similarity_{set_name}.png", bbox_inches="tight")
        plt.close(fig)

        upper = np.triu_indices(count, k=1)
        cka = np.array([[linear_cka(pooled[set_name][a], pooled[set_name][b]) for b in names] for a in names])
        rank = np.array([[spearmanr(similarity[a][upper], similarity[b][upper]).statistic for b in names]
                         for a in names])
        text = [f"# {set_name}: {count} images, checkpoint at step {checkpoint['step']}", "",
                "Linear CKA of the pooled latents", "", table(names, cka), "",
                "Spearman correlation of the pairwise similarities", "", table(names, rank)]
        numbers[set_name] = {"encoders": names, "cka": cka.tolist(), "spearman": rank.tolist()}
        if set_name == "video_pairs":
            own = {name: linear_cka(pooled["video"][name], pooled["video_pairs"][name]) for name in names}
            text += ["", "Linear CKA of each encoder between `video` (two equal frames) and `video_pairs`", "",
                     "| encoder | CKA |", "| --- | --- |"] + [f"| {LABELS[n]} | {own[n]:.3f} |" for n in names]
            numbers[set_name]["cka_with_video"] = own
        if labels is not None:
            same = labels[:, None] == labels[None, :]
            rows = ["| encoder | 10-NN accuracy, leave-one-out | similarity within a class | between classes |",
                    "| --- | --- | --- | --- |"]
            numbers[set_name]["classes"] = {}
            for name in names:
                s = similarity[name].copy()
                np.fill_diagonal(s, -np.inf)
                nearest = np.argsort(-s, axis=1)[:, :10]
                votes = np.stack([(labels[nearest] == c).sum(axis=1) for c in range(len(classes))], axis=1)
                accuracy = float((votes.argmax(axis=1) == labels).mean())
                within = float(similarity[name][same & ~np.eye(count, dtype=bool)].mean())
                between = float(similarity[name][~same].mean())
                rows.append(f"| {LABELS[name]} | {accuracy:.3f} | {within:.3f} | {between:.3f} |")
                numbers[set_name]["classes"][name] = {"knn": accuracy, "within": within, "between": between}
            text += ["", "Classes of Imagenette (chance 0.100)", "", "\n".join(rows)]
        (out / f"agreement_{set_name}.md").write_text("\n".join(text) + "\n")
        print("\n".join(text), flush=True)
    (out / "numbers.json").write_text(json.dumps(numbers, indent=2))


if __name__ == "__main__":
    main()
