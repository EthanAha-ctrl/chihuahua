"""The numbers of compare_encoders.py for many checkpoints of pretrain.py, in one table.

    python compare_checkpoints.py --checkpoints <run or checkpoint.pt> [<run> ...] --out <dir>
                                  --imagenette <imagenette2-320> --clips <data root> --cache <dir>
                                  [--references regnetx vjepa21 dinov3] [--gpu 0]

The image sets and the way an image is fed are those of compare_encoders.py: `imagenette`, each image as two equal
frames, and `video_pairs`, each frame of the held-out videos with the frame that precedes it; g is taken as the
latent. The latents of the reference encoders are read from the cache that compare_encoders.py writes with --cache;
a reference that is not in the cache, or that was computed on other images, is an error. The image sets are read
once and each checkpoint adds its own encoder and, once per architecture and seed, the same network at its
initialization. A checkpoint on a frozen trunk (frozen_trunk.py) has the trunk with an untrained head as its
initialization.

The script writes checkpoints.md and checkpoints.json: per checkpoint, the step, the accuracy of the leave-one-out
10-nearest-neighbour classifier on Imagenette with the mean similarity within and between classes, and the linear
CKA of its pooled latents with those of each reference and of its initialization, on both sets; then the same line
for each initialization and each reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from compare_encoders import BATCH, LABELS, centred_cosine, imagenette, linear_cka, normalized, video_frames

SETS = ("imagenette", "video_pairs")
ABSENT = {"trunk": "regnet", "trunk_head": 0, "attention": 0}  # options a checkpoint may predate, with the value
#                                                                the network had before pretrain.py had the option


def make_encoder(args: dict, device: torch.device) -> torch.nn.Module:
    if args["trunk"] != "regnet":
        from frozen_trunk import FrozenTrunkEncoder
        return FrozenTrunkEncoder(args["width"], args["trunk"], Path(args["trunk_weights"]),
                                  args["trunk_head"]).to(device).eval()
    if args["norm"] == "nf":
        from nf_regnet import NFRegNetXEncoder
        encoder = NFRegNetXEncoder(args["width"])
    else:
        from dyt_regnet import DyTRegNetXEncoder
        encoder = DyTRegNetXEncoder(args["width"], placement=args["norm"].removeprefix("dyt_"),
                                    attention=args["attention"])
    return encoder.to(device).to(memory_format=torch.channels_last).eval()


@torch.no_grad()
def pooled_g(encoder: torch.nn.Module, args: dict, images: torch.Tensor, earlier: torch.Tensor,
             device: torch.device) -> np.ndarray:
    vectors = []
    for start in range(0, len(images), BATCH):
        pairs = torch.cat([normalized(images[start:start + BATCH].to(device)),
                           normalized(earlier[start:start + BATCH].to(device))], dim=1)
        if args["trunk"] == "regnet":
            pairs = pairs.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            head = encoder(pairs)
        vectors.append(head.float()[:, :args["width"]].mean(dim=(2, 3)).cpu())
    return torch.cat(vectors).numpy()


def classes(pooled: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    similarity = centred_cosine(pooled)
    count = len(labels)
    same = labels[:, None] == labels[None, :]
    s = similarity.copy()
    np.fill_diagonal(s, -np.inf)
    nearest = np.argsort(-s, axis=1)[:, :10]
    votes = np.stack([(labels[nearest] == c).sum(axis=1) for c in range(labels.max() + 1)], axis=1)
    return {"knn": float((votes.argmax(axis=1) == labels).mean()),
            "within": float(similarity[same & ~np.eye(count, dtype=bool)].mean()),
            "between": float(similarity[~same].mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", nargs="+", required=True, help="checkpoint.pt files, or their directories")
    parser.add_argument("--out", required=True)
    parser.add_argument("--imagenette", required=True, help="the directory imagenette2-320")
    parser.add_argument("--clips", required=True, help="data root written by prepare_clips.sh")
    parser.add_argument("--datasets", nargs="+", help="directories of the data root whose held-out videos are read; "
                                                      "all of them by default")
    parser.add_argument("--cache", required=True, help="the --cache of compare_encoders.py")
    parser.add_argument("--references", nargs="+", default=["regnetx", "vjepa21", "dinov3"],
                        choices=[n for n in LABELS if n not in ("ours", "control")])
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    device = torch.device("cuda", args.gpu)
    out, cache = Path(args.out), Path(args.cache)
    out.mkdir(parents=True, exist_ok=True)

    images, labels, _ = imagenette(Path(args.imagenette))
    frames, preceding = video_frames(Path(args.clips), cache, args.datasets)
    sets = {"imagenette": (images, images), "video_pairs": (frames, preceding)}
    reference = {s: {} for s in SETS}
    for s, (first, second) in sets.items():
        digest = hashlib.sha1(first.numpy().tobytes() + second.numpy().tobytes()).hexdigest()
        for name in args.references:
            file = cache / f"{s}_{name}.npz"
            if not file.exists():
                raise SystemExit(f"{file} is missing; run compare_encoders.py with --cache {cache} and --encoders "
                                 f"... {name} first")
            stored = np.load(file)
            if str(stored["digest"]) != digest:
                raise SystemExit(f"{file} was computed on other images")
            reference[s][name] = stored["pooled"]
    print(f"image sets and the latents of {', '.join(args.references)} read", flush=True)

    def line(pooled: dict[str, np.ndarray], initial: dict[str, np.ndarray] | None) -> dict:
        entry = classes(pooled["imagenette"], labels)
        for s in SETS:
            entry[s] = {name: linear_cka(pooled[s], reference[s][name]) for name in args.references}
            if initial is not None:
                entry[s]["control"] = linear_cka(pooled[s], initial[s])
        return entry

    controls, rows = {}, []
    for given in args.checkpoints:
        path = Path(given)
        path = path / "checkpoint.pt" if path.is_dir() else path
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        config = {**{k: v for k, v in ABSENT.items() if k not in checkpoint["args"]}, **checkpoint["args"]}
        key = json.dumps({k: config[k] for k in ("seed", "width", "norm", "trunk", "trunk_head", "attention")})
        if key not in controls:
            torch.manual_seed(config["seed"])
            encoder = make_encoder(config, device)
            controls[key] = {s: pooled_g(encoder, config, *sets[s], device) for s in SETS}
            rows.append({"name": f"initialization {key}", "step": 0, **line(controls[key], None)})
            del encoder
        encoder = make_encoder(config, device)
        state = checkpoint["encoder"]
        if config["trunk"] != "regnet" and set(state) == {"head.weight", "head.bias"}:
            # written when the head of frozen_trunk.py was the 1 x 1 convolution itself, before it could have
            # hidden layers; the same convolution is now the first module of the head
            state = {"head.0.weight": state["head.weight"], "head.0.bias": state["head.bias"]}
        encoder.load_state_dict(state)
        pooled = {s: pooled_g(encoder, config, *sets[s], device) for s in SETS}
        del encoder
        torch.cuda.empty_cache()
        rows.append({"name": "/".join(path.parts[-3:-1]), "step": checkpoint["step"], **line(pooled, controls[key])})
        print(f"{rows[-1]['name']}: 10-NN {rows[-1]['knn']:.3f}", flush=True)
    for name in args.references:
        rows.append({"name": LABELS[name], "step": None, **line({s: reference[s][name] for s in SETS}, None)})

    columns = [f"{s}: CKA with {LABELS[n]}" for s in SETS for n in args.references + ["control"]]
    text = ["| checkpoint | step | 10-NN accuracy (chance 0.100) | within a class | between classes | "
            + " | ".join(columns) + " |", "| --- |" + " --- |" * (4 + len(columns))]
    for row in rows:
        cells = [f"{row[s][n]:.3f}" if n in row[s] else "" for s in SETS for n in args.references + ["control"]]
        text.append(f"| {row['name']} | {'' if row['step'] is None else row['step']} | {row['knn']:.3f} | "
                    f"{row['within']:.3f} | {row['between']:.3f} | " + " | ".join(cells) + " |")
    (out / "checkpoints.md").write_text("\n".join(text) + "\n")
    (out / "checkpoints.json").write_text(json.dumps(rows, indent=2))
    print("\n".join(text), flush=True)


if __name__ == "__main__":
    main()
