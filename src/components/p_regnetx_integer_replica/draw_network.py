"""Draw the token-grid encoder built on regnetx_1.6gf as a block diagram.

The shapes in the figure are read from RegNetXEncoder by a forward pass, so the figure follows float_regnet.py.

    python draw_network.py --input-side 768 --project 1280 --gated --out ../../../docs/p_regnetx_encoder.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from float_regnet import GROUP_WIDTH, STAGE_BLOCKS, STAGE_CHANNELS, STEM_CHANNELS, RegNetXEncoder

INK, MUTED, EDGE = "#1f2933", "#6b7785", "#9aa5b1"
FILL = {"io": "#eef2f6", "stem": "#e3f1e8", "stage": "#e1ecf9", "changed": "#fde9d2", "removed": "#f4f5f7",
        "op": "#ffffff", "add": "#f3e8fb", "host": "#fff6d8"}
ACCENT = "#c2570c"


def box(ax, x, y, w, h, text, fill, edge=EDGE, size=10.5, weight="normal", color=INK, style="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", linewidth=1.2,
                                edgecolor=edge, facecolor=fill, linestyle=style))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, weight=weight,
            linespacing=1.35)


def arrow(ax, start, end, color=INK, style="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13, linewidth=1.3, color=color,
                                 linestyle=style, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def shapes(side: int, in_channels: int, project: int) -> list[tuple[int, int, int]]:
    """(H, W, C) after the stem, after each stage and, with a projection, after it."""
    model = RegNetXEncoder(in_channels=in_channels, project=project).eval()
    x = torch.zeros(1, in_channels, side, side)
    out = []
    with torch.no_grad():
        for module in (model.stem, model.stage1, model.stage2, model.stage3, model.stage4, model.projection):
            if module is None:
                continue
            x = module(x)
            out.append((x.shape[2], x.shape[3], x.shape[1]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--input-side", type=int, default=384)
    parser.add_argument("--in-channels", type=int, default=6, choices=(3, 6))
    parser.add_argument("--project", type=int, default=0, help="width of the projection after stage 4; 0 for none")
    parser.add_argument("--gated", action="store_true",
                        help="the projection is the head of the gated leaky integrator: its first half is the "
                             "increment g, its second half the gate logit a, and the recursion runs on the host")
    args = parser.parse_args()
    if args.gated and (args.project == 0 or args.project % 2):
        parser.error("--gated needs an even --project")
    side, cin = args.input_side, args.in_channels
    stem, s1, s2, s3, s4, *projected = shapes(side, cin, args.project)
    last = projected[0] if projected else s4
    dims = lambda s: f"{s[0]}×{s[1]}×{s[2]}"  # noqa: E731

    bottom = -0.7 if args.gated else 0.0  # one more row below the chip for the recursion on the host
    fig, ax = plt.subplots(figsize=(16.6, 12.4 - bottom), dpi=150)
    ax.set_xlim(0, 16.6)
    ax.set_ylim(bottom, 12.4)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.text(0.35, 11.95, "Image embedding backbone: regnetx_1.6gf with stage 4 at stride 1, classifier removed"
            + (f", head of {args.project} channels = g + a" if args.gated
               else f", projection to {args.project}" if args.project else ""),
            fontsize=15, weight="bold", color=INK, va="center")
    ax.text(0.35, 11.52, "left: the trunk as it runs on one Hailo-8        right: the X block every stage is made of",
            fontsize=10.5, color=MUTED, va="center")

    # ---- trunk -----------------------------------------------------------------------------------------------
    x0, w, h = 1.1, 6.4, 0.86
    frames = "current frame RGB + previous frame RGB" if cin == 6 else "one frame RGB"
    rows = [
        ("io", f"input  {side}×{side}×{cin}\n{frames}, uint8", None),
        ("stem", "normalization on chip\n(x − mean) / std per channel", f"{side}×{side}×{cin}"),
        ("stem", f"stem   conv 3×3, stride 2, {STEM_CHANNELS} channels, ReLU", dims(stem)),
        ("stage", f"stage 1   {STAGE_BLOCKS[0]} X blocks, width {STAGE_CHANNELS[0]}, stride 2", dims(s1)),
        ("stage", f"stage 2   {STAGE_BLOCKS[1]} X blocks, width {STAGE_CHANNELS[1]}, stride 2", dims(s2)),
        ("stage", f"stage 3   {STAGE_BLOCKS[2]} X blocks, width {STAGE_CHANNELS[2]}, stride 2", dims(s3)),
        ("changed", f"stage 4   {STAGE_BLOCKS[3]} X blocks, width {STAGE_CHANNELS[3]}, stride 1", dims(s4)),
    ]
    half = last[2] // 2
    if args.gated:
        rows.append(("changed", f"head   conv 1×1, {s4[2]} → {last[2]} channels, no activation\n"
                                f"increment g: first {half}        gate logit a: last {half}", dims(last)))
    elif projected:
        rows.append(("changed", f"projection   conv 1×1, {s4[2]} → {last[2]} channels, no activation", dims(last)))
    chip_end = len(rows) - 1
    if args.gated:
        grid = f"{last[0]}×{last[1]}"
        rows.append(("io", f"output  {dims(last)}, uint8\ng  {grid}×{half}        a  {grid}×{half}", None))
        rows.append(("host", "host, every frame:   " r"$\gamma = \gamma_{\max}\,\sigma(a)$" "      "
                             r"$z_t = \gamma \odot z_{t-1} + g$" "\n"
                             f"z:  {grid} grid = {last[0] * last[1]} tokens of {half} dimensions, float", None))
    else:
        rows.append(("io", f"output  {last[0]}×{last[1]} grid = {last[0] * last[1]} tokens of {last[2]} dimensions, uint8", None))
    top, gap = 10.25, 1.17 if not projected else 1.06
    ys = [top - i * gap for i in range(len(rows))]
    for (kind, text, _), y in zip(rows, ys):
        box(ax, x0, y, w, h, text, FILL[kind], edge=ACCENT if kind == "changed" else EDGE,
            weight="bold" if kind in ("io", "changed", "host") else "normal")
    for i in range(len(rows) - 1):
        arrow(ax, (x0 + w / 2, ys[i]), (x0 + w / 2, ys[i + 1] + h))
        label = rows[i + 1][2]
        if label and i + 2 < len(rows):
            ax.text(x0 + w / 2 + 0.14, ys[i + 1] - (gap - h) / 2, label, fontsize=9.5, color=MUTED, va="center",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.text(x0 + w + 0.42, ys[6] + h / 2, f"was stride 2\n({s3[0] // 2}×{s3[1] // 2} grid)", fontsize=9.5, color=ACCENT, va="center")
    if projected:
        ax.text(x0 + w + 0.42, ys[7] + h / 2, "added\n(random weights)", fontsize=9.5, color=ACCENT, va="center")

    # chip boundary around normalization .. last layer on the chip
    ax.add_patch(FancyBboxPatch((x0 - 0.3, ys[chip_end] - 0.07), w + 0.6, ys[1] + h - ys[chip_end] + 0.23,
                                boxstyle="round,pad=0,rounding_size=0.2", linewidth=1.4, edgecolor="#3b6fb6",
                                facecolor="none", linestyle=(0, (6, 4))))
    ax.text(x0 - 0.55, (ys[1] + h + ys[chip_end]) / 2, "Hailo-8", fontsize=11.5, color="#3b6fb6", weight="bold",
            rotation=90, ha="center", va="center")

    # removed head
    hy = ys[-1] - (1.25 if not projected else 1.0)
    box(ax, x0, hy, w, 0.7, "removed:  global average pool  →  fully connected, 1000 classes", FILL["removed"],
        edge=EDGE, color=MUTED, style=(0, (4, 3)), size=10)

    # ---- X block ---------------------------------------------------------------------------------------------
    bx, bw, bh = 11.3, 4.2, 0.74
    ax.text(bx - 2.9, 11.0, "X block   (width w, stride s, bottleneck ratio 1)", fontsize=12.5, weight="bold",
            color=INK, va="center")
    ops = [
        ("op", "conv 1×1,  w channels"),
        ("op", "ReLU"),
        ("op", f"grouped conv 3×3,  stride s\ngroups = w / {GROUP_WIDTH}"),
        ("op", "ReLU"),
        ("op", "conv 1×1,  w channels"),
        ("add", "add"),
        ("op", "ReLU"),
    ]
    oy = [9.25 - i * 1.02 for i in range(len(ops))]
    in_y = 10.55
    ax.text(bx + bw / 2, in_y, "x", fontsize=12, ha="center", va="center", color=INK, style="italic")
    arrow(ax, (bx + bw / 2, in_y - 0.14), (bx + bw / 2, oy[0] + bh))
    for (kind, text), y in zip(ops, oy):
        box(ax, bx, y, bw, bh, text, FILL[kind], size=10.5)
    for i in range(len(ops) - 1):
        arrow(ax, (bx + bw / 2, oy[i]), (bx + bw / 2, oy[i + 1] + bh))
    arrow(ax, (bx + bw / 2, oy[-1]), (bx + bw / 2, oy[-1] - 0.42))
    # shortcut
    sx = bx - 1.8
    split_y = in_y - 0.32
    ax.plot([bx + bw / 2, sx], [split_y, split_y], color=INK, linewidth=1.3)
    sb_y = (oy[1] + oy[3]) / 2
    ax.plot([sx, sx], [split_y, sb_y + 1.0], color=INK, linewidth=1.3)
    box(ax, sx - 1.05, sb_y - 0.1, 2.1, 1.1, "shortcut\nfirst block of a stage:\nconv 1×1, stride s\nlater blocks: identity", "#ffffff", size=9)
    ax.plot([sx, sx], [sb_y - 0.1, oy[5] + bh / 2], color=INK, linewidth=1.3)
    arrow(ax, (sx, oy[5] + bh / 2), (bx, oy[5] + bh / 2))

    notes = [
        "Only the first block of a stage changes width and carries the stride.",
        f"Group width {GROUP_WIDTH}: groups = " + ", ".join(f"{c // GROUP_WIDTH}" for c in STAGE_CHANNELS)
        + " in stages 1 to 4.",
        "Layer types on the chip: convolution, grouped convolution, add, ReLU.",
    ]
    if cin == 6:
        notes.append("First layer over 6 channels = 3D convolution of temporal depth 2 over two frames.")
    if args.gated:
        notes.append("g and a leave the chip as one tensor and are split on the host; the recursion has no weights.")
    for i, note in enumerate(notes):
        ax.text(8.3, 1.95 - i * 0.36, "•  " + note, fontsize=10, color=INK, va="center")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor="white", bbox_inches="tight", pad_inches=0.25)
    print(f"[draw] {args.out}")


if __name__ == "__main__":
    main()
