"""Frame sizes of a stereo pair coded as one I picture (left eye) and one P picture (right eye) (msm_vidc).

Usage: python3 stereo_probe.py OUT_DIR

One hardware HEVC session of 1536x1536 at 60 fps is fed left, right, left, right, ... at 30 pairs per
second. `Video GOP Size` = 1 makes the stream I P I P, so the P picture of the right eye refers to the
I picture of the left eye of the same pair, and no pair refers to another pair. The bitrate mode is
Constant Quality with quality 1.

The left-eye frame is a 1536x1536 window on an Ubuntu wallpaper scaled to a height of 1728; the
right-eye frame is the same window displaced horizontally by a uniform disparity. Successive pairs move
the window by 8 px horizontally and 2 px vertically. One case per disparity, plus an all-intra case
(`Video GOP Size` = 0) on the same frames as the reference.

Writes OUT_DIR/summary.json, OUT_DIR/summary.md, OUT_DIR/env.txt and the streams in OUT_DIR/streams/.
A case whose pipeline fails, or whose picture sequence is not the expected one, stops the script with a
non-zero exit status after printing the pipeline error and the msm_vidc lines of the kernel log of that
interval. A failed encoder session stays in the driver's instance table until the iris_vpu module is
reloaded (README section 3.5). Needs GStreamer, python3 with PIL, and `sudo -n dmesg`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WIDTH = HEIGHT = 1536
PAIRS = 30
PAIR_RATE = 30
STEP_X, STEP_Y = 8, 2
MARGIN = 192
QUALITY = 1
SOURCE_IMAGE = Path("/usr/share/backgrounds/Monument_valley_by_orbitelambda.jpg")
WORK = Path("/dev/shm/n_stereo_probe")
RAW = WORK / "stereo.nv12"

# disparity in pixels, Video GOP Size (1: I P I P, 0: all-intra)
CASES = [
    {"name": "ip_d0", "disparity": 0, "gop_size": 1},
    {"name": "ip_d8", "disparity": 8, "gop_size": 1},
    {"name": "ip_d32", "disparity": 32, "gop_size": 1},
    {"name": "ip_d64", "disparity": 64, "gop_size": 1},
    {"name": "ip_d128", "disparity": 128, "gop_size": 1},
    {"name": "ip_d256", "disparity": 256, "gop_size": 1},
    {"name": "intra_d8", "disparity": 8, "gop_size": 0},
]


def load_canvas():
    from PIL import Image

    if not SOURCE_IMAGE.exists():
        sys.exit(f"error: source image {SOURCE_IMAGE} not found")
    image = Image.open(SOURCE_IMAGE).convert("RGB")
    scale = (HEIGHT + MARGIN) / image.height
    image = image.resize((round(image.width * scale), HEIGHT + MARGIN), Image.LANCZOS)
    needed = WIDTH + STEP_X * PAIRS + max(case["disparity"] for case in CASES)
    if image.width < needed or MARGIN < STEP_Y * PAIRS:
        sys.exit(f"error: canvas {image.size} is too small for the window path")
    return image


def nv12(crop) -> bytes:
    from PIL import Image

    y, cb, cr = crop.convert("YCbCr").split()
    cb = cb.resize((WIDTH // 2, HEIGHT // 2), Image.BOX)
    cr = cr.resize((WIDTH // 2, HEIGHT // 2), Image.BOX)
    uv = bytearray(WIDTH * HEIGHT // 2)
    uv[0::2] = cb.tobytes()
    uv[1::2] = cr.tobytes()
    return y.tobytes() + bytes(uv)


def write_sequence(canvas, disparity: int) -> None:
    with open(RAW, "wb") as f:
        for pair in range(PAIRS):
            x, y = pair * STEP_X, pair * STEP_Y
            f.write(nv12(canvas.crop((x, y, x + WIDTH, y + HEIGHT))))
            f.write(nv12(canvas.crop((x + disparity, y, x + disparity + WIDTH, y + HEIGHT))))


def pipeline(case: dict, stream: Path) -> list[str]:
    controls = (
        f"controls,prepend_sps_and_pps_to_idr=1,video_gop_size={case['gop_size']},"
        f"video_bitrate_mode=2,constant_quality={QUALITY}"
    )
    return [
        "gst-launch-1.0", "-q", "filesrc", f"location={RAW}", "!",
        "rawvideoparse", "format=nv12", f"width={WIDTH}", f"height={HEIGHT}", f"framerate={2 * PAIR_RATE}/1", "!",
        # videoconvert completes the caps (colorimetry) that rawvideoparse leaves open; without it the
        # encoder does not negotiate. drop-allocation keeps the encoder's buffer pool away from it.
        "videoconvert", "!", "identity", "drop-allocation=true", "!",
        "v4l2h265enc", f"extra-controls={controls}", "!",
        "video/x-h265,stream-format=byte-stream,alignment=au", "!",
        "filesink", f"location={stream}", "sync=true",
    ]


def pictures(data: bytes) -> list[tuple[str, int]]:
    """Return (type, bytes) per picture; parameter sets count towards the picture they precede."""
    starts = []
    position = data.find(b"\x00\x00\x01")
    while position != -1:
        starts.append(position)
        position = data.find(b"\x00\x00\x01", position + 3)
    out: list[tuple[str, int]] = []
    current_type, current_begin = None, None
    for start in starts:
        begin = start - 1 if start > 0 and data[start - 1] == 0 else start
        nal_type = (data[start + 3] >> 1) & 0x3F
        vcl = nal_type < 32
        first = vcl and (data[start + 5] >> 7) == 1  # first_slice_segment_in_pic_flag
        if current_begin is None:
            current_begin = begin
        elif current_type is not None and (first or not vcl):
            out.append((current_type, begin - current_begin))
            current_type, current_begin = None, begin
        if vcl and current_type is None:
            current_type = "I" if nal_type in (19, 20) else "P" if nal_type in (0, 1) else f"nal{nal_type}"
    if current_type is not None:
        out.append((current_type, len(data) - current_begin))
    return out


def kernel_log(since: str) -> list[str]:
    result = subprocess.run(["sudo", "-n", "dmesg", "--since", since], capture_output=True, text=True)
    if result.returncode != 0:
        return [f"kernel log not readable: {result.stderr.strip()}"]
    return [line for line in result.stdout.splitlines() if "msm_vidc" in line and ("err" in line or "not supported" in line)]


def run_case(case: dict, canvas, streams: Path) -> dict:
    write_sequence(canvas, case["disparity"])
    stream = streams / f"{case['name']}.265"
    command = pipeline(case, stream)
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = time.monotonic()
    result = subprocess.run(command, capture_output=True, text=True)
    wall = time.monotonic() - start
    if result.returncode != 0:
        print(f"error: case {case['name']} failed with exit status {result.returncode}\n{result.stderr}", file=sys.stderr)
        print("\n".join(kernel_log(since)), file=sys.stderr)
        sys.exit(1)
    sizes = pictures(stream.read_bytes())
    sequence = "".join(kind for kind, _ in sizes)
    expected = ("IP" if case["gop_size"] == 1 else "II") * PAIRS
    if sequence != expected:
        sys.exit(f"error: case {case['name']}: picture sequence {sequence}, expected {expected}")
    left = [size for _, size in sizes[0::2]]
    right = [size for _, size in sizes[1::2]]
    left_mean, right_mean = sum(left) / PAIRS, sum(right) / PAIRS
    return {
        **case,
        "pipeline": " ".join(command),
        "wall_s": wall,
        "picture_sequence": sequence,
        "left_bytes": left,
        "right_bytes": right,
        "left_mean": left_mean,
        "right_mean": right_mean,
        "pair_mean": left_mean + right_mean,
        "mbps": (left_mean + right_mean) * 8 * PAIR_RATE / 1e6,
    }


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    shutil.rmtree(out, ignore_errors=True)
    streams = out / "streams"
    streams.mkdir(parents=True)
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    canvas = load_canvas()

    env = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "kernel": os.uname().release,
        "model": Path("/proc/device-tree/model").read_text().rstrip("\0"),
        "canvas": f"{canvas.width}x{canvas.height}",
        "pairs_per_case": PAIRS,
        "pairs_per_second": PAIR_RATE,
        "constant_quality": QUALITY,
    }
    (out / "env.txt").write_text("".join(f"{key}: {value}\n" for key, value in env.items()))

    results = []
    for case in CASES:
        result = run_case(case, canvas, streams)
        results.append(result)
        print(f"{case['name']}: ok, {result['wall_s']:.2f} s", flush=True)
    (out / "summary.json").write_text(json.dumps({"env": env, "cases": results}, ensure_ascii=False, indent=1) + "\n")

    lines = [
        "| 帧型（左眼 / 右眼） | 视差（px） | 左眼帧均值（B） | 右眼帧均值（B） | 右眼 / 左眼 | 每对（B） | 双目码率（Mbps） | 墙钟时间（s） |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        kinds = "I / P" if r["gop_size"] == 1 else "I / I"
        lines.append(
            f"| {kinds} | {r['disparity']} | {r['left_mean']:.0f} | {r['right_mean']:.0f} | "
            f"{r['right_mean'] / r['left_mean']:.2f} | {r['pair_mean']:.0f} | {r['mbps']:.2f} | {r['wall_s']:.2f} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print((out / "summary.md").read_text(), end="")
    shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    main()
