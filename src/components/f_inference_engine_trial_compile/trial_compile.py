"""Trial compile of an ONNX classifier for the Hailo-8 with the Hailo Dataflow Compiler.

Stages: parse (ONNX -> HAR), optimize (model script + calibration set -> quantized HAR), compile (-> HEF).
Each stage writes its artifact to the output directory; a later stage can be rerun from the artifact
of the previous one with --from-stage. Any failure stops the run; nothing is skipped or substituted.

Run inside the DFC environment of this directory (source .venv/bin/activate):

    python trial_compile.py \
        --onnx ../../../artifacts/f/fastvit_sa12.onnx \
        --alls ../../../reference/hailo_model_zoo/hailo_model_zoo/cfg/alls/generic/fastvit_sa12.alls \
        --calib-dir ../../../artifacts/imagenette2-320/train \
        --out-dir ../../../artifacts/f/fastvit_sa12_max \
        --performance

--performance mirrors `hailomz compile --performance` for a model that has only a generic model
script: it appends `performance_param(compiler_optimization_level=max)` before compiling. Without it
the fastvit_sa12 HEF is estimated at 273.6 FPS; with it at 1114.5 FPS, equal to the Model Zoo HEF,
at the cost of a compile of about 30 minutes instead of about 80 seconds.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

STAGES = ("parse", "optimize", "compile")
# Hailo Model Zoo `fastvit` preprocessing: aspect-preserving bicubic resize of the shorter side to
# floor(side / 0.9), then a central crop. Normalization is done on-chip by the model script.
CROP_FRACTION = 0.9
# Appended by hailo_model_zoo.core.main_utils.compile_model when --performance is given and the
# model script is a generic one (Hailo Model Zoo v2.20.0).
PERFORMANCE_SCRIPT = "performance_param(compiler_optimization_level=max)"


def load_calibration_set(calib_dir: Path, count: int, side: int, seed: int, frames: int = 1) -> np.ndarray:
    """count center crops of side x side, RGB in [0, 255]. With frames > 1 every sample is one image repeated
    frames times along the channel axis, for a network whose input stacks consecutive frames."""
    files = sorted(p for p in calib_dir.rglob("*") if p.suffix.lower() in {".jpeg", ".jpg", ".png"})
    if len(files) < count:
        raise SystemExit(f"calibration directory {calib_dir} holds {len(files)} images, {count} required")
    random.Random(seed).shuffle(files)
    resize_side = int(side / CROP_FRACTION)
    images = np.empty((count, side, side, 3), dtype=np.float32)
    for index, path in enumerate(files[:count]):
        with Image.open(path) as image:
            image = image.convert("RGB")
            scale = resize_side / min(image.size)
            width, height = (max(side, round(dim * scale)) for dim in image.size)
            image = image.resize((width, height), Image.BICUBIC)
            left, top = (width - side) // 2, (height - side) // 2
            images[index] = np.asarray(image.crop((left, top, left + side, top + side)), dtype=np.float32)
    return np.tile(images, (1, 1, 1, frames))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--alls", type=Path, required=True, help="DFC model script")
    parser.add_argument("--calib-dir", type=Path, required=True, help="directory of calibration images")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--name", default="fastvit_sa12")
    parser.add_argument("--hw-arch", default="hailo8")
    parser.add_argument("--input-side", type=int, default=224)
    parser.add_argument("--calib-count", type=int, default=1024)
    parser.add_argument("--frames", type=int, default=1,
                        help="frames stacked along the channel axis of the input; calibration repeats one image")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--from-stage", choices=STAGES, default="parse")
    parser.add_argument("--to-stage", choices=STAGES, default="compile")
    parser.add_argument("--performance", action="store_true",
                        help=f"compile with `{PERFORMANCE_SCRIPT}`, as `hailomz compile --performance` does")
    args = parser.parse_args()

    first, last = STAGES.index(args.from_stage), STAGES.index(args.to_stage)
    if first > last:
        raise SystemExit("--from-stage comes after --to-stage")
    for path in (args.onnx, args.alls, args.calib_dir):
        if not path.exists():
            raise SystemExit(f"missing input: {path}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    parsed_har = args.out_dir / f"{args.name}.parsed.har"
    quantized_har = args.out_dir / f"{args.name}.quantized.har"
    compiled_har = args.out_dir / f"{args.name}.compiled.har"
    hef_path = args.out_dir / f"{args.name}.hef"
    timings: dict[str, float] = {}

    from hailo_sdk_client import ClientRunner  # imported late: the import itself takes several seconds

    if first == 0:
        start = time.time()
        runner = ClientRunner(hw_arch=args.hw_arch)
        runner.translate_onnx_model(str(args.onnx), args.name)
        runner.save_har(str(parsed_har))
        timings["parse"] = time.time() - start
        print(f"[parse] {parsed_har} ({timings['parse']:.0f} s)", flush=True)

    if first <= 1 <= last:
        start = time.time()
        runner = ClientRunner(har=str(parsed_har), hw_arch=args.hw_arch)
        runner.load_model_script(str(args.alls))
        calibration = load_calibration_set(args.calib_dir, args.calib_count, args.input_side, args.seed, args.frames)
        print(f"[optimize] calibration set {calibration.shape}, range "
              f"[{calibration.min():.0f}, {calibration.max():.0f}]", flush=True)
        runner.optimize(calibration)
        runner.save_har(str(quantized_har))
        timings["optimize"] = time.time() - start
        print(f"[optimize] {quantized_har} ({timings['optimize']:.0f} s)", flush=True)

    if last == 2:
        start = time.time()
        runner = ClientRunner(har=str(quantized_har), hw_arch=args.hw_arch)
        if args.performance:
            runner.load_model_script(PERFORMANCE_SCRIPT, append=True)
        hef = runner.compile()
        hef_path.write_bytes(hef)
        runner.save_har(str(compiled_har))
        timings["compile"] = time.time() - start
        print(f"[compile] {hef_path} ({len(hef)} bytes, {timings['compile']:.0f} s)", flush=True)

    (args.out_dir / f"timings.{args.from_stage}-{args.to_stage}.json").write_text(json.dumps(timings, indent=2))


if __name__ == "__main__":
    main()
