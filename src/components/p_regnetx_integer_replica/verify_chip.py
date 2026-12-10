"""Stage P4: the Hailo-8 against the PyTorch replica, on the raw integer output of the network.

    export    write the uint8 images of a capture as a raw file, the input of board/chip_infer
    compare   run the replica on the same images and compare its integer output with the file chip_infer wrote

The replica takes its graph and parameters from --params-capture, the capture of the HAR that the HEF under test was
compiled from; the images come from --images-capture, which may be another capture. When both are the same capture,
the HSim output recorded in it is compared as well. `compare` exits with status 1 if any element differs.
Runs in the DFC environment of component f (it uses only numpy and torch from it):

    python verify_chip.py export --images-capture ../../../artifacts/p/capture_val64 --out val64.u8
    python verify_chip.py compare --params-capture ../../../artifacts/p/identity/capture \
        --images-capture ../../../artifacts/p/capture_val64 --chip val64.identity.out.u8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from replica import Replica


def load_images(capture: Path) -> np.ndarray:
    images = np.load(capture / "images.npy")
    if images.dtype != np.uint8:
        raise ValueError(f"{capture}/images.npy is {images.dtype}, expected uint8")
    return images


def export(args) -> int:
    images = load_images(args.images_capture)
    args.out.write_bytes(np.ascontiguousarray(images).tobytes())
    print(f"[verify_chip] {images.shape} uint8 -> {args.out} ({images.nbytes} bytes)")
    return 0


def report(name: str, got: np.ndarray, want: np.ndarray) -> dict:
    bad = got != want
    result = {"elements": int(bad.size), "differing_elements": int(bad.sum()),
              "differing_images": int(bad.reshape(len(bad), -1).any(axis=1).sum()), "images": int(len(bad)),
              "max_abs_difference": int(np.abs(got - want).max()),
              "argmax_agreement": int((got.reshape(len(got), -1).argmax(1) == want.reshape(len(want), -1).argmax(1)).sum())}
    print(f"[verify_chip] {name}: {result['differing_elements']} of {result['elements']} elements differ in "
          f"{result['differing_images']} of {result['images']} images, max |difference| "
          f"{result['max_abs_difference']}, top-1 agrees on {result['argmax_agreement']} images")
    return result


def compare(args) -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    images = load_images(args.images_capture)
    replica = Replica(args.params_capture, args.device)
    pieces = [replica.forward(torch.as_tensor(images[i:i + args.batch]))[replica.output_layer]
              for i in range(0, len(images), args.batch)]
    expected = torch.cat(pieces).cpu().numpy().reshape(len(images), -1)

    raw = np.fromfile(args.chip, dtype=np.uint8)
    if raw.size != expected.size:
        raise ValueError(f"{args.chip} holds {raw.size} bytes, expected {expected.size} "
                         f"({len(images)} images of {expected.shape[1]} outputs)")
    chip = raw.reshape(expected.shape).astype(np.int64)

    results = {"chip": str(args.chip), "params_capture": str(args.params_capture),
               "images_capture": str(args.images_capture), "chip_vs_replica": report("chip vs replica", chip, expected)}
    if args.params_capture.resolve() == args.images_capture.resolve():
        tensors = np.load(args.params_capture / "tensors.npz")
        hsim = tensors[f"layer|{replica.output_layer}|in0"].reshape(expected.shape).astype(np.int64)
        results["chip_vs_hsim"] = report("chip vs HSim", chip, hsim)
        results["replica_vs_hsim"] = report("replica vs HSim", expected, hsim)
    if args.report is not None:
        args.report.write_text(json.dumps(results, indent=1))
    failed = any(v["differing_elements"] for v in results.values() if isinstance(v, dict))
    print(f"[verify_chip] {'FAIL' if failed else 'PASS'}")
    return 1 if failed else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("export")
    p.add_argument("--images-capture", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=export)
    p = commands.add_parser("compare")
    p.add_argument("--params-capture", type=Path, required=True, help="capture of the HAR behind the HEF under test")
    p.add_argument("--images-capture", type=Path, required=True, help="capture whose images chip_infer was given")
    p.add_argument("--chip", type=Path, required=True, help="output file of chip_infer")
    p.add_argument("--report", type=Path, help="write the counts as JSON")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=16)
    p.set_defaults(run=compare)
    args = parser.parse_args()
    raise SystemExit(args.run(args))


if __name__ == "__main__":
    main()
