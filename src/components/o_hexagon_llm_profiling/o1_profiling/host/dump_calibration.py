"""Write the calibration samples of calibration.py to an .npz file per graph.

The TFLite toolchain (path 8b) lives in a separate environment without torch; it reads
the same samples from these files.

Usage: dump_calibration.py ONNX_DIR OUT_DIR --cl 1024 --ar 128 1 --samples 24
"""

import argparse
import json
import pathlib

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from calibration import samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx_dir", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--cl", type=int, default=1024)
    ap.add_argument("--ar", type=int, nargs="+", default=[128, 1])
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.onnx_dir / "export.json").read_text())
    tok = AutoTokenizer.from_pretrained(meta["repo"], revision=meta["revision"])
    hf = AutoModelForCausalLM.from_pretrained(meta["repo"], revision=meta["revision"], dtype=torch.float32).eval()
    for ar in args.ar:
        items = samples(hf, tok, ar, args.cl, args.samples, seed=args.seed)
        np.savez(args.out / f"ar{ar}_cl{args.cl}_seed{args.seed}.npz",
                 **{f"{i}/{k}": v for i, item in enumerate(items) for k, v in item.items()})
        print(ar, len(items), flush=True)


if __name__ == "__main__":
    main()
