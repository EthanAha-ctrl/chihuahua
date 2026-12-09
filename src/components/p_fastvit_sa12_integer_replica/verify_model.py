"""Checks of model.py (IntFastViT) against a capture, and against replica.py.

    wiring   one traced forward: every layer of the HN runs once and takes its inputs from the layers the HN names
    M1       every layer module, given HSim's own layer inputs, reproduces HSim's layer output
    M2       the whole module, from the uint8 images, reproduces every layer output and the logits of HSim
    replica  the module and the graph interpreter of replica.py give the same integers on --images-capture
    state    a second module filled through load_state_dict gives the same output; writeback_targets() equals
             the kernels and biases of the capture

Loading the capture already fails if the layer sets, the layer classes or the op sequences differ. Every check
exits with status 1 on any difference. Runs in the DFC environment of component f:

    python verify_model.py --capture ../../../artifacts/p/capture_val2
    python verify_model.py --capture ../../../artifacts/p/perturb002/capture --checks replica \
        --images-capture ../../../artifacts/p/capture_val64
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from model import IntFastViT
from replica import Replica
from verify import compare
from intops import writable

CHECKS = ["wiring", "M1", "M2", "replica", "state"]


def check_layers(model: IntFastViT, tensors, device, verbose) -> list:
    failures: list = []
    for name, layer in model.layers().items():
        if layer is model.output:
            continue
        count = len(model.hn_inputs[name]) or 1
        inputs = [torch.as_tensor(tensors[f"layer|{name}|in{i}"], dtype=torch.int64, device=device)
                  for i in range(count)]
        compare(name, layer(*inputs), tensors[f"layer|{name}|out0"], failures, verbose)
    return failures


def check_chain(model: IntFastViT, outputs, tensors, logits, verbose) -> list:
    failures: list = []
    for name, value in outputs.items():
        if name != model.output.hn_name:
            compare(name, value, tensors[f"layer|{name}|out0"], failures, verbose)
    got = model.logits(outputs[model.output.hn_name]).cpu().numpy().reshape(logits.shape)
    if not np.array_equal(got.astype(np.float32), logits.astype(np.float32)):
        failures.append("logits")
        print(f"  logits: max |diff| {np.abs(got - logits).max():g}")
    return failures


def check_replica(model: IntFastViT, capture: Path, images: np.ndarray, device, batch: int) -> list:
    replica = Replica(capture, device)
    failures = []
    for start in range(0, len(images), batch):
        chunk = torch.as_tensor(images[start:start + batch], device=device)
        want = replica.forward(chunk)[replica.output_layer]
        if not torch.equal(model(chunk), want):
            failures.append(f"images {start}..{start + len(chunk) - 1}")
            print(f"  images {start}..{start + len(chunk) - 1}: outputs differ")
    return failures


def check_state(model: IntFastViT, capture: Path, params, images: np.ndarray, device) -> list:
    failures = []
    other = IntFastViT().load_capture(capture)
    with torch.no_grad():
        for value in other.state_dict().values():
            value.zero_()
    other.load_state_dict(model.state_dict())
    other.to(device)
    chunk = torch.as_tensor(images[:2], device=device)
    if not torch.equal(other(chunk), model(chunk)):
        failures.append("load_state_dict")
        print("  the module filled through load_state_dict gives another output")
    targets = model.writeback_targets()
    keys = writable(params.files)
    missing = [key for key in keys if key not in targets]
    different = [key for key in keys if key in targets and not np.array_equal(targets[key], params[key])]
    for key in missing + different:
        failures.append(key)
        print(f"  writeback_targets: {key} {'is missing' if key in missing else 'differs from the capture'}")
    print(f"  {len(model.state_dict())} arrays in the state_dict, {len(keys)} writable kernels and biases")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--capture", type=Path, required=True, help="capture that fills the module")
    parser.add_argument("--images-capture", type=Path, help="images of the replica check (default: --capture)")
    parser.add_argument("--checks", nargs="+", default=CHECKS, choices=CHECKS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = IntFastViT().load_capture(args.capture).to(args.device)
    params = np.load(args.capture / "params.npz")
    tensors = np.load(args.capture / "tensors.npz")
    images = np.load(args.capture / "images.npy")
    logits = np.load(args.capture / "logits.npy")
    print(f"[model] {len(model.layers())} layers, {sum(len(l.ops) for l in model.layers().values())} ops", flush=True)

    failed = False
    traced = None
    with torch.no_grad():
        for check in args.checks:
            print(f"[{check}]", flush=True)
            start = time.time()
            if check in ("wiring", "M2") and traced is None:
                traced = model.traced_forward(torch.as_tensor(images, device=args.device))
            if check == "wiring":
                failures = model.check_wiring(traced[1])
                for line in failures:
                    print(f"  {line}")
            elif check == "M1":
                failures = check_layers(model, tensors, args.device, args.verbose)
            elif check == "M2":
                failures = check_chain(model, traced[0], tensors, logits, args.verbose)
            elif check == "replica":
                source = args.images_capture or args.capture
                failures = check_replica(model, args.capture, np.load(source / "images.npy"), args.device, args.batch)
            else:
                failures = check_state(model, args.capture, params, images, args.device)
            verdict = "PASS" if not failures else f"FAIL: {len(failures)} items"
            print(f"[{check}] {verdict} ({time.time() - start:.1f} s)", flush=True)
            failed |= bool(failures)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
