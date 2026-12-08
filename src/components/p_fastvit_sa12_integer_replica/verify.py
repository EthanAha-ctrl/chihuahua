"""Stage P2 checks: the PyTorch replica against the HSim tensors of a capture.

    ops     every atomic op, given HSim's own integer inputs, reproduces HSim's integer outputs
    T1      every layer, given HSim's own layer inputs, reproduces HSim's layer output
    T2      the whole network, chained from the uint8 images, reproduces every layer output and the logits
    T3      T2 results do not depend on the batch size (batch 1 against the full batch)

Every check prints the number of differing elements per op or layer and exits with status 1 if any differ.
Runs in the DFC environment of component f (it uses only numpy and torch from it):

    python verify.py --capture ../../../artifacts/p/capture_val2 --checks ops T1 T2 T3
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

import intops
from replica import Replica


def compare(name: str, got: torch.Tensor, want: np.ndarray, failures: list, verbose: bool) -> None:
    got_np = got.detach().cpu().numpy()
    if got_np.shape != want.shape:
        failures.append(name)
        print(f"  {name}: shape {got_np.shape} != {want.shape}")
        return
    bad = got_np != want
    if bad.any():
        failures.append(name)
        diff = np.abs(got_np.astype(np.float64) - want.astype(np.float64))
        index = np.argwhere(bad)[0].tolist()
        print(f"  {name}: {int(bad.sum())}/{bad.size} differ, max |diff| {diff.max():g}, first at {index}: "
              f"got {got_np[tuple(index)]} want {want[tuple(index)]}")
    elif verbose:
        print(f"  {name}: equal")


def check_ops(replica: Replica, tensors, device, verbose) -> list:
    failures: list = []
    for layer in replica.layers:
        for op in layer["ops"]:
            key = f"op|{op['name']}|"
            if f"{key}in0" not in tensors.files:
                raise SystemExit(f"{op['name']}: no op tensors in the capture (captured with --no-op-tensors?)")
            inputs = [torch.as_tensor(tensors[f"{key}in{i}"], dtype=torch.int64, device=device)
                      for i in range(len(op["preds"]))]
            outputs = intops.run_op(op, replica.arrays[op["name"]], inputs)
            for port, out in enumerate(outputs):
                compare(f"{op['name']} [{op['class']}]", out, tensors[f"{key}out{port}"], failures, verbose)
    return failures


def check_layers(replica: Replica, tensors, device, verbose) -> list:
    failures: list = []
    for layer in replica.layers:
        if layer["name"] == replica.output_layer:
            continue
        key = f"layer|{layer['name']}|"
        count = len(layer["flow_inputs"])
        inputs = [torch.as_tensor(tensors[f"{key}in{i}"], dtype=torch.int64, device=device) for i in range(count)]
        compare(layer["name"], replica.run_layer(layer, inputs), tensors[f"{key}out0"], failures, verbose)
    return failures


def check_chain(replica: Replica, tensors, images, logits, device, verbose, batch=None) -> tuple[list, dict]:
    failures: list = []
    chunks = [images] if batch is None else [images[i:i + batch] for i in range(0, len(images), batch)]
    pieces = [replica.forward(torch.as_tensor(c, device=device), keep=True) for c in chunks]
    outputs = {name: torch.cat([p[name] for p in pieces]) for name in pieces[0]}
    for layer in replica.layers:
        name = layer["name"]
        if name == replica.output_layer:
            continue
        compare(name, outputs[name], tensors[f"layer|{name}|out0"], failures, verbose)
    got_logits = replica.logits(outputs[replica.output_layer]).cpu().numpy().reshape(logits.shape)
    if not np.array_equal(got_logits.astype(np.float32), logits.astype(np.float32)):
        failures.append("logits")
        print(f"  logits: max |diff| {np.abs(got_logits - logits).max():g}")
    return failures, outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--checks", nargs="+", default=["ops", "T1", "T2", "T3"], choices=["ops", "T1", "T2", "T3"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    replica = Replica(args.capture, args.device)
    tensors = np.load(args.capture / "tensors.npz")
    images = np.load(args.capture / "images.npy")
    logits = np.load(args.capture / "logits.npy")
    failed = False
    t2_outputs = None
    for check in args.checks:
        print(f"[{check}]", flush=True)
        start = time.time()
        with torch.no_grad():
            if check == "ops":
                failures = check_ops(replica, tensors, args.device, args.verbose)
            elif check == "T1":
                failures = check_layers(replica, tensors, args.device, args.verbose)
            elif check == "T2":
                failures, t2_outputs = check_chain(replica, tensors, images, logits, args.device, args.verbose)
            else:
                failures, batch1 = check_chain(replica, tensors, images, logits, args.device, False, batch=1)
                if t2_outputs is not None:
                    for name, value in t2_outputs.items():
                        if not torch.equal(value, batch1[name]):
                            failures.append(f"{name} (batch 1 vs full batch)")
        verdict = "PASS" if not failures else f"FAIL: {len(failures)} items"
        print(f"[{check}] {verdict} ({len(images)} images, {time.time() - start:.1f} s)", flush=True)
        failed |= bool(failures)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
