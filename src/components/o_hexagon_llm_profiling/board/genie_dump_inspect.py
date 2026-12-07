"""Inspect Genie's debug tensor dumps (dialog "debug": dump-tensors) for one AR-1 step.

Prints, for the given dump directory and step, the input ids, where the attention mask is
open (raw value at its maximum), the RoPE table rows, and which cache slots of layer 0 hold
non-initial data. Used to compare our bundle with the working control bundle.

Usage: genie_dump_inspect.py DUMP_ROOT GRAPH STEP
"""

import json
import pathlib
import sys

import numpy as np


def main() -> None:
    root, graph, step = pathlib.Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    spec = json.loads((root / "text_primary" / f"spec.{graph}.json").read_text())
    d = root / "text_primary" / graph
    files = {p.name.split("_", 2)[2]: p for p in d.glob(f"{step:03d}_in_*")}
    dims = {}

    def walk(o):
        if isinstance(o, dict):
            if "name" in o and ("dims" in o or "dimensions" in o):
                dims[o["name"]] = o.get("dims", o.get("dimensions"))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(spec)
    print("spec sample:", json.dumps(spec)[:600])
    ids = np.fromfile(files["input_ids"], np.int32)
    print("input_ids", ids[:8])
    mask = np.fromfile(files["attention_mask"], np.uint16)
    open_cols = np.nonzero(mask == mask.max())[0]
    print("mask: size", mask.size, "max", mask.max(), "min", mask.min(), "open columns", open_cols[:10], "...", open_cols[-5:], "count", open_cols.size)
    cos = np.fromfile(files["position_ids_cos"], np.uint16)
    print("cos raw", cos[:8], "sin raw", np.fromfile(files["position_ids_sin"], np.uint16)[:8])
    k = np.fromfile(files["past_key_0_in"], np.uint8)
    v = np.fromfile(files["past_value_0_in"], np.uint8)
    print("past_key_0_in size", k.size, "first bytes", k[:8], "unique count", np.unique(k).size)
    kk = k.reshape(-1, 64, k.size // (64 * (k.size // (64 * 1023)) or 1)) if False else None
    for name, arr, layout in (("key", k, "HDL"), ("value", v, "HLD")):
        h = arr.size // (64 * 1023)
        a = arr.reshape(h, 64, 1023) if layout == "HDL" else arr.reshape(h, 1023, 64).transpose(0, 2, 1)
        base = np.bincount(arr).argmax()
        used = np.nonzero((a != base).any(axis=(0, 1)))[0]
        print(f"{name}: heads {h}, fill byte {base}, slots with data {used[:6]} ... {used[-3:]} count {used.size}")


if __name__ == "__main__":
    main()
