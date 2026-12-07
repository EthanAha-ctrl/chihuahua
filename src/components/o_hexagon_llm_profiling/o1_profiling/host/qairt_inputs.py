"""Inputs for QAIRT-native quantization (path 6): calibration raw files and KV-cache overrides.

1. Calibration: each sample of a dump_calibration.py .npz is written as one float32 raw file
   per graph input (input_ids too), listed in qairt-quantizer's input-list format
   ("name:=path name:=path ..." per line).
2. Overrides: Genie copies the raw 8-bit cache from a graph's outputs into its inputs and
   from the prefill graph to the decode graph, so every tensor that holds the keys (or the
   values) of one layer must carry one and the same encoding in both graphs: the graph input
   past_*_in, the output past_*_out, the Concat that appends the new entries and the
   data-movement ops down to the attention MatMul (quantize_qdq.kv_overrides). The shared range
   per layer and per K/V is the union of the uint8 ranges that the path 7 QDQ graphs (all AR
   variants given) assign to those tensors.

Usage: qairt_inputs.py FLOAT_ONNX CALIB_NPZ OUT_DIR --qdq QDQ_ONNX [QDQ_ONNX ...] [--samples 8]
"""

import argparse
import collections
import json
import pathlib
import re

import numpy as np
import onnx
from onnx import numpy_helper

from quantize_qdq import MOVERS
from static_smollm2 import MASK_NEG


def kv_groups(model: onnx.ModelProto) -> dict[str, tuple[str, int]]:
    """Map every KV-cache tensor to (kind, layer), kind in {"key", "value"}."""
    groups = {}
    io = [i.name for i in model.graph.input] + [o.name for o in model.graph.output]
    for name in io:
        m = re.fullmatch(r"past_(key|value)_(\d+)_(in|out)", name)
        if m:
            groups[name] = (m.group(1), int(m.group(2)))
    consumers = collections.defaultdict(list)
    for node in model.graph.node:
        for name in node.input:
            consumers[name].append(node)
    for node in model.graph.node:
        tags = {groups[i] for i in node.input if i in groups}
        if node.op_type == "Concat" and tags:
            (tag,) = tags
            name = node.output[0]
            groups[name] = tag
            while len(consumers[name]) == 1 and consumers[name][0].op_type in MOVERS:
                name = consumers[name][0].output[0]
                groups[name] = tag
    return groups


def uint8_ranges(qdq: onnx.ModelProto, groups: dict) -> dict[tuple[str, int], list[float]]:
    inits = {i.name: numpy_helper.to_array(i) for i in qdq.graph.initializer}
    ranges = {}
    for node in qdq.graph.node:
        if node.op_type == "QuantizeLinear":
            name = node.input[0]
        elif node.op_type == "DequantizeLinear":
            name = node.output[0]
        else:
            continue
        if name not in groups or inits[node.input[2]].dtype != np.uint8:
            continue
        scale, zero = float(inits[node.input[1]]), int(inits[node.input[2]])
        lo, hi = (0 - zero) * scale, (255 - zero) * scale
        r = ranges.setdefault(groups[name], [lo, hi])
        r[0], r[1] = min(r[0], lo), max(r[1], hi)
    return ranges


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("float_onnx", type=pathlib.Path)
    ap.add_argument("calib", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--qdq", type=pathlib.Path, nargs="+", required=True)
    ap.add_argument("--samples", type=int, default=8)
    args = ap.parse_args()
    raw = args.out / "calib_raw"
    raw.mkdir(parents=True, exist_ok=True)
    data = np.load(args.calib)
    items = collections.defaultdict(dict)
    for key in data.files:
        i, name = key.split("/", 1)
        items[int(i)][name] = data[key]
    lines = []
    for i in sorted(items)[: args.samples]:
        parts = []
        for name, arr in items[i].items():
            path = raw / f"s{i}_{name}.raw"
            # qairt-quantizer reads every raw input as float32 (no native input files), including
            # input_ids; int32 bytes would be misread and calibrate on garbage token ids.
            arr.astype(np.float32).tofile(path)
            parts.append(f"{name}:={path}")
        lines.append(" ".join(parts))
    (args.out / "input_list.txt").write_text("\n".join(lines) + "\n")

    shared: dict[tuple[str, int], list[float]] = {}
    for q in args.qdq:
        qm = onnx.load(str(q))
        for tag, (lo, hi) in uint8_ranges(qm, kv_groups(qm)).items():
            r = shared.setdefault(tag, [lo, hi])
            r[0], r[1] = min(r[0], lo), max(r[1], hi)
    groups = kv_groups(onnx.load(str(args.float_onnx), load_external_data=False))
    missing = sorted({t for t in groups.values()} - set(shared))
    if missing:
        raise SystemExit(f"FATAL no uint8 range for KV groups {missing[:4]}")
    enc = {}
    for name, tag in groups.items():
        lo, hi = shared[tag]
        scale = (hi - lo) / 255
        offset = int(round(lo / scale))
        enc[name] = [{"bitwidth": 8, "dtype": "int", "is_symmetric": "False", "min": offset * scale,
                      "max": (offset + 255) * scale, "scale": scale, "offset": offset}]
    # Genie also requires the other inputs shared by both graphs to carry identical encodings;
    # their ranges are known exactly, so they are fixed rather than calibrated. The same holds
    # for every softmax output: calibrated on long contexts its maximum stays well below 1, and
    # in a short context (a few filled cache slots) the attention weights then saturate.
    fixed = {"position_ids_cos": (-1.0, 1.0), "position_ids_sin": (-1.0, 1.0), "attention_mask": (MASK_NEG, 0.0)}
    float_model = onnx.load(str(args.float_onnx), load_external_data=False)
    fixed.update({n.output[0]: (0.0, 1.0) for n in float_model.graph.node if n.op_type == "Softmax"})
    for name, (lo, hi) in fixed.items():
        scale = (hi - lo) / 65535
        enc[name] = [{"bitwidth": 16, "dtype": "int", "is_symmetric": "False", "min": lo, "max": hi,
                      "scale": scale, "offset": int(round(lo / scale))}]
    (args.out / "kv8_overrides.json").write_text(json.dumps({"activation_encodings": enc, "param_encodings": {}}, indent=1))
    print({"samples": len(lines), "pinned_tensors": len(enc), "kv_groups": len(shared)})


if __name__ == "__main__":
    main()
