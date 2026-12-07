"""Replay Genie's dumped AR-1 inputs through the float ONNX graph and compare the logits.

Inputs are dequantized with the encodings of Genie's spec dump; the dumped uint16 logits are
dequantized the same way. Reports, per step, the top token of each and the logit error.

Usage: replay_genie_dump.py FLOAT_ONNX DUMP_ROOT GRAPH STEPS...
"""

import json
import pathlib
import sys

import numpy as np
import onnxruntime as ort

DT = {"QNN_DATATYPE_UFIXED_POINT_16": np.uint16, "QNN_DATATYPE_UFIXED_POINT_8": np.uint8, "QNN_DATATYPE_INT_32": np.int32}


def main() -> None:
    onnx_path, root, graph, steps = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3], map(int, sys.argv[4:])
    spec = json.loads((root / "text_primary" / f"spec.{graph}.json").read_text())
    enc = {t["name"]: t for t in spec["inputs"] + spec["outputs"]}
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    shapes = {i.name: list(i.shape) for i in sess.get_inputs()}
    d = root / "text_primary" / graph

    def load(step, io, name):
        t = enc[name]
        raw = np.fromfile(d / f"{step:03d}_{io}_{name}", DT[t["dtype"]])
        if t["dtype"] == "QNN_DATATYPE_INT_32":
            return raw
        return (raw.astype(np.float64) + t["offset"][0]) * t["scale"][0]

    for step in steps:
        feed = {n: load(step, "in", n).astype(np.int32 if n == "input_ids" else np.float32).reshape(shapes[n]) for n in shapes}
        ref = sess.run(["logits"], feed)[0].reshape(-1)
        got = load(step, "out", "logits").reshape(-1)
        print({"step": step, "input_id": int(feed["input_ids"].reshape(-1)[0]), "ref_top": int(ref.argmax()),
               "genie_logits_top": int(got.argmax()), "rel_max_err": float(np.abs(got - ref).max() / np.abs(ref).max())})


if __name__ == "__main__":
    main()
