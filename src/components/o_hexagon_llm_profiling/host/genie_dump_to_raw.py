"""Turn one step of a Genie tensor dump into float32 raw inputs and a one-line input list.

The bytes are dequantized with the encodings of Genie's spec dump, so qnn-net-run (which
quantizes float inputs with the same encodings) reproduces Genie's exact input bytes.

Usage: genie_dump_to_raw.py DUMP_ROOT GRAPH STEP OUT_DIR
"""

import json
import pathlib
import sys

import numpy as np

DT = {"QNN_DATATYPE_UFIXED_POINT_16": np.uint16, "QNN_DATATYPE_UFIXED_POINT_8": np.uint8, "QNN_DATATYPE_INT_32": np.int32}


def main() -> None:
    root, graph, step, out = pathlib.Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), pathlib.Path(sys.argv[4])
    spec = json.loads((root / "text_primary" / f"spec.{graph}.json").read_text())
    (out / "raw").mkdir(parents=True, exist_ok=True)
    parts = []
    for t in spec["inputs"]:
        raw = np.fromfile(root / "text_primary" / graph / f"{step:03d}_in_{t['name']}", DT[t["dtype"]])
        val = raw.astype(np.float32) if t["dtype"] == "QNN_DATATYPE_INT_32" else ((raw.astype(np.float64) + t["offset"][0]) * t["scale"][0]).astype(np.float32)
        path = out / "raw" / f"{t['name']}.raw"
        val.tofile(path)
        parts.append(f"{t['name']}:={path}")
    (out / "input_list.txt").write_text(" ".join(parts) + "\n")
    print(len(parts), "inputs")


if __name__ == "__main__":
    main()
