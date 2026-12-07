"""Print float-ONNX versus qnn-net-run --debug values for chosen tensors (path 6 diagnostic).

Usage: peek_tensors.py FLOAT_ONNX INPUT_LIST_LINE_FILE NET_RUN_DEBUG_DIR TENSOR [TENSOR ...]
"""

import pathlib
import re
import sys

import numpy as np
import onnx
import onnxruntime as ort


def main() -> None:
    onnx_path, listing, out_dir, names = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), sys.argv[4:]
    model = onnx.load(onnx_path)
    for o in names:
        model.graph.output.append(onnx.helper.make_tensor_value_info(o, onnx.TensorProto.FLOAT, None))
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    shapes = {i.name: list(i.shape) for i in sess.get_inputs()}
    feed = {}
    for part in listing.read_text().split():
        n, path = part.split(":=")
        feed[n] = np.fromfile(path, dtype=np.float32).astype(np.int32 if n == "input_ids" else np.float32).reshape(shapes[n])
    ref = dict(zip(names, sess.run(names, feed)))
    for o in names:
        files = [p for p in out_dir.rglob("*.raw") if p.stem == re.sub(r"[^0-9A-Za-z_]", "_", o)]
        g = np.fromfile(files[0], dtype=np.float32)
        r = ref[o].reshape(-1)
        print(o, ref[o].shape, "files", len(files))
        print("   ref", np.round(r[:6], 4), "min/max", round(float(r.min()), 3), round(float(r.max()), 3))
        print("   dlc", np.round(g[:6], 4), "min/max", round(float(g.min()), 3), round(float(g.max()), 3))
        print("   corr", round(float(np.corrcoef(r, g)[0, 1]), 4))


if __name__ == "__main__":
    main()
