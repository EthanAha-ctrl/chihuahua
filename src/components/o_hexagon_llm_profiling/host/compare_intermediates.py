"""Locate the first diverging tensor between the float ONNX graph and a quantized DLC (path 6).

qnn-net-run --debug writes every intermediate tensor (dequantized to float32). QAIRT names
tensors after the ONNX ones with non-alphanumerics replaced by '_'. Each matched tensor is
compared by SQNR, in ONNX graph order.

Usage: compare_intermediates.py FLOAT_ONNX INPUT_LIST_LINE_FILE NET_RUN_DEBUG_DIR
"""

import pathlib
import re
import sys

import numpy as np
import onnx
import onnxruntime as ort


def sanitize(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z_]", "_", name)


def main() -> None:
    onnx_path, listing, out_dir = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
    model = onnx.load(onnx_path)
    typed = onnx.shape_inference.infer_shapes(model)
    floats = {v.name for v in typed.graph.value_info if v.type.tensor_type.elem_type == onnx.TensorProto.FLOAT}
    order = [o for n in model.graph.node if n.op_type not in ("Constant",) for o in n.output if o in floats]
    files = {p.stem: p for p in out_dir.rglob("*.raw")}
    names = [o for o in order if sanitize(o) in files]
    for o in names:
        model.graph.output.append(onnx.helper.make_tensor_value_info(o, onnx.TensorProto.FLOAT, None))
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    shapes = {i.name: list(i.shape) for i in sess.get_inputs()}
    feed = {}
    for part in listing.read_text().split():
        name, path = part.split(":=")
        feed[name] = np.fromfile(path, dtype=np.float32).astype(np.int32 if name == "input_ids" else np.float32).reshape(shapes[name])
    ref = dict(zip(names, sess.run(names, feed)))
    print(f"matched {len(names)} of {len(order)} float tensors")
    shown = 0
    for o in names:
        r = ref[o].astype(np.float64).reshape(-1)
        g = np.fromfile(files[sanitize(o)], dtype=np.float32).astype(np.float64)
        if g.size != r.size:
            print(f"  size mismatch {o}: {g.size} vs {r.size}")
            continue
        noise = np.mean((r - g) ** 2)
        s = 10 * np.log10(np.mean(r**2) / noise) if noise > 0 else float("inf")
        if s < 25 or shown < 12:
            print(f"{s:8.2f} dB  {o}")
            shown += 1
        if s < 10:
            break


if __name__ == "__main__":
    main()
