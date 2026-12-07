"""Compare qnn-net-run logits with the float ONNX graph on the same raw inputs.

Usage: compare_logits.py FLOAT_ONNX INPUT_LIST_LINE_FILE NET_RUN_OUTPUT_DIR
"""

import pathlib
import sys

import numpy as np
import onnxruntime as ort


def main() -> None:
    onnx_path, listing, out_dir = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    shapes = {i.name: [d for d in i.shape] for i in sess.get_inputs()}
    feed = {}
    for part in listing.read_text().split():
        name, path = part.split(":=")
        arr = np.fromfile(path, dtype=np.float32)  # all calibration raw files are float32
        feed[name] = arr.astype(np.int32 if name == "input_ids" else np.float32).reshape(shapes[name])
    ref = sess.run(["logits"], feed)[0].reshape(-1)
    files = sorted(out_dir.rglob("logits*.raw"))
    if not files:
        raise SystemExit(f"FATAL no logits output under {out_dir}: {sorted(p.name for p in out_dir.rglob('*'))[:10]}")
    raw = np.fromfile(files[0], dtype=np.float32)
    if raw.size != ref.size:
        raw = np.fromfile(files[0], dtype=np.uint16)
        raise SystemExit(f"FATAL logits are not float32 ({files[0].name}, {raw.size} elements of uint16?)")
    err = float(np.abs(raw - ref).max() / np.abs(ref).max())
    agree = float((raw.reshape(-1, 49152).argmax(-1) == ref.reshape(-1, 49152).argmax(-1)).mean())
    print({"file": files[0].name, "rel_max_err": err, "argmax_agreement": agree,
           "ref_top": int(ref.reshape(-1, 49152)[-1].argmax()), "dlc_top": int(raw.reshape(-1, 49152)[-1].argmax())})


if __name__ == "__main__":
    main()
