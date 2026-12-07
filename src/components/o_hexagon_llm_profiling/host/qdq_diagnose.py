"""Per-tensor SQNR between a float graph and its QDQ version, on one calibration sample.

Every float tensor produced by a compute node in the float graph that also exists, under
the same name, in the QDQ graph is exposed as an output of both. In the QDQ graph that
tensor is the operator's result computed from dequantized inputs, i.e. it carries all
quantization error accumulated upstream. Rows are printed in graph order; the first sharp
drop marks the culprit.

Usage: qdq_diagnose.py FLOAT_ONNX QDQ_ONNX --ar 1 --cl 1024
"""

import argparse
import json
import pathlib

import numpy as np
import onnx
import onnxruntime as ort
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from calibration import samples


def expose(path: pathlib.Path, names: list[str], out: pathlib.Path) -> None:
    m = onnx.load(str(path))
    have = {o.name for o in m.graph.output}
    for n in names:
        if n not in have:
            m.graph.output.append(onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, None))
    onnx.save(m, str(out))


def sqnr(ref: np.ndarray, got: np.ndarray) -> float:
    noise = float(np.mean((ref.astype(np.float64) - got) ** 2))
    power = float(np.mean(ref.astype(np.float64) ** 2))
    return 10 * np.log10(power / noise) if noise > 0 else float("inf")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("float_onnx", type=pathlib.Path)
    ap.add_argument("qdq_onnx", type=pathlib.Path)
    ap.add_argument("--ar", type=int, default=1)
    ap.add_argument("--cl", type=int, default=1024)
    args = ap.parse_args()
    meta = json.loads((args.float_onnx.parent / "export.json").read_text())
    tok = AutoTokenizer.from_pretrained(meta["repo"], revision=meta["revision"])
    hf = AutoModelForCausalLM.from_pretrained(meta["repo"], revision=meta["revision"], dtype=torch.float32).eval()
    feed = samples(hf, tok, args.ar, args.cl, 1, seed=123)[0]
    fm = onnx.load(str(args.float_onnx), load_external_data=False)
    qm = onnx.load(str(args.qdq_onnx), load_external_data=False)
    q_names = {o for n in qm.graph.node for o in n.output}
    typed = onnx.shape_inference.infer_shapes(fm)
    is_float = {v.name for v in typed.graph.value_info if v.type.tensor_type.elem_type == onnx.TensorProto.FLOAT}
    skip = {"Constant", "Shape", "Cast"}
    names = [o for n in fm.graph.node if n.op_type not in skip for o in n.output if o in q_names and o in is_float]
    work = args.qdq_onnx.parent
    f_aug, q_aug = work / "diag_float.onnx", work / "diag_qdq.onnx"
    expose(args.float_onnx, names, f_aug)
    expose(args.qdq_onnx, names, q_aug)
    fo = ort.InferenceSession(str(f_aug), providers=["CPUExecutionProvider"]).run(names, feed)
    qo = ort.InferenceSession(str(q_aug), providers=["CPUExecutionProvider"]).run(names, feed)
    producer = {o: n.op_type for n in fm.graph.node for o in n.output}
    rows = [(name, producer[name], sqnr(a, b)) for name, a, b in zip(names, fo, qo)]
    for name, op, s in rows:
        print(f"{s:8.2f} dB  {op:12s} {name}")
    print("--- worst")
    for name, op, s in sorted(rows, key=lambda r: r[2])[:20]:
        print(f"{s:8.2f} dB  {op:12s} {name}")
    f_aug.unlink()
    q_aug.unlink()


if __name__ == "__main__":
    main()
