"""Quantize the static SmolLM2 ONNX graphs to QDQ for the ONNX Runtime QNN EP on HTP v68.

Recipe (constraints of v68, see README):
    activations  uint16, asymmetric, per tensor (MinMax over the calibration set)
    weights      int8, symmetric, per output channel (all projections are 1x1 Conv)
    KV cache     uint8: graph inputs/outputs past_*, the Concat that appends the new
                 entries, and the data-movement ops between that Concat and the MatMul.
                 v68 has no 16-bit x 16-bit MatMul.
Type changes between neighbouring tensors are bridged by ORT's automatic converts.

Usage: quantize_qdq.py ONNX_DIR OUT_DIR --cl 1024 --samples 24
"""

import argparse
import json
import pathlib

import onnx
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize
from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config, qnn_preprocess_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from calibration import samples

MOVERS = {"Squeeze", "Unsqueeze", "Reshape", "Transpose"}


def kv_overrides(model: onnx.ModelProto) -> dict[str, list[dict]]:
    u8 = [{"quant_type": QuantType.QUInt8}]
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    tensors = {i.name for i in model.graph.input if i.name.startswith("past_")}
    tensors |= {o.name for o in model.graph.output if o.name.startswith("past_")}
    for node in model.graph.node:
        if node.op_type == "Concat" and any(i.startswith("past_") for i in node.input):
            name = node.output[0]
            tensors.add(name)
            while True:  # follow data-movement ops down to the MatMul
                nxt = consumers.get(name, [])
                if len(nxt) != 1 or nxt[0].op_type not in MOVERS:
                    if not any(c.op_type == "MatMul" for c in nxt):
                        raise SystemExit(f"FATAL KV concat {node.name} does not reach a MatMul")
                    break
                name = nxt[0].output[0]
                tensors.add(name)
    return {t: u8 for t in sorted(tensors)}


class Reader(CalibrationDataReader):
    def __init__(self, items):
        self.items = iter(items)

    def get_next(self):
        return next(self.items, None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx_dir", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--cl", type=int, nargs="+", default=[1024])
    ap.add_argument("--ar", type=int, nargs="+", default=[128, 1])
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--kv-bits", type=int, choices=[8, 16], default=8,
                    help="16 is a CPU-only diagnostic: v68 cannot run 16x16 MatMul")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.onnx_dir / "export.json").read_text())
    tok = AutoTokenizer.from_pretrained(meta["repo"], revision=meta["revision"])
    hf = AutoModelForCausalLM.from_pretrained(meta["repo"], revision=meta["revision"], dtype=torch.float32).eval()
    report = {}
    for cl in args.cl:
        for ar in args.ar:
            stem = f"smollm2_135m_ar{ar}_cl{cl}"
            src = args.onnx_dir / f"{stem}.onnx"
            pre = args.out / f"{stem}.pre.onnx"
            dst = args.out / f"{stem}.qdq.onnx"
            # Writes `pre` only when it changed the graph (e.g. fused a pattern).
            modified = qnn_preprocess_model(str(src), str(pre))
            model = onnx.load(str(pre if modified else src))
            overrides = kv_overrides(model) if args.kv_bits == 8 else {}
            config = get_qnn_qdq_config(
                model,
                Reader(samples(hf, tok, ar, cl, args.samples)),
                activation_type=QuantType.QUInt16,
                weight_type=QuantType.QInt8,
                weight_symmetric=True,
                per_channel=True,
                init_overrides=overrides,
            )
            quantize(model, str(dst), config)
            pre.unlink(missing_ok=True)
            report[dst.name] = {"preprocessed": modified, "kv_uint8_tensors": len(overrides), "samples": args.samples}
            print(dst.name, report[dst.name], flush=True)
    (args.out / "quantize.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
