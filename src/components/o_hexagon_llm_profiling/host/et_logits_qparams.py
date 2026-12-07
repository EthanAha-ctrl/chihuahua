"""Quantization parameters of the logits output of the ExecuTorch QNN decoder (path 5).

qnn_llama_runner dumps logits as raw uint16; their scale and zero point are those of the
last dequantize node feeding the graph output in the exported QDQ program (decode_qdq.pt2).

Usage: et_logits_qparams.py ARTIFACT_DIR  (writes logits_qparams.json there)
"""

import json
import pathlib
import sys

import torch
import torchao.quantization.pt2e  # noqa: F401  registers quantized_decomposed ops for deserialization
import executorch.backends.qualcomm.builders  # noqa: F401  registers qnn_custom ops


def main() -> None:
    art = pathlib.Path(sys.argv[1])
    ep = torch.export.load(str(art / "decode_qdq.pt2"))
    g = ep.graph_module.graph
    out_node = next(n for n in g.nodes if n.op == "output")
    logits = out_node.args[0][0]
    node, path = logits, []
    while node.op == "call_function" and "dequantize" not in str(node.target):
        path.append(str(node.target))
        node = node.args[0]
    if "dequantize" not in str(node.target):
        raise SystemExit(f"FATAL no dequantize on the logits path: {path}")
    scale, zero, qmin, qmax, dtype = node.args[1:6]
    rec = {"scale": float(scale), "zero_point": int(zero), "qmin": int(qmin), "qmax": int(qmax),
           "dtype": str(dtype), "target": str(node.target), "between": path}
    (art / "logits_qparams.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
