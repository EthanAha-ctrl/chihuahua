"""Export one of the token-grid encoders to ONNX for the DFC of component f.

--model selects the network: fastvit_sa12 and fastvit_s12 from float_model.py (512 channels), regnetx_1.6gf from
float_regnet.py (912 channels). The model is exported in eval mode in its fused form, opset 13 as the ONNX files
of the Hailo Model Zoo, input (1, 3, S, S) and output (1, C, S/16, S/16) for --input-side S. The export is checked
against PyTorch with onnxruntime on a random input; a maximum absolute difference above --tolerance ends the
script with status 1. Next to the ONNX the script writes <name>.trial.alls, the model script of a trial compile.
Runs in the DFC environment of component f:

    python export_onnx.py --model fastvit_s12 --out ../../../artifacts/p/encoder_s12/encoder.onnx
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch

from float_model import FastViTEncoder
from float_regnet import RegNetXEncoder

MODELS = ("fastvit_sa12", "fastvit_s12", "regnetx_1.6gf")


def trial_model_script(attention_blocks: int) -> str:
    """DFC model script of a trial compile: on-chip normalization and optimization level 0. With attention, DFC
    names the two matmuls of attention block i matmul(2i-1) and matmul(2i); input 0 of the second is the softmax output, whose
    range is forced to [0, 1], because with random weights the calibrated range collapses to one value."""
    lines = [
        "normalization1 = normalization([123.675, 116.28, 103.53], [58.395, 57.12, 57.375])",
        "model_optimization_flavor(optimization_level=0, compression_level=0)",
        "model_optimization_config(checker_cfg, batch_norm_checker=False)",
    ]
    if attention_blocks:
        softmax_matmuls = ", ".join(f"matmul{2 * i}" for i in range(1, attention_blocks + 1))
        lines.append(f"quantization_param([{softmax_matmuls}], force_range_in=[0.0, 1.0], force_range_index=[0])")
    return "".join(f"{line}\n" for line in lines)


def build(args: argparse.Namespace) -> torch.nn.Module:
    attention = args.model == "fastvit_sa12"
    if not attention and (args.stage5 or args.heads != 16):
        raise SystemExit("--heads and --stage5 apply to fastvit_sa12 only")
    if args.model == "regnetx_1.6gf":
        return RegNetXEncoder()
    if attention:
        return FastViTEncoder(heads=args.heads, stage5=args.stage5, new_layer_scale=args.new_layer_scale)
    return FastViTEncoder(stage4="repmixer")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, default="fastvit_sa12")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--input-side", type=int, default=384)
    parser.add_argument("--heads", type=int, default=16, help="attention heads per block (fastvit_sa12: 16)")
    parser.add_argument("--stage5", action="store_true", help="append the fifth stage")
    parser.add_argument("--new-layer-scale", type=float, default=1e-5, help="initial layer scale of stage 5")
    parser.add_argument("--tolerance", type=float, default=1e-3)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    model = build(args).eval()
    if args.input_side % 16:
        raise SystemExit("--input-side must be a multiple of 16")
    images = torch.randn(1, 3, args.input_side, args.input_side)
    with torch.no_grad():
        reference = model(images)
        model.fuse()
        fused = model(images)
    fuse_error = float((fused - reference).abs().max())
    parameters = sum(p.numel() for p in model.parameters())
    print(f"[export] {parameters / 1e6:.2f} M parameters, output {tuple(fused.shape)}, "
          f"fusing changes the output by at most {fuse_error:.3g}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, images, str(args.out), opset_version=13, input_names=["images"],
                      output_names=["features"], do_constant_folding=True, dynamo=False)
    graph = onnx.load(str(args.out))
    onnx.checker.check_model(graph)
    print(f"[export] {args.out}: {dict(collections.Counter(node.op_type for node in graph.graph.node))}")

    session = onnxruntime.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    (exported,) = session.run(None, {"images": images.numpy()})
    error = float(np.abs(exported - fused.numpy()).max())
    scale = float(fused.abs().max())
    print(f"[export] onnxruntime against PyTorch: max |difference| {error:.3g} (output magnitude up to {scale:.3g})")
    if error > args.tolerance or fuse_error > args.tolerance:
        raise SystemExit(f"[export] FAIL: difference above {args.tolerance}")
    script = args.out.with_suffix(".trial.alls")
    script.write_text(trial_model_script(model.attention_blocks()))
    print(f"[export] {script}")
    print("[export] PASS")


if __name__ == "__main__":
    main()
