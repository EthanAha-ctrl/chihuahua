"""Export one of the token-grid encoders to ONNX for the DFC of component f.

--model selects the network: fastvit_sa12 and fastvit_s12 from float_model.py (512 channels), regnetx_1.6gf from
float_regnet.py (912 channels). The model is exported in eval mode in its fused form, opset 13 as the ONNX files
of the Hailo Model Zoo, input (1, C_in, S, S) and output (1, C, S/16, S/16) for --input-side S. The export is checked
against PyTorch with onnxruntime on a random input; a maximum absolute difference above --tolerance ends the
script with status 1. Next to the ONNX the script writes <name>.trial.alls, the model script of a trial compile.
--pretrained loads the Model Zoo weights into regnetx_1.6gf and checks them first: the trunk with the stride-2
stage 4 and the classifier must reproduce the logits of the Model Zoo ONNX at 224x224. --in-channels 6 takes two
frames along the channel axis; with --pretrained, two identical frames must reproduce the 3-channel network.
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


def trial_model_script(attention_blocks: int, frames: int = 1) -> str:
    """DFC model script of a trial compile: on-chip normalization and optimization level 0. With attention, DFC
    names the two matmuls of attention block i matmul(2i-1) and matmul(2i); input 0 of the second is the softmax output, whose
    range is forced to [0, 1], because with random weights the calibrated range collapses to one value."""
    lines = [
        f"normalization1 = normalization({[123.675, 116.28, 103.53] * frames}, {[58.395, 57.12, 57.375] * frames})",
        "model_optimization_flavor(optimization_level=0, compression_level=0)",
        "model_optimization_config(checker_cfg, batch_norm_checker=False)",
    ]
    if attention_blocks:
        softmax_matmuls = ", ".join(f"matmul{2 * i}" for i in range(1, attention_blocks + 1))
        lines.append(f"quantization_param([{softmax_matmuls}], force_range_in=[0.0, 1.0], force_range_index=[0])")
    return "".join(f"{line}\n" for line in lines)


def check_pretrained(model: RegNetXEncoder, args: argparse.Namespace) -> None:
    """Load the Model Zoo weights into `model` and check them, in double precision."""
    classifier = RegNetXEncoder(stage4_stride=2).double().eval()
    weight, bias = classifier.load_model_zoo(args.pretrained)
    images = torch.randn(2, 3, 224, 224, dtype=torch.double)
    with torch.no_grad():
        logits = classifier(images).mean(dim=(2, 3)) @ weight.T + bias
    session = onnxruntime.InferenceSession(str(args.pretrained), providers=["CPUExecutionProvider"])
    (reference,) = session.run(None, {session.get_inputs()[0].name: images.float().numpy()})
    error = float(np.abs(logits.numpy() - reference).max())
    print(f"[export] Model Zoo weights: logits at 224x224 against {args.pretrained.name}, max |difference| {error:.3g} "
          f"(logit magnitude up to {float(np.abs(reference).max()):.3g}), top-1 agrees "
          f"{int((logits.numpy().argmax(1) == reference.argmax(1)).sum())}/{len(reference)}")
    if error > args.tolerance:
        raise SystemExit(f"[export] FAIL: Model Zoo weights differ by more than {args.tolerance}")
    model.eval().load_model_zoo(args.pretrained)
    if model.frames > 1:
        single = RegNetXEncoder().double().eval()
        single.load_model_zoo(args.pretrained)
        frame = torch.randn(1, 3, args.input_side, args.input_side, dtype=torch.double)
        with torch.no_grad():
            error = float((model(torch.cat([frame] * model.frames, dim=1)) - single(frame)).abs().max())
        print(f"[export] {model.frames} identical frames against the 3-channel network: max |difference| {error:.3g}")
        if error > args.tolerance:
            raise SystemExit(f"[export] FAIL: the {3 * model.frames}-channel first layer does not reduce to 3 channels")


def build(args: argparse.Namespace) -> torch.nn.Module:

    attention = args.model == "fastvit_sa12"
    if not attention and (args.stage5 or args.heads != 16):
        raise SystemExit("--heads and --stage5 apply to fastvit_sa12 only")
    if args.model != "regnetx_1.6gf" and (args.pretrained or args.in_channels != 3):
        raise SystemExit("--pretrained and --in-channels apply to regnetx_1.6gf only")
    if args.model == "regnetx_1.6gf":
        model = RegNetXEncoder(in_channels=args.in_channels).double()
        if args.pretrained:
            check_pretrained(model, args)
        return model.float()
    if attention:
        return FastViTEncoder(heads=args.heads, stage5=args.stage5, new_layer_scale=args.new_layer_scale)
    return FastViTEncoder(stage4="repmixer")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, default="fastvit_sa12")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--input-side", type=int, default=384)
    parser.add_argument("--in-channels", type=int, default=3, choices=(3, 6),
                        help="6: current frame and one frame of history along the channel axis (regnetx_1.6gf)")
    parser.add_argument("--pretrained", type=Path, help="Model Zoo regnetx_1.6gf ONNX to take the weights from")
    parser.add_argument("--heads", type=int, default=16, help="attention heads per block (fastvit_sa12: 16)")
    parser.add_argument("--stage5", action="store_true", help="append the fifth stage")
    parser.add_argument("--new-layer-scale", type=float, default=1e-5, help="initial layer scale of stage 5")
    parser.add_argument("--tolerance", type=float, default=1e-3)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    model = build(args).eval()
    if args.input_side % 16:
        raise SystemExit("--input-side must be a multiple of 16")
    images = torch.randn(1, args.in_channels, args.input_side, args.input_side)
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
    script.write_text(trial_model_script(model.attention_blocks(), args.in_channels // 3))
    print(f"[export] {script}")
    print("[export] PASS")


if __name__ == "__main__":
    main()
