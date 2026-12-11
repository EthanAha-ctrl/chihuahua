"""Export the token-grid encoder of float_regnet.py, the modified regnetx_1.6gf, to ONNX for the DFC of component f.

The model is exported in eval mode, opset 13, input (1, C_in, S, S) and output (1, D, S/16, S/16) for
--input-side S, D = 912 or the width given by --project. The export is checked against PyTorch with onnxruntime on a random input; a maximum absolute
difference above --tolerance ends the script with status 1. Next to the ONNX the script writes <name>.trial.alls,
the model script of a trial compile.
--pretrained loads the Model Zoo weights and checks them first: the trunk with the stride-2 stage 4 and the
classifier must reproduce the logits of the Model Zoo ONNX at 224x224. --in-channels 6 takes two frames along
the channel axis; with --pretrained, two identical frames must reproduce the 3-channel network.
Runs in the DFC environment of component f:

    python export_onnx.py --in-channels 6 --pretrained ../../../artifacts/p/regnetx_1.6gf.onnx \
        --out ../../../artifacts/p/encoder_regnet_zoo_6ch/encoder.onnx
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch

from float_regnet import RegNetXEncoder


def trial_model_script(frames: int = 1) -> str:
    """DFC model script of a trial compile: on-chip normalization of every frame and optimization level 0."""
    lines = [
        f"normalization1 = normalization({[123.675, 116.28, 103.53] * frames}, {[58.395, 57.12, 57.375] * frames})",
        "model_optimization_flavor(optimization_level=0, compression_level=0)",
        "model_optimization_config(checker_cfg, batch_norm_checker=False)",
    ]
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
        single = RegNetXEncoder(project=args.project).double().eval()
        single.load_model_zoo(args.pretrained)
        if single.projection is not None:
            single.projection.load_state_dict(model.projection.state_dict())
        frame = torch.randn(1, 3, args.input_side, args.input_side, dtype=torch.double)
        with torch.no_grad():
            error = float((model(torch.cat([frame] * model.frames, dim=1)) - single(frame)).abs().max())
        print(f"[export] {model.frames} identical frames against the 3-channel network: max |difference| {error:.3g}")
        if error > args.tolerance:
            raise SystemExit(f"[export] FAIL: the {3 * model.frames}-channel first layer does not reduce to 3 channels")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--input-side", type=int, default=384)
    parser.add_argument("--in-channels", type=int, default=3, choices=(3, 6),
                        help="6: current frame and one frame of history along the channel axis")
    parser.add_argument("--project", type=int, default=0,
                        help="width of a 1x1 projection after stage 4, e.g. 640 for Gemma 3 270M; 0 for none")
    parser.add_argument("--pretrained", type=Path, help="Model Zoo regnetx_1.6gf ONNX to take the weights from")
    parser.add_argument("--tolerance", type=float, default=1e-3)
    args = parser.parse_args()
    if args.input_side % 16:
        raise SystemExit("--input-side must be a multiple of 16")

    torch.manual_seed(args.seed)
    model = RegNetXEncoder(in_channels=args.in_channels, project=args.project).double().eval()
    if args.pretrained:
        check_pretrained(model, args)
    model = model.float()
    images = torch.randn(1, args.in_channels, args.input_side, args.input_side)
    with torch.no_grad():
        reference = model(images)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"[export] {parameters / 1e6:.2f} M parameters, output {tuple(reference.shape)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, images, str(args.out), opset_version=13, input_names=["images"],
                      output_names=["features"], do_constant_folding=True, dynamo=False)
    graph = onnx.load(str(args.out))
    onnx.checker.check_model(graph)
    print(f"[export] {args.out}: {dict(collections.Counter(node.op_type for node in graph.graph.node))}")

    session = onnxruntime.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    (exported,) = session.run(None, {"images": images.numpy()})
    error = float(np.abs(exported - reference.numpy()).max())
    scale = float(reference.abs().max())
    print(f"[export] onnxruntime against PyTorch: max |difference| {error:.3g} (output magnitude up to {scale:.3g})")
    if error > args.tolerance:
        raise SystemExit(f"[export] FAIL: difference above {args.tolerance}")
    script = args.out.with_suffix(".trial.alls")
    script.write_text(trial_model_script(args.in_channels // 3))
    print(f"[export] {script}")
    print("[export] PASS")


if __name__ == "__main__":
    main()
