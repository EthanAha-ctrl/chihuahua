"""Export SmolLM2-135M-Instruct to static-shape ONNX graphs (AR-N prefill, AR-1 decode).

Before exporting, the static model is checked against the transformers reference: a prompt
is prefilled with the AR-N graph and continued token by token with the AR-1 graph, and the
logits must match the reference forward pass. Any mismatch stops the export.

Usage: export_onnx.py OUT_DIR --cl 512 1024 --ar 128
"""

import argparse
import json
import pathlib

import onnx
import torch
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

from static_smollm2 import CacheState, StaticSmolLM2

REPO = "HuggingFaceTB/SmolLM2-135M-Instruct"


def check_against_reference(hf, tok, ar: int, cl: int, layout: str = "conv") -> float:
    text = tok.apply_chat_template(
        [{"role": "user", "content": "Describe how a quadruped robot keeps its balance on rough ground."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tok(text)["input_ids"]
    ids = ids + tok(" A quadruped robot keeps its balance by", add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        ref = hf(torch.tensor([ids])).logits[0]
        prefill = StaticSmolLM2(hf, ar, cl, layout).eval()
        decode = StaticSmolLM2(hf, 1, cl, layout).eval()
        state = CacheState(prefill.cfg, cl)
        split = min(len(ids) - 4, ar)
        out = prefill(*state.inputs(ids[:split], ar))
        state.commit(out, split)
        got = [out[0][0, :split]]
        for t in ids[split:]:
            out = decode(*state.inputs([t], 1))
            state.commit(out, 1)
            got.append(out[0][0, :1])
    got = torch.cat(got)
    err = float((got - ref).abs().max() / ref.abs().max())
    # LpNormalization has no epsilon: x / ||x|| replaces x / sqrt(mean(x^2) + 1e-5). On this
    # prompt the smallest mean square entering a norm is ~9e-3, which shifts logits by ~5e-4
    # of their maximum; the Hadamard rotations contribute nothing measurable.
    if err > 1e-3:
        raise SystemExit(f"FATAL static model deviates from transformers reference: {err}")
    return err


def export(model: StaticSmolLM2, path: pathlib.Path) -> None:
    torch.onnx.export(
        model,
        model.example_inputs(),
        str(path),
        input_names=model.input_names(),
        output_names=model.output_names(),
        opset_version=17,
        dynamo=False,
    )
    m = onnx.load(str(path))
    onnx.checker.check_model(m)
    dims = {i.name: [d.dim_value for d in i.type.tensor_type.shape.dim] for i in m.graph.input}
    if any(v <= 0 for d in dims.values() for v in d):
        raise SystemExit(f"FATAL non-static input shape in {path}: {dims}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--cl", type=int, nargs="+", default=[512, 1024])
    ap.add_argument("--ar", type=int, default=128)
    ap.add_argument("--layout", choices=["conv", "matmul"], default="conv",
                    help="matmul: row-major graph for the TFLite path (normalised axis last)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    revision = HfApi().model_info(REPO).sha
    tok = AutoTokenizer.from_pretrained(REPO, revision=revision)
    hf = AutoModelForCausalLM.from_pretrained(REPO, revision=revision, dtype=torch.float32).eval()
    report = {"repo": REPO, "revision": revision, "graphs": {}}
    tok.save_pretrained(args.out / "tokenizer")
    for cl in args.cl:
        report[f"reference_error_cl{cl}"] = check_against_reference(hf, tok, args.ar, cl, args.layout)
        report["layout"] = args.layout
        for ar in (args.ar, 1):
            name = f"smollm2_135m_ar{ar}_cl{cl}.onnx"
            export(StaticSmolLM2(hf, ar, cl, args.layout).eval(), args.out / name)
            report["graphs"][name] = {"ar": ar, "cl": cl}
    (args.out / "export.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
