"""Build an AR-128 prefill graph for the Hexagon v68 HTP and check it, for prefill timing.

Steps, each stopping the run on failure:
  1. Static graph (static_smollm2 for Llama-type decoders incl. Granite, static_lfm2 for
     LFM2/LFM2.5, static_gemma3 for Gemma 3 text models) checked against transformers on a
     first chunk (empty cache).
  2. ONNX export, AR = 128, CL = 1024.
  3. Calibration: SAMPLES chunks of WikiText-2 (train), empty cache, half in the chat template.
  4. QAIRT: qairt-converter with pinned encodings, qairt-quantizer (16-bit activations,
     8-bit per-channel weights), qnn-context-binary-generator for v68 (soc_model 35).
     Pinned: KV cache tensors 8-bit and convolution state 16-bit (ranges from the float
     outputs, since the empty-cache calibration inputs are all zero), RoPE tables [-1, 1],
     mask [MASK, 0], softmax outputs [0, 1].
  5. x86 HTP emulator run on one calibration sample; top-1 agreement with the float graph.

The R3 rotation of static_smollm2 is disabled here (rotate=False): it adds a dense matmul per
layer that an optimized build would not carry, and the cache precision does not affect timing.

Usage (inside the host container): prefill_bundle.py REPO OUT_DIR [--samples 24]
"""

import argparse
import json
import os
import pathlib
import random
import re
import subprocess

import numpy as np
import onnx
import torch
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

from calibration import wikitext
from static_gemma3 import StaticGemma3
from static_lfm2 import StaticLfm2
from static_smollm2 import StaticSmolLM2, rope_tables

AR, CL = 128, 1024
# Mask value for these prefill graphs. With an empty cache the masked slots score 0 + MASK;
# -50 (static_smollm2.MASK_NEG) leaks weight onto them when a token's genuine attention
# logits are themselves strongly negative (measured: 5 % residual error after layer 0 of
# Granite 4.0 350M); -1000 removes it. Only the endpoints of the mask encoding are used.
MASK = -1000.0
MOVERS = {"Squeeze", "Unsqueeze", "Reshape", "Transpose"}
QAIRT = pathlib.Path(os.environ["QAIRT_SDK_ROOT"])


def build(hf):
    if hf.config.model_type == "lfm2":
        return StaticLfm2(hf, AR, CL).eval()
    if hf.config.model_type == "gemma3_text":
        return StaticGemma3(hf, AR, CL).eval()
    return StaticSmolLM2(hf, AR, CL, "conv", rotate=False).eval()


def inputs_for(model, ids: list[int]) -> tuple[torch.Tensor, ...]:
    """Graph inputs for a first chunk: empty cache, tokens at positions 0..AR-1."""
    n = len(ids)
    positions = torch.arange(AR)
    # Gemma 3 takes a second pair of RoPE tables for its sliding-window layers.
    rope = model.rope_inputs(positions) if isinstance(model, StaticGemma3) else list(rope_tables(model.cfg, positions))
    mask = torch.full((AR, CL), MASK)
    mask[:, CL - AR :] = torch.triu(torch.full((AR, AR), MASK), diagonal=1)
    xs = [torch.tensor([ids + [0] * (AR - n)], dtype=torch.int32), mask[None, None], *rope]
    for x in model.example_inputs()[2 + len(rope) :]:
        xs.append(torch.zeros_like(x))
    return tuple(xs)


def check_reference(hf, tok, model) -> dict:
    text = tok.apply_chat_template([{"role": "user", "content": "Describe how a quadruped robot keeps its balance on rough ground."}],
                                   tokenize=False, add_generation_prompt=True)
    ids = tok(text, add_special_tokens=False)["input_ids"][:AR]
    with torch.no_grad():
        ref = hf(torch.tensor([ids])).logits[0].float()
        got = model(*inputs_for(model, ids))[0][0, : len(ids)]
    err = float((got - ref).abs().max() / ref.abs().max())
    agree = float((got.argmax(-1) == ref.argmax(-1)).float().mean())
    if err > 2e-3:
        raise SystemExit(f"FATAL static graph deviates from transformers: rel max err {err}, top-1 agreement {agree}")
    return {"tokens": len(ids), "rel_max_err": err, "top1_agreement": agree}


def calibration(tok, model, count: int, seed: int = 0):
    rng = random.Random(seed)
    ids = tok(wikitext("train"), add_special_tokens=False)["input_ids"]
    names, items = model.input_names(), []
    for j in range(count):
        s = rng.randrange(0, len(ids) - AR)
        chunk = ids[s : s + AR]
        if j % 2:
            head = tok.apply_chat_template([{"role": "user", "content": tok.decode(chunk[: AR // 3])}],
                                           tokenize=True, add_generation_prompt=True)
            head = head["input_ids"] if hasattr(head, "keys") else head
            chunk = (list(head) + chunk)[:AR]
        xs = inputs_for(model, chunk)
        with torch.no_grad():
            outs = model(*xs)
        items.append(({k: v.numpy() for k, v in zip(names, xs)}, {k: v.numpy() for k, v in zip(model.output_names(), outs)}))
    return items


def pinned_encodings(onnx_path: pathlib.Path, items) -> dict:
    """Encodings fixed before quantization (see module docstring)."""
    m = onnx.load(str(onnx_path), load_external_data=False)
    consumers = {}
    for node in m.graph.node:
        for i in node.input:
            consumers.setdefault(i, []).append(node)
    groups = {}
    for name in [i.name for i in m.graph.input] + [o.name for o in m.graph.output]:
        r = re.fullmatch(r"past_(key|value|conv)_(\d+)_(in|out)", name)
        if r:
            groups[name] = (r.group(1), int(r.group(2)))
    for node in m.graph.node:  # KV concat chains down to the attention MatMul
        tags = {groups[i] for i in node.input if i in groups and groups[i][0] != "conv"}
        if node.op_type == "Concat" and tags:
            (tag,) = tags
            name = node.output[0]
            groups[name] = tag
            while len(consumers.get(name, [])) == 1 and consumers[name][0].op_type in MOVERS:
                name = consumers[name][0].output[0]
                groups[name] = tag
    ranges = {}
    for _, outs in items:
        for name, arr in outs.items():
            r = re.fullmatch(r"past_(key|value|conv)_(\d+)_out", name)
            if r:
                key = (r.group(1), int(r.group(2)))
                lo, hi = float(arr.min()), float(arr.max())
                old = ranges.get(key, (lo, hi))
                ranges[key] = (min(old[0], lo), max(old[1], hi))
    enc = {}

    def put(name, lo, hi, bits):
        lo, hi = min(lo, 0.0), max(hi, 0.0)
        levels = 2**bits - 1
        scale = (hi - lo) / levels if hi > lo else 1e-6
        offset = int(round(lo / scale))
        enc[name] = [{"bitwidth": bits, "dtype": "int", "is_symmetric": "False", "min": offset * scale,
                      "max": (offset + levels) * scale, "scale": scale, "offset": offset}]

    for name, key in groups.items():
        put(name, *ranges[key], 16 if key[0] == "conv" else 8)
    for i in m.graph.input:
        if i.name.startswith("position_ids_"):  # RoPE tables, incl. Gemma 3's local pair
            put(i.name, -1.0, 1.0, 16)
    put("attention_mask", MASK, 0.0, 16)
    for node in m.graph.node:
        if node.op_type == "Softmax":
            put(node.output[0], 0.0, 1.0, 16)
    return enc


def qairt(cmd: list[str], log: pathlib.Path) -> None:
    env = dict(os.environ, VIRTUAL_ENV="/work/venv-qairt", PATH="/work/venv-qairt/bin:" + os.environ["PATH"],
               PYTHONPATH=str(QAIRT / "lib" / "python"))
    with log.open("a") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        r = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"FATAL {cmd[0]} exited {r.returncode}; see {log}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--samples", type=int, default=24)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    log = out / "build.log"
    revision = HfApi().model_info(args.repo).sha
    tok = AutoTokenizer.from_pretrained(args.repo, revision=revision)
    hf = AutoModelForCausalLM.from_pretrained(args.repo, revision=revision, dtype=torch.float32).eval()
    model = build(hf)
    report = {"repo": args.repo, "revision": revision, "model_type": hf.config.model_type, "ar": AR, "cl": CL,
              "params": sum(p.numel() for p in hf.parameters()), "reference": check_reference(hf, tok, model)}
    print(json.dumps(report), flush=True)

    onnx_path = out / f"ar{AR}_cl{CL}.onnx"
    torch.onnx.export(model, model.example_inputs(), str(onnx_path), input_names=model.input_names(),
                      output_names=model.output_names(), opset_version=17, dynamo=False)
    onnx.checker.check_model(str(onnx_path))

    items = calibration(tok, model, args.samples)
    raw = out / "calib_raw"
    raw.mkdir(exist_ok=True)
    lines = []
    for i, (ins, _) in enumerate(items):
        parts = []
        for name, arr in ins.items():
            p = raw / f"s{i}_{name}.raw"
            arr.astype(np.float32).tofile(p)  # qairt-quantizer and qnn-net-run read float32 for every input
            parts.append(f"{name}:={p}")
        lines.append(" ".join(parts))
    (out / "input_list.txt").write_text("\n".join(lines) + "\n")
    (out / "one.txt").write_text(lines[0] + "\n")
    np.save(out / "ref_logits_s0.npy", items[0][1]["logits"][0])
    (out / "overrides.json").write_text(json.dumps({"activation_encodings": pinned_encodings(onnx_path, items), "param_encodings": {}}))

    graph = f"ar{AR}_cl{CL}"
    bin_dir, lib_dir = QAIRT / "bin" / "x86_64-linux-clang", QAIRT / "lib" / "x86_64-linux-clang"
    qairt([str(bin_dir / "qairt-converter"), "--input_network", str(onnx_path), "--quantization_overrides",
           str(out / "overrides.json"), "--output_path", str(out / f"{graph}_float.dlc")], log)
    qairt([str(bin_dir / "qairt-quantizer"), "--input_dlc", str(out / f"{graph}_float.dlc"), "--input_list",
           str(out / "input_list.txt"), "--act_bitwidth", "16", "--weights_bitwidth", "8", "--bias_bitwidth", "32",
           "--use_per_channel_quantization", "--target_backend", "HTP", "--output_dlc", str(out / f"{graph}.dlc")], log)
    (out / "htp_ext.json").write_text(json.dumps({"graphs": [{"graph_names": [graph], "vtcm_mb": 0, "O": 3}],
                                                  "devices": [{"soc_model": 35, "dsp_arch": "v68"}]}))
    (out / "ctx_config.json").write_text(json.dumps({"backend_extensions": {
        "shared_library_path": str(lib_dir / "libQnnHtpNetRunExtensions.so"), "config_file_path": str(out / "htp_ext.json")}}))
    qairt([str(bin_dir / "qnn-context-binary-generator"), "--backend", str(lib_dir / "libQnnHtp.so"), "--model",
           str(lib_dir / "libQnnModelDlc.so"), "--dlc_path", str(out / f"{graph}.dlc"), "--config_file",
           str(out / "ctx_config.json"), "--binary_file", graph, "--output_dir", str(out)], log)

    emu = out / "emulator_run"
    qairt([str(bin_dir / "qnn-net-run"), "--backend", str(lib_dir / "libQnnHtp.so"), "--model", str(lib_dir / "libQnnModelDlc.so"),
           "--dlc_path", str(out / f"{graph}.dlc"), "--input_list", str(out / "one.txt"), "--output_dir", str(emu)], log)
    got = np.fromfile(emu / "Result_0" / "logits.raw", np.float32).reshape(AR, -1)
    ref = np.load(out / "ref_logits_s0.npy").reshape(AR, -1)
    report["emulator"] = {"rel_max_err": float(np.abs(got - ref).max() / np.abs(ref).max()),
                          "top1_agreement": float((got.argmax(-1) == ref.argmax(-1)).mean())}
    report["context_binary"] = str(out / f"{graph}.bin")
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
