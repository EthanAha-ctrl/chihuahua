"""Greedy generation with SmolLM2-135M QDQ graphs on the ONNX Runtime QNN EP (HTP v68).

The prompt is prefilled with the AR-128 graph in chunks, then decoded token by token with
the AR-1 graph. CPU fallback is disabled: a node that cannot run on the HTP is an error.
The compiled QNN context of each graph is cached next to it (`*_ctx.onnx`).

Writes a JSON record with init time, time to first token, prefill and decode rates, and the
generated text.

Usage: ort_llm_runner.py MODEL_DIR --cl 1024 --prompt TEXT --max-new 128 --out run.json
"""

import argparse
import json
import pathlib
import time

import numpy as np
import onnxruntime as ort

from tokenizers import Tokenizer

LAYERS, KV_HEADS, HEAD_DIM, ROPE_THETA, MASK_NEG = 30, 3, 64, 100000.0, -50.0
# The template ExecuTorch's runner applies for smollm2_135m, so that all paths see the same tokens.
CHAT = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
EOS = "<|im_end|>"


class Cache:
    def __init__(self, cl: int):
        self.cl = cl
        self.k = [np.zeros((KV_HEADS, 1, HEAD_DIM, cl), np.float32) for _ in range(LAYERS)]
        self.v = [np.zeros((KV_HEADS, 1, cl, HEAD_DIM), np.float32) for _ in range(LAYERS)]
        self.length = 0
        inv = 1.0 / (ROPE_THETA ** (np.arange(0, HEAD_DIM, 2, dtype=np.float64) / HEAD_DIM))
        self.angles = np.arange(cl, dtype=np.float64)[:, None] * inv[None, :]

    def inputs(self, ids: list[int], ar: int) -> dict[str, np.ndarray]:
        n, past = len(ids), self.cl - ar
        if n > ar or self.length + ar > self.cl:
            raise ValueError(f"chunk of {n} at length {self.length} does not fit AR-{ar} with CL {self.cl}")
        ang = self.angles[self.length : self.length + ar]
        mask = np.full((ar, self.cl), MASK_NEG, np.float32)
        mask[:, : self.length] = 0.0
        mask[:, past:] = np.triu(np.full((ar, ar), MASK_NEG, np.float32), 1)
        feed = {
            "input_ids": np.array([ids + [0] * (ar - n)], np.int32),
            "attention_mask": mask[None, None],
            "position_ids_cos": np.cos(ang).astype(np.float32)[None, None],
            "position_ids_sin": np.sin(ang).astype(np.float32)[None, None],
        }
        for i in range(LAYERS):
            feed[f"past_key_{i}_in"] = self.k[i][..., :past]
            feed[f"past_value_{i}_in"] = self.v[i][:, :, :past]
        return feed

    def commit(self, outs: dict[str, np.ndarray], n: int) -> None:
        s = self.length
        for i in range(LAYERS):
            self.k[i][..., s : s + n] = outs[f"past_key_{i}_out"][..., :n]
            self.v[i][:, :, s : s + n] = outs[f"past_value_{i}_out"][:, :, :n]
        self.length += n


def session(path: pathlib.Path, perf: str, provider: str) -> ort.InferenceSession:
    if provider == "cpu":  # diagnostic reference only
        return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    import onnxruntime_qnn  # noqa: PLC0415  (absent on the host, where only the CPU reference runs)

    ctx = path.with_name(path.name.replace(".qdq.onnx", ".qdq_ctx.onnx"))
    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    if not ctx.exists():
        options.add_session_config_entry("ep.context_enable", "1")
        options.add_session_config_entry("ep.context_file_path", str(ctx))
        options.add_session_config_entry("ep.context_embed_mode", "0")
    device = next(
        d for d in ort.get_ep_devices()
        if d.ep_name == "QNNExecutionProvider" and d.device.type == ort.OrtHardwareDeviceType.NPU
    )
    options.add_provider_for_devices([device], {"backend_path": onnxruntime_qnn.get_qnn_htp_path(), "htp_performance_mode": perf})
    return ort.InferenceSession(str(ctx if ctx.exists() else path), sess_options=options)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=pathlib.Path)
    ap.add_argument("--cl", type=int, default=1024)
    ap.add_argument("--ar", type=int, default=128)
    ap.add_argument("--prompt", help="user message, wrapped in the chat template")
    ap.add_argument("--raw-prompt", help="already templated prompt text")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--perf", default="burst")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--provider", choices=["qnn", "cpu"], default="qnn")
    ap.add_argument("--suffix", default=".qdq.onnx", help="'.onnx' selects the float graphs (CPU only)")
    ap.add_argument("--ppl", type=pathlib.Path, help="windows.npy: teacher-forced perplexity instead of generation")
    args = ap.parse_args()
    if args.provider == "qnn":
        import onnxruntime_qnn  # noqa: PLC0415

        ort.register_execution_provider_library("QNNExecutionProvider", onnxruntime_qnn.get_library_path())
    tok = Tokenizer.from_file(str(args.model_dir / "tokenizer" / "tokenizer.json"))
    eos = tok.token_to_id(EOS)
    t0 = time.perf_counter()
    prefill = session(args.model_dir / f"smollm2_135m_ar{args.ar}_cl{args.cl}{args.suffix}", args.perf, args.provider)
    decode = session(args.model_dir / f"smollm2_135m_ar1_cl{args.cl}{args.suffix}", args.perf, args.provider)
    init_s = time.perf_counter() - t0
    for s in (prefill, decode):
        if args.provider == "qnn" and s.get_providers()[0] != "QNNExecutionProvider":
            raise SystemExit(f"FATAL session not on QNN EP: {s.get_providers()}")
    names_p = [o.name for o in prefill.get_outputs()]
    names_d = [o.name for o in decode.get_outputs()]
    if args.ppl:  # every window from an empty cache; logits of all positions from the AR-N graph
        nll, count = 0.0, 0
        for w in np.load(args.ppl):
            cache, w = Cache(args.cl), [int(t) for t in w]
            for start in range(0, len(w) - 1, args.ar):
                chunk = w[start : min(start + args.ar, len(w) - 1)]
                outs = dict(zip(names_p, prefill.run(names_p, cache.inputs(chunk, args.ar))))
                cache.commit(outs, len(chunk))
                lg = outs["logits"][0, : len(chunk)].astype(np.float64)
                lse = np.log(np.exp(lg - lg.max(-1, keepdims=True)).sum(-1)) + lg.max(-1)
                target = np.array(w[start + 1 : start + 1 + len(chunk)])
                nll += float((lse - lg[np.arange(len(chunk)), target]).sum())
                count += len(chunk)
        record = {"path": "7-ort-qnn-ep", "provider": args.provider, "graphs": args.suffix,
                  "scored_tokens": count, "nll": nll / count, "ppl": float(np.exp(nll / count))}
        args.out.write_text(json.dumps(record, indent=2))
        print(json.dumps(record))
        return
    ids = tok.encode(args.raw_prompt if args.raw_prompt else CHAT.format(args.prompt)).ids
    cache = Cache(args.cl)
    t1 = time.perf_counter()
    for start in range(0, len(ids), args.ar):
        chunk = ids[start : start + args.ar]
        outs = dict(zip(names_p, prefill.run(names_p, cache.inputs(chunk, args.ar))))
        cache.commit(outs, len(chunk))
    token = int(outs["logits"][0, len(chunk) - 1].argmax())
    ttft = time.perf_counter() - t1
    generated = [token]
    t2 = time.perf_counter()
    while len(generated) < args.max_new and token != eos and cache.length < args.cl:
        outs = dict(zip(names_d, decode.run(names_d, cache.inputs([token], 1))))
        cache.commit(outs, 1)
        token = int(outs["logits"][0, 0].argmax())
        generated.append(token)
    decode_s = time.perf_counter() - t2
    record = {
        "path": "7-ort-qnn-ep",
        "provider": args.provider,
        "graphs": args.suffix,
        "cl": args.cl,
        "perf": args.perf,
        "init_s": init_s,
        "prompt_tokens": len(ids),
        "ttft_s": ttft,
        "prefill_tok_s": len(ids) / ttft,
        "generated_tokens": len(generated),
        "decode_tok_s": (len(generated) - 1) / decode_s if len(generated) > 1 else None,
        "text": tok.decode(generated),
    }
    args.out.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    print(json.dumps(record, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
