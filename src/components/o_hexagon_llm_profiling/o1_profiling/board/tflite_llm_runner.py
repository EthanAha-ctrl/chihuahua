"""SmolLM2-135M TFLite graphs on the QNN TFLite delegate (HTP v68), path 8b.

Loads the delegate from the QAIRT runtime, reports how many nodes it takes and into how
many partitions (read from the LiteRT log on stderr by the caller), refuses to continue if
any node stays on the CPU, then runs greedy generation. Without an AR-128 graph the prompt
is processed token by token with the AR-1 graph.

Graph inputs and outputs may be quantized: each input is quantized with its own scale and
zero point and each output dequantized, so the cache is held in float on the host.

Usage: tflite_llm_runner.py MODEL_DIR --ar1 FILE [--ar128 FILE] --delegate LIB --prompt TEXT --out run.json
"""

import argparse
import json
import pathlib
import time

import numpy as np
from ai_edge_litert.interpreter import Interpreter, load_delegate
from tokenizers import Tokenizer

LAYERS, KV_HEADS, HEAD_DIM, ROPE_THETA, MASK_NEG = 30, 3, 64, 100000.0, -50.0
CHAT = "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
EOS = "<|im_end|>"


class Graph:
    def __init__(self, path: pathlib.Path, delegate):
        self.it = Interpreter(model_path=str(path), experimental_delegates=[delegate] if delegate else None)
        self.it.allocate_tensors()
        self.run = self.it.get_signature_runner("serving_default")
        details = self.run.get_input_details(), self.run.get_output_details()
        self.inputs, self.outputs = details
        ops = self.it._get_ops_details()
        self.cpu_ops = [o["op_name"] for o in ops if o["op_name"] != "DELEGATE"]
        self.delegate_partitions = sum(o["op_name"] == "DELEGATE" for o in ops)

    def __call__(self, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        q = {}
        for name, arr in feed.items():
            d = self.inputs[name]
            scale, zero = d["quantization"]
            q[name] = arr.astype(d["dtype"]) if not scale else np.clip(
                np.round(arr / scale + zero), np.iinfo(d["dtype"]).min, np.iinfo(d["dtype"]).max).astype(d["dtype"])
        out = self.run(**q)
        res = {}
        for name, arr in out.items():
            scale, zero = self.outputs[name]["quantization"]
            res[name] = arr.astype(np.float32) if not scale else (arr.astype(np.float32) - zero) * scale
        return res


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=pathlib.Path)
    ap.add_argument("--ar1", required=True)
    ap.add_argument("--ar128")
    ap.add_argument("--cl", type=int, default=1024)
    ap.add_argument("--delegate", help="libQnnTFLiteDelegate.so; omit for the CPU reference")
    ap.add_argument("--perf", default="burst")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    tok = Tokenizer.from_file(str(args.model_dir / "tokenizer" / "tokenizer.json"))
    eos = tok.token_to_id(EOS)
    t0 = time.perf_counter()
    # The delegate parses the performance mode as an integer (QNN HTP enum; 2 = burst).
    perf = {"default": "0", "sustained_high_performance": "1", "burst": "2", "high_performance": "3", "balanced": "6"}[args.perf]
    delegate = load_delegate(args.delegate, {"backend_type": "htp", "htp_performance_mode": perf}) if args.delegate else None
    decode = Graph(args.model_dir / args.ar1, delegate)
    prefill = Graph(args.model_dir / args.ar128, delegate) if args.ar128 else None
    init_s = time.perf_counter() - t0
    placement = {g: {"partitions": x.delegate_partitions, "cpu_ops": sorted(set(x.cpu_ops))}
                 for g, x in (("ar1", decode), ("ar128", prefill)) if x}
    print(json.dumps({"placement": placement}), flush=True)
    if args.delegate and any(p["cpu_ops"] or p["partitions"] != 1 for p in placement.values()):
        raise SystemExit(f"FATAL graph not fully delegated to the HTP: {placement}")
    ids = tok.encode(CHAT.format(args.prompt)).ids
    cache = Cache(args.cl)
    t1 = time.perf_counter()
    if prefill:
        for start in range(0, len(ids), 128):
            chunk = ids[start : start + 128]
            outs = prefill(cache.inputs(chunk, 128))
            cache.commit(outs, len(chunk))
        token = int(outs["logits"][0, len(chunk) - 1].argmax())
    else:
        for t in ids:
            outs = decode(cache.inputs([t], 1))
            cache.commit(outs, 1)
        token = int(outs["logits"][0, 0].argmax())
    ttft = time.perf_counter() - t1
    generated = [token]
    t2 = time.perf_counter()
    while len(generated) < args.max_new and token != eos and cache.length < args.cl:
        outs = decode(cache.inputs([token], 1))
        cache.commit(outs, 1)
        token = int(outs["logits"][0, 0].argmax())
        generated.append(token)
    decode_s = time.perf_counter() - t2
    record = {
        "path": "8b-tflite-qnn-delegate",
        "delegate": bool(args.delegate),
        "graphs": [args.ar1, args.ar128],
        "placement": placement,
        "cl": args.cl,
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
