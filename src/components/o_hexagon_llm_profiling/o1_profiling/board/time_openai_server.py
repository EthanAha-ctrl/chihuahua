"""TTFT of an OpenAI-compatible chat server for the benchmark prompt (used for the Qwen3.5-0.8B port).

Each request starts with a distinct tag so that a server-side prefix cache cannot reuse the
previous prompt's prefill. Streams the response and records the time to the first content
chunk; also returns the usage block when the server sends one.

Usage: time_openai_server.py CONFIG.json URL MODEL OUT.json [--runs 5]
"""

import argparse
import json
import pathlib
import time
import urllib.request


def one(url: str, model: str, prompt: str) -> dict:
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 8,
                       "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first, usage, text = None, None, ""
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            for ch in ev.get("choices", []):
                delta = ch.get("delta", {}).get("content")
                if delta:
                    if first is None:
                        first = time.perf_counter() - t0
                    text += delta
    if first is None:
        raise SystemExit("FATAL no content chunk received")
    return {"ttft_s": first, "total_s": time.perf_counter() - t0, "usage": usage, "text": text}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=pathlib.Path)
    ap.add_argument("url")
    ap.add_argument("model")
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()
    prompt = json.loads(a.config.read_text())["prompts"]["long"]
    runs = []
    for i in range(a.runs + 1):  # first run is a warm-up
        r = one(a.url, a.model, f"[request {i}] " + prompt)
        r["warmup"] = i == 0
        runs.append(r)
        print(json.dumps({k: r[k] for k in ("ttft_s", "usage", "warmup")}), flush=True)
    a.out.write_text(json.dumps(runs, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
