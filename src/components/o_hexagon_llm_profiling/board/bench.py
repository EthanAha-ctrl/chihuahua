"""Measurement protocol for component o on the board (run as root inside npu-run.sh).

For every path and every prompt of a fixed set: one warm-up run, then REPEATS measured runs.
Each run is a separate process, so model load and context initialisation are included in
init time. Reported per run: prompt tokens, TTFT, prefill and decode rates, generated
tokens, init time, and the mean utilisation of each CPU core over the run (system-wide,
from /proc/stat). Medians and ranges are taken afterwards.

All paths receive the identical chat-formatted prompt (the template ExecuTorch's runner
applies for smollm2_135m), greedy decoding, at most MAX_NEW new tokens.

Usage: bench.py CONFIG.json OUT.jsonl
"""

import json
import os
import pathlib
import re
import subprocess
import sys
import time

TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"


class RunFailed(Exception):
    """A runner process failed; the run is recorded as failed with this message."""


def cpu_times() -> list[tuple[int, int]]:
    rows = []
    for line in pathlib.Path("/proc/stat").read_text().splitlines():
        if re.match(r"cpu\d+ ", line):
            v = list(map(int, line.split()[1:]))
            rows.append((sum(v), v[3] + v[4]))  # total, idle + iowait
    return rows


def run(cmd: list[str], env: dict, cwd: str | None) -> tuple[str, dict]:
    before = cpu_times()
    p = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stdout, stderr = p.communicate(timeout=1800)
    after = cpu_times()
    util = [round(100 * (1 - (a[1] - b[1]) / max(a[0] - b[0], 1)), 1) for a, b in zip(after, before)]
    if p.returncode:
        raise RunFailed(f"{cmd[0]} exited {p.returncode}: " + " | ".join(
            line for line in (stdout + stderr).splitlines() if "E:onnx" in line or "FATAL" in line or "rror" in line)[-1500:])
    return stdout + stderr, {"cpu_util_per_core": util}


def path5(cfg: dict, prompt: str, n_prompt: int, max_new: int) -> tuple[list[str], dict]:
    cmd = [cfg["runner"], "--decoder_model_version", "smollm2_135m", "--model_path", cfg["pte"],
           "--tokenizer_path", cfg["tokenizer"], "--eval_mode", "0", "--temperature", "0",
           "--seq_len", str(min(n_prompt + max_new, cfg["cl"])), "--prompt", prompt,
           "--output_path", "/tmp/bench5.txt", "--performance_output_path", "/tmp/bench5.perf"]
    env = dict(os.environ, LD_LIBRARY_PATH=cfg["backend_dir"] + ":" + os.environ["LD_LIBRARY_PATH"])
    return cmd, env


def parse5(log: str) -> dict:
    obs = json.loads(re.search(r"PyTorchObserver (\{.*\})", log).group(1))
    load = (obs["model_load_end_ms"] - obs["model_load_start_ms"]) / 1000
    ttft = (obs["first_token_ms"] - obs["inference_start_ms"]) / 1000
    dec_ms = obs["inference_end_ms"] - obs["first_token_ms"]
    return {"init_s": load, "prompt_tokens": obs["prompt_tokens"], "ttft_s": ttft,
            "prefill_tok_s": obs["prompt_tokens"] / ttft, "generated_tokens": obs["generated_tokens"],
            "decode_tok_s": (obs["generated_tokens"] - 1) / (dec_ms / 1000) if dec_ms else None}


def path7(cfg: dict, prompt: str, n_prompt: int, max_new: int) -> tuple[list[str], dict]:
    cmd = [cfg["python"], cfg["script"], cfg["model_dir"], "--cl", str(cfg["cl"]), "--raw-prompt", prompt,
           "--max-new", str(max_new), "--perf", cfg.get("perf", "burst"), "--out", "/tmp/bench7.json"]
    # The wheel ships its own QNN 2.49.40 stub; its matching skel must come first on both
    # search paths. FastRPC prefers DSP_LIBRARY_PATH; prefixing only ADSP_LIBRARY_PATH loads
    # the 2.49.0 skel and QNN rejects the device (QNN_DEVICE_ERROR_INVALID_CONFIG).
    first = cfg["adsp_first"] + ";"
    env = dict(os.environ, ADSP_LIBRARY_PATH=first + os.environ["ADSP_LIBRARY_PATH"],
               DSP_LIBRARY_PATH=first + os.environ["DSP_LIBRARY_PATH"])
    return cmd, env


def parse7(log: str) -> dict:
    r = json.loads(pathlib.Path("/tmp/bench7.json").read_text())
    return {k: r[k] for k in ("init_s", "prompt_tokens", "ttft_s", "prefill_tok_s", "generated_tokens", "decode_tok_s")}


def path6(cfg: dict, prompt: str, n_prompt: int, max_new: int) -> tuple[list[str], dict]:
    # genie-t2t-run exits 1 without a message when the profile file already exists.
    pathlib.Path("/tmp/bench6.json").unlink(missing_ok=True)
    cmd = [cfg["genie"], "-c", cfg["config"], "-p", prompt, "--profile", "/tmp/bench6.json"]
    return cmd, dict(os.environ, LD_LIBRARY_PATH=cfg.get("ld", "") + ":" + os.environ["LD_LIBRARY_PATH"])


def parse6(log: str) -> dict:
    ev = {e["type"]: e for e in json.loads(pathlib.Path("/tmp/bench6.json").read_text())["components"][0]["events"]}
    if "GenieDialog_query" not in ev:  # e.g. the query ran out of context
        raise RunFailed("Genie profile has no query event: " + " | ".join(l for l in log.splitlines() if "xceed" in l or "rror" in l)[-500:])
    q = ev["GenieDialog_query"]
    return {"init_s": ev["GenieDialog_create"]["init-time"]["value"] / 1e6,
            "prompt_tokens": q["num-prompt-tokens"]["value"], "ttft_s": q["time-to-first-token"]["value"] / 1e6,
            "prefill_tok_s": q["prompt-processing-rate"]["value"], "generated_tokens": q["num-generated-tokens"]["value"],
            "decode_tok_s": q["token-generation-rate"]["value"]}


PATHS = {"5": (path5, parse5), "6": (path6, parse6), "7": (path7, parse7)}


def main() -> None:
    cfg = json.loads(pathlib.Path(sys.argv[1]).read_text())
    out = pathlib.Path(sys.argv[2])
    only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(cfg["tokenizer"])
    for name, pcfg in cfg["paths"].items():
        if only and name not in only:
            continue
        build, parse = PATHS[pcfg["kind"]]
        for pid, prompt in cfg["prompts"].items():
            n_prompt = len(tok.encode(TEMPLATE.format(prompt)).ids)
            text = TEMPLATE.format(prompt) if pcfg["kind"] != "5" else prompt  # ET applies the template itself
            for rep in range(cfg["repeats"] + 1):
                cmd, env = build(pcfg, text, n_prompt, cfg["max_new"])
                base = {"path": name, "prompt": pid, "template_tokens": n_prompt, "rep": rep, "warmup": rep == 0}
                try:
                    log, sys_stats = run(cmd, env, pcfg.get("cwd"))
                    rec = {**base, **sys_stats}
                    rec.update(parse(log))
                except RunFailed as e:  # reported, never silently skipped
                    rec = {**base, "failed": str(e)}
                    print(json.dumps(rec), flush=True)
                    with out.open("a") as f:
                        f.write(json.dumps(rec) + "\n")
                    time.sleep(cfg.get("cooldown_s", 5))
                    continue
                with out.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(json.dumps({k: rec[k] for k in ("path", "prompt", "rep", "prompt_tokens", "ttft_s",
                                                     "prefill_tok_s", "decode_tok_s", "generated_tokens")}), flush=True)
                time.sleep(cfg.get("cooldown_s", 5))


if __name__ == "__main__":
    main()
