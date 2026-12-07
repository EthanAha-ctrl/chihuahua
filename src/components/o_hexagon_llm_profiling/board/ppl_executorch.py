"""Teacher-forced perplexity of the ExecuTorch QNN decoder (path 5) on the HTP.

For each window the first LENGTH-1 tokens are given to qnn_llama_runner as a tokenized
prompt (raw uint64) with --dump_logits_path; the dumped prompt logits are raw uint16 and are
dequantized with the parameters from et_logits_qparams.py. Runs as root inside npu-run.sh.

Usage: ppl_executorch.py CONFIG.json WINDOWS.npy QPARAMS.json OUT.json
"""

import json
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

VOCAB = 49152


def main() -> None:
    cfg = json.loads(pathlib.Path(sys.argv[1]).read_text())["paths"]["5-executorch"]
    windows = np.load(sys.argv[2])
    qp = json.loads(pathlib.Path(sys.argv[3]).read_text())
    env = dict(os.environ, LD_LIBRARY_PATH=cfg["backend_dir"] + ":" + os.environ["LD_LIBRARY_PATH"])
    nll, count = 0.0, 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, w in enumerate(windows):
            prompt = pathlib.Path(tmp) / f"w{i}.bin"
            w[:-1].astype("<u8").tofile(prompt)
            dump = pathlib.Path(tmp) / f"w{i}.logits"
            cmd = [cfg["runner"], "--decoder_model_version", "smollm2_135m", "--model_path", cfg["pte"],
                   "--tokenizer_path", cfg["tokenizer"], "--eval_mode", "0", "--temperature", "0",
                   "--seq_len", str(len(w)), "--tokenized_prompt", str(prompt), "--dump_logits_path", str(dump),
                   "--output_path", str(pathlib.Path(tmp) / "o.txt"), "--performance_output_path", str(pathlib.Path(tmp) / "p.txt")]
            p = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if p.returncode:
                raise SystemExit(f"FATAL runner exited {p.returncode}: {p.stderr[-1500:]}")
            n = len(w) - 1
            raw = np.fromfile(dump, dtype="<u2")
            if raw.size < n * VOCAB:
                raise SystemExit(f"FATAL dumped {raw.size} logits, expected at least {n * VOCAB}")
            lg = (raw[: n * VOCAB].reshape(n, VOCAB).astype(np.float64) - qp["zero_point"]) * qp["scale"]
            m = lg.max(-1)
            lse = np.log(np.exp(lg - m[:, None]).sum(-1)) + m
            nll += float((lse - lg[np.arange(n), w[1:]]).sum())
            count += n
            print({"window": i, "running_ppl": float(np.exp(nll / count))}, flush=True)
    rec = {"path": "5-executorch", "scored_tokens": count, "nll": nll / count, "ppl": float(np.exp(nll / count))}
    pathlib.Path(sys.argv[4]).write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
