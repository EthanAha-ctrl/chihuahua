"""Teacher-forced perplexity of the path 6 AR-128 graph on the HTP, driven through qnn-net-run.

Genie exposes no logits, so the same context binary (AR-128 graph only) is executed chunk by
chunk with qnn-net-run. The cache is carried between chunks in float; qnn-net-run requantizes
inputs with the graph's encodings, which are shared between cache inputs and outputs, so the
bytes the graph sees equal those Genie would copy. Runs as root inside npu-run.sh.

Usage: ppl_qnn_netrun.py CONTEXT_BIN WINDOWS.npy OUT.json
"""

import json
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

LAYERS, KV_HEADS, HEAD_DIM, ROPE_THETA, MASK_NEG, CL, AR, VOCAB = 30, 3, 64, 100000.0, -50.0, 1024, 128, 49152
QAIRT = pathlib.Path("/home/ubuntu/component-o/qairt-2.49/usr")


def main() -> None:
    ctx, windows, out = sys.argv[1], np.load(sys.argv[2]), pathlib.Path(sys.argv[3])
    inv = 1.0 / (ROPE_THETA ** (np.arange(0, HEAD_DIM, 2, dtype=np.float64) / HEAD_DIM))
    angles = np.arange(CL, dtype=np.float64)[:, None] * inv[None, :]
    past = CL - AR
    nll, count = 0.0, 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for wi, w in enumerate(windows):
            k = [np.zeros((KV_HEADS, 1, HEAD_DIM, CL), np.float32) for _ in range(LAYERS)]
            v = [np.zeros((KV_HEADS, 1, CL, HEAD_DIM), np.float32) for _ in range(LAYERS)]
            length = 0
            for start in range(0, len(w) - 1, AR):
                chunk = [int(t) for t in w[start : min(start + AR, len(w) - 1)]]
                n = len(chunk)
                mask = np.full((AR, CL), MASK_NEG, np.float32)
                mask[:, :length] = 0.0
                mask[:, past:] = np.triu(np.full((AR, AR), MASK_NEG, np.float32), 1)
                ang = angles[length : length + AR]
                feed = {"input_ids": np.array(chunk + [0] * (AR - n), np.float32),
                        "attention_mask": mask, "position_ids_cos": np.cos(ang).astype(np.float32),
                        "position_ids_sin": np.sin(ang).astype(np.float32)}
                for i in range(LAYERS):
                    feed[f"past_key_{i}_in"] = k[i][..., :past]
                    feed[f"past_value_{i}_in"] = v[i][:, :, :past]
                parts = []
                for name, arr in feed.items():
                    p = tmp / f"{name}.raw"
                    np.ascontiguousarray(arr, np.float32).tofile(p)
                    parts.append(f"{name}:={p}")
                (tmp / "list.txt").write_text(" ".join(parts) + "\n")
                res = tmp / "res"
                subprocess.run(["rm", "-rf", str(res)], check=True)
                r = subprocess.run([str(QAIRT / "bin" / "qnn-net-run"), "--backend", str(QAIRT / "lib" / "libQnnHtp.so"),
                                    "--retrieve_context", ctx, "--input_list", str(tmp / "list.txt"), "--output_dir", str(res)],
                                   capture_output=True, text=True, env=os.environ)
                if r.returncode:
                    raise SystemExit(f"FATAL qnn-net-run exited {r.returncode}: {r.stderr[-1500:]}")
                d = res / "Result_0"
                logits = np.fromfile(d / "logits.raw", np.float32).reshape(AR, VOCAB)[:n].astype(np.float64)
                for i in range(LAYERS):
                    k[i][..., length : length + n] = np.fromfile(d / f"past_key_{i}_out.raw", np.float32).reshape(KV_HEADS, 1, HEAD_DIM, AR)[..., :n]
                    v[i][:, :, length : length + n] = np.fromfile(d / f"past_value_{i}_out.raw", np.float32).reshape(KV_HEADS, 1, AR, HEAD_DIM)[:, :, :n]
                length += n
                m = logits.max(-1)
                lse = np.log(np.exp(logits - m[:, None]).sum(-1)) + m
                target = np.array(w[start + 1 : start + 1 + n])
                nll += float((lse - logits[np.arange(n), target]).sum())
                count += n
            print({"window": wi, "running_ppl": float(np.exp(nll / count))}, flush=True)
    rec = {"path": "6-genie-bundle-via-qnn-net-run", "scored_tokens": count, "nll": nll / count, "ppl": float(np.exp(nll / count))}
    out.write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
