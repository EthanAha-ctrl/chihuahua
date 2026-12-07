"""Evaluation windows from WikiText-2 (raw, test split) and the float reference perplexity.

The test split is joined with blank lines, tokenized with the SmolLM2 tokenizer, and cut into
WINDOWS non-overlapping windows of LENGTH tokens, starting at the beginning. Each window is
scored independently from an empty cache: the negative log-likelihood of tokens 1..LENGTH-1
given their prefix. The float reference uses the transformers model in float32.

Writes windows.npy (int64 [WINDOWS, LENGTH]), windows_u64/ (one raw uint64 file per window,
the tokenized-prompt format of ExecuTorch's runner), and reference.json.

Usage: ppl_reference.py OUT_DIR --windows 4 --length 1024
"""

import argparse
import json
import math
import pathlib

import numpy as np
import torch
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

from calibration import wikitext
from export_onnx import REPO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--length", type=int, default=1024)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    revision = HfApi().model_info(REPO).sha
    tok = AutoTokenizer.from_pretrained(REPO, revision=revision)
    hf = AutoModelForCausalLM.from_pretrained(REPO, revision=revision, dtype=torch.float32).eval()
    ids = tok(wikitext("test"))["input_ids"]
    windows = np.array([ids[i * args.length : (i + 1) * args.length] for i in range(args.windows)], dtype=np.int64)
    np.save(args.out / "windows.npy", windows)
    (args.out / "windows_u64").mkdir(exist_ok=True)
    for i, w in enumerate(windows):
        w.astype("<u8").tofile(args.out / "windows_u64" / f"window_{i}.bin")
    nll, count = 0.0, 0
    with torch.no_grad():
        for w in windows:
            logits = hf(torch.tensor(w[None])).logits[0, :-1].double()
            nll += float(torch.nn.functional.cross_entropy(logits, torch.tensor(w[1:]), reduction="sum"))
            count += len(w) - 1
    ref = {"repo": REPO, "revision": revision, "windows": args.windows, "length": args.length,
           "scored_tokens": count, "nll": nll / count, "ppl": math.exp(nll / count)}
    (args.out / "reference.json").write_text(json.dumps(ref, indent=2))
    print(json.dumps(ref))


if __name__ == "__main__":
    main()
