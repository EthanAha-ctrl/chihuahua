"""Calibration inputs for the static SmolLM2 graphs.

Token streams come from the WikiText-2 training split (raw), half of them wrapped in the
chat template so that the special tokens are represented. For each sample a random cache
fill length is drawn; the cache is filled by running the float static model, and the
graph inputs at that state are recorded. The same samples serve every quantization path.
"""

import random

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download

from static_smollm2 import CacheState, StaticSmolLM2

WIKITEXT = ("Salesforce/wikitext", "wikitext-2-raw-v1/{split}-00000-of-00001.parquet")


def wikitext(split: str) -> str:
    path = hf_hub_download(WIKITEXT[0], WIKITEXT[1].format(split=split), repo_type="dataset")
    return "".join(pq.read_table(path).column("text").to_pylist())


def token_streams(tok, count: int, length: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    ids = tok(wikitext("train"))["input_ids"]
    streams = []
    for j in range(count):
        start = rng.randrange(0, len(ids) - length)
        chunk = ids[start : start + length]
        if j % 2:
            head = tok.apply_chat_template(
                [{"role": "user", "content": tok.decode(chunk[: length // 4])}],
                tokenize=True,
                add_generation_prompt=True,
            )
            head = head["input_ids"] if hasattr(head, "keys") else head
            chunk = (list(head) + chunk)[:length]
        streams.append(chunk)
    return streams


def samples(hf, tok, ar: int, cl: int, count: int, seed: int = 0) -> list[dict[str, np.ndarray]]:
    prefill = StaticSmolLM2(hf, 128, cl).eval() if ar != 128 else None
    graph = StaticSmolLM2(hf, ar, cl).eval()
    filler = prefill or graph
    rng = random.Random(seed + 1)
    names = graph.input_names()
    out = []
    with torch.no_grad():
        for stream in token_streams(tok, count, cl, seed):
            state = CacheState(graph.cfg, cl)
            fill = rng.randrange(0, (cl - ar) // 128 + 1) * 128
            if ar == 1:
                fill = rng.randrange(0, cl - 1)
            done = 0
            while done < fill:  # fill the cache in AR-128 chunks, the tail token by token
                if done + 128 <= cl:
                    n = min(128, fill - done)
                    state.commit(filler(*state.inputs(stream[done : done + n], 128)), n)
                else:
                    n = 1
                    state.commit(graph(*state.inputs(stream[done : done + 1], 1)), 1)
                done += n
            xs = state.inputs(stream[fill : fill + ar], ar)
            out.append({k: v.numpy() for k, v in zip(names, xs)})
    return out
