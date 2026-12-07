"""Save the folded and rotated row-major SmolLM2 weights for the TensorFlow re-implementation.

The weights are those of StaticSmolLM2(layout="matmul"): RMSNorm gains and sqrt(C) folded
into the following projections, R2 folded into W_v and W_o, R3 given as the Hadamard matrix.

Usage: dump_weights.py OUT.npz
"""

import json
import pathlib
import sys

import numpy as np
import torch
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM

from export_onnx import REPO
from static_smollm2 import StaticSmolLM2


def main() -> None:
    out = pathlib.Path(sys.argv[1])
    revision = HfApi().model_info(REPO).sha
    hf = AutoModelForCausalLM.from_pretrained(REPO, revision=revision, dtype=torch.float32).eval()
    m = StaticSmolLM2(hf, 1, 1024, "matmul")
    arrays = {"embed": m.embed, "head": m.head, "had": m.had}
    for i, p in enumerate(m.layers):
        for name in ("wq", "wk", "wv", "wo", "wg", "wu", "wd"):
            arrays[f"{i}/{name}"] = getattr(p, name)
    np.savez(out, **{k: v.detach().numpy() for k, v in arrays.items()})
    out.with_suffix(".json").write_text(json.dumps({"repo": REPO, "revision": revision, "config": m.cfg.__dict__}))
    print(out, len(arrays))


if __name__ == "__main__":
    main()
