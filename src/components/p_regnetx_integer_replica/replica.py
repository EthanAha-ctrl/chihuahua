"""Stage P2: the integer model that the Hailo-8 runs for a quantized HAR, as a PyTorch network.

The network is assembled from a capture (capture.py): the layer order and connections of the HN, the op graph of
every layer, and the integer parameters of every atomic op. Execution is integer throughout (int64 tensors, NHWC),
with the op semantics of intops.py. The input is the uint8 image (N, H, W, C); the output is the integer
output of the last layer before the output layer, and its dequantized values.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


import intops


class Replica:
    def __init__(self, capture_dir: Path, device: str = "cuda"):
        self.device = torch.device(device)
        self.graph = json.loads((Path(capture_dir) / "graph.json").read_text())
        params = np.load(Path(capture_dir) / "params.npz")
        self.layers = self.graph["layers"]
        self.arrays = {op["name"]: intops.load_op_arrays(params, op["name"], self.device)
                       for layer in self.layers for op in layer["ops"]}
        inputs = [layer for layer in self.layers if layer["hn_type"] == "input_layer"]
        outputs = [layer for layer in self.layers if layer["hn_type"] == "output_layer"]
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("expected a single input layer and a single output layer")
        self.input_layer, self.output_layer = inputs[0]["name"], outputs[0]["name"]
        (last_op,) = [op for op in outputs[0]["ops"]]
        arrays = self.arrays[last_op["name"]]
        self.output_quant = (arrays["f_output_scale"].to(torch.float32), arrays["f_output_zero_point"].to(torch.float32))

    def run_layer(self, layer: dict, inputs: list[torch.Tensor]) -> torch.Tensor:
        values = {f"input_placeholder_{i}": x for i, x in enumerate(inputs)}
        for op in layer["ops"]:
            op_inputs = [values[p] for p in op["preds"]]
            outputs = intops.run_op(op, self.arrays[op["name"]], op_inputs)
            if len(outputs) != 1:
                raise ValueError(f"{op['name']}: {len(outputs)} outputs")
            values[op["name"]] = outputs[0]
        (pred,) = layer["flow_outputs"]["output_placeholder_0"]
        return values[pred]

    def forward(self, images: torch.Tensor, keep: bool = False) -> dict[str, torch.Tensor]:
        """Run all layers. Returns every layer output if keep, else the last integer layer output."""
        outputs: dict[str, torch.Tensor] = {}
        for layer in self.layers:
            name = layer["name"]
            if name == self.input_layer:
                inputs = [images.to(self.device, torch.int64)]
            else:
                inputs = [outputs[src] for src in layer["hn_inputs"]]
            outputs[name] = self.run_layer(layer, inputs)
        return outputs if keep else {self.output_layer: outputs[self.output_layer]}

    def logits(self, integer_output: torch.Tensor) -> torch.Tensor:
        scale, zero = self.output_quant
        return (integer_output.to(torch.float32) - zero) * scale
