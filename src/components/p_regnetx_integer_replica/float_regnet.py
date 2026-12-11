"""Floating-point RegNetX-1.6GF trunk that ends in a grid of 912-dimensional tokens.

The network is written in the inference form, every batch norm folded into its convolution. The architecture is
the regnetx_1.6gf of Radosavovic et al., "Designing Network Design Spaces" (CVPR 2020): a 3x3 stem of 32 channels
with stride 2, then four stages of X blocks with widths 72, 168, 408, 912, depths 2, 4, 10, 2, group width 24 and
bottleneck ratio 1. An X block is 1x1, grouped 3x3, 1x1 with a residual connection, ReLU after the first two
convolutions and after the addition; the first block of a stage carries the stride and a 1x1 projection on the
shortcut. Against the classifier:

    stage 4   the first block has stride 1 instead of 2, so the stage keeps the resolution of stage 3, 1/16 of the
              input.
    removed   the global pooling and the 1000-class classifier
    projection  optional: a 1x1 convolution without activation after stage 4, the projection matrix that takes
              every token from 912 dimensions to the width of the language model that reads the tokens
    input     in_channels is 3, or 6 for the current frame concatenated with one frame of history along the
              channel axis, current frame first. A first layer over 6 channels is a 3D convolution of temporal
              depth 2 over the two frames, written as a 2D convolution

forward returns the feature map (N, D, S/16, S/16) for an input of side S, which is what the Hailo-8 computes,
D = 912 or the width of the projection; tokens() flattens it to (N, (S/16)**2, D) on the host: 576 tokens at
S = 384.

Weights are randomly initialized. load_model_zoo() replaces those of the trunk with the ImageNet weights of the regnetx_1.6gf
ONNX of the Hailo Model Zoo (pycls, RegNetX-1.6GF_dds_8gpu), folding each batch norm into its convolution. With
6 input channels the kernel of the first layer is repeated over the two frames and halved, so that two identical
frames give the output of the 3-channel network. The projection has no pretrained weights and stays random.
"""


from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

STEM_CHANNELS = 32
STAGE_CHANNELS = (72, 168, 408, 912)
STAGE_BLOCKS = (2, 4, 10, 2)
GROUP_WIDTH = 24


def conv(cin: int, cout: int, kernel: int, stride: int = 1, groups: int = 1) -> nn.Conv2d:
    return nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups)


class XBlock(nn.Module):
    """relu(shortcut(x) + 1x1(relu(grouped3x3(relu(1x1(x)))))), bottleneck ratio 1."""

    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        if cout % GROUP_WIDTH:
            raise ValueError(f"{cout} channels do not divide into groups of {GROUP_WIDTH}")
        self.reduce = conv(cin, cout, 1)
        self.grouped = conv(cout, cout, 3, stride, groups=cout // GROUP_WIDTH)
        self.project = conv(cout, cout, 1)
        self.shortcut = conv(cin, cout, 1, stride) if cin != cout or stride != 1 else None
        self.relu = nn.ReLU()

    def forward(self, x):
        y = self.project(self.relu(self.grouped(self.relu(self.reduce(x)))))
        return self.relu(y + (x if self.shortcut is None else self.shortcut(x)))


def stage(cin: int, cout: int, blocks: int, stride: int) -> nn.Sequential:
    """The first block changes the width and carries the stride."""
    return nn.Sequential(XBlock(cin, cout, stride), *(XBlock(cout, cout, 1) for _ in range(blocks - 1)))


class RegNetXEncoder(nn.Module):
    def __init__(self, in_channels: int = 3, stage4_stride: int = 1, project: int = 0):
        """in_channels: 3, or 6 with one frame of history. stage4_stride: 1; 2 rebuilds the trunk of the classifier,
        which is used to check loaded weights against the Model Zoo ONNX. project: width of the projection after
        stage 4, 0 for none."""
        super().__init__()
        if in_channels % 3:
            raise ValueError(f"in_channels is a multiple of 3, not {in_channels}")
        self.frames = in_channels // 3
        c1, c2, c3, c4 = STAGE_CHANNELS
        self.stem = nn.Sequential(conv(in_channels, STEM_CHANNELS, 3, 2), nn.ReLU())
        self.stage1 = stage(STEM_CHANNELS, c1, STAGE_BLOCKS[0], stride=2)
        self.stage2 = stage(c1, c2, STAGE_BLOCKS[1], stride=2)
        self.stage3 = stage(c2, c3, STAGE_BLOCKS[2], stride=2)
        self.stage4 = stage(c3, c4, STAGE_BLOCKS[3], stride=stage4_stride)
        self.projection = conv(c4, project, 1) if project else None

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: (N, in_channels, S, S), normalized, S a multiple of 16. Returns (N, D, S/16, S/16)."""
        x = self.stage4(self.stage3(self.stage2(self.stage1(self.stem(images)))))
        return x if self.projection is None else self.projection(x)

    @staticmethod
    def tokens(features: torch.Tensor) -> torch.Tensor:
        """(N, D, H, W) -> (N, H*W, D), row by row."""
        return features.flatten(2).transpose(1, 2)

    def frozen_modules(self) -> list[nn.Module]:
        """Stem and stages 1 to 3: everything before stage 4."""
        return [self.stem, self.stage1, self.stage2, self.stage3]

    def load_model_zoo(self, onnx_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
        """Load the weights of the Model Zoo regnetx_1.6gf ONNX, every batch norm folded into its convolution.
        Returns weight and bias of the 1000-class classifier, which this trunk does not hold. Any missing,
        unused or misshaped tensor raises."""
        import onnx
        from onnx import numpy_helper

        graph = onnx.load(str(onnx_path)).graph
        tensors = {t.name: numpy_helper.to_array(t).astype(np.float64) for t in graph.initializer}
        epsilons = {node.input[1][: -len(".weight")]: next((a.f for a in node.attribute if a.name == "epsilon"), 1e-5)
                    for node in graph.node if node.op_type == "BatchNormalization"}
        used: set[str] = set()

        def take(name: str) -> np.ndarray:
            if name not in tensors:
                raise KeyError(f"{onnx_path} holds no tensor {name}")
            used.add(name)
            return tensors[name]

        def folded(conv_name: str, bn_name: str, target: nn.Conv2d, frames: int = 1) -> None:
            if bn_name not in epsilons:
                raise KeyError(f"{onnx_path} holds no batch norm {bn_name}")
            gamma, beta, mean, variance = (take(f"{bn_name}.{part}") for part in
                                           ("weight", "bias", "running_mean", "running_var"))
            scale = gamma / np.sqrt(variance + epsilons[bn_name])
            weight = take(f"{conv_name}.weight") * scale[:, None, None, None]
            weight = np.concatenate([weight] * frames, axis=1) / frames
            if tuple(weight.shape) != tuple(target.weight.shape):
                raise ValueError(f"{conv_name}: shape {weight.shape}, the model expects {tuple(target.weight.shape)}")
            with torch.no_grad():
                target.weight.copy_(torch.from_numpy(weight))
                target.bias.copy_(torch.from_numpy(beta - mean * scale))

        folded("stem.conv", "stem.bn", self.stem[0], self.frames)
        for s, blocks in enumerate((self.stage1, self.stage2, self.stage3, self.stage4), start=1):
            for b, block in enumerate(blocks, start=1):
                prefix = f"s{s}.b{b}"
                folded(f"{prefix}.f.a", f"{prefix}.f.a_bn", block.reduce)
                folded(f"{prefix}.f.b", f"{prefix}.f.b_bn", block.grouped)
                folded(f"{prefix}.f.c", f"{prefix}.f.c_bn", block.project)
                if block.shortcut is not None:
                    folded(f"{prefix}.proj", f"{prefix}.bn", block.shortcut)
        classifier = torch.from_numpy(take("head.fc.weight")), torch.from_numpy(take("head.fc.bias"))
        unused = sorted(name for name, value in tensors.items()
                        if name not in used and value.ndim and not name.endswith("num_batches_tracked"))
        if unused:
            raise ValueError(f"{onnx_path}: tensors not loaded: {unused[:8]}")
        return classifier
