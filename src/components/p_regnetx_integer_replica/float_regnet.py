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
    input     in_channels is 3, or 6 for the current frame concatenated with one frame of history

forward returns the feature map (N, 912, S/16, S/16) for an input of side S, which is what the Hailo-8 computes;
tokens() flattens it to (N, (S/16)**2, 912) on the host: 576 tokens at S = 384. Weights are randomly initialized.
"""

from __future__ import annotations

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
    def __init__(self, in_channels: int = 3):
        """in_channels: 3, or 6 with one frame of history."""
        super().__init__()
        c1, c2, c3, c4 = STAGE_CHANNELS
        self.stem = nn.Sequential(conv(in_channels, STEM_CHANNELS, 3, 2), nn.ReLU())
        self.stage1 = stage(STEM_CHANNELS, c1, STAGE_BLOCKS[0], stride=2)
        self.stage2 = stage(c1, c2, STAGE_BLOCKS[1], stride=2)
        self.stage3 = stage(c2, c3, STAGE_BLOCKS[2], stride=2)
        self.stage4 = stage(c3, c4, STAGE_BLOCKS[3], stride=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: (N, in_channels, S, S), normalized, S a multiple of 16. Returns (N, 912, S/16, S/16)."""
        return self.stage4(self.stage3(self.stage2(self.stage1(self.stem(images)))))

    @staticmethod
    def tokens(features: torch.Tensor) -> torch.Tensor:
        """(N, 912, H, W) -> (N, H*W, 912), row by row."""
        return features.flatten(2).transpose(1, 2)

    def frozen_modules(self) -> list[nn.Module]:
        """Stem and stages 1 to 3: everything before stage 4."""
        return [self.stem, self.stage1, self.stage2, self.stage3]

    def attention_blocks(self) -> int:
        return 0

    def fuse(self) -> "RegNetXEncoder":
        """Nothing to fold: the network is already one convolution per layer."""
        return self
