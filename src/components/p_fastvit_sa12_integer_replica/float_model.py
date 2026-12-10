"""Floating-point FastViT trunks that end in a grid of 512-dimensional tokens: fastvit_sa12 and fastvit_s12.

The network is written in the inference form, where every reparameterized branch and folded batch norm is one
convolution, so that DFC parses stem and stages 1 to 3 into the same layers as the fastvit_sa12 of component f.
The two variants differ in stage 4 only. Against the classifiers:

    stage 4   the entry convolution has stride 1 instead of 2, so the stage keeps the resolution of stage 3, 1/16
              of the input. "attention" (fastvit_sa12): position encoding and two attention blocks. "repmixer"
              (fastvit_s12): two RepMixer blocks, no attention anywhere in the network.
    stage 5   optional, off by default, attention only: position encoding and two attention blocks at 512
              channels, no entry convolution, no downsampling. It starts close to the identity: its layer scales
              start at a small value and its position-encoding convolution starts at zero
    removed   the final convolution with its squeeze-excite, the global pooling and the 1000-class classifier
    input     in_channels is 3, or 6 for the current frame concatenated with one frame of history

forward returns the feature map (N, 512, S/16, S/16) for an input of side S, which is what the Hailo-8 computes;
tokens() flattens it to (N, (S/16)**2, 512) on the host: 576 tokens at S = 384. Weights are randomly initialized.
"""

from __future__ import annotations

import torch
from torch import nn

STAGE_CHANNELS = (64, 128, 256, 512)
STAGE_BLOCKS = (2, 2, 6, 2)
HEADS = 16  # of fastvit_sa12 at 512 channels: 32 dimensions per head
MLP_RATIO = 4


def conv(cin: int, cout: int, kernel: int, stride: int = 1, groups: int = 1, act: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups)]
    if act:
        layers.append(nn.GELU())
    return nn.Sequential(*layers)


class LayerScale(nn.Module):
    def __init__(self, channels: int, init: float):
        super().__init__()
        self.scale = nn.Parameter(torch.full((channels, 1, 1), float(init)))

    def forward(self, x):
        return self.scale * x


class ConvFFN(nn.Module):
    """7x7 depthwise convolution, 1x1 expansion with GELU, 1x1 projection."""

    def __init__(self, channels: int):
        super().__init__()
        self.depthwise = conv(channels, channels, 7, groups=channels)
        self.expand = conv(channels, channels * MLP_RATIO, 1, act=True)
        self.project = conv(channels * MLP_RATIO, channels, 1)

    def forward(self, x):
        return self.project(self.expand(self.depthwise(x)))


class RepMixerBlock(nn.Module):
    """Reparameterized RepMixer (one depthwise 3x3) followed by the residual ConvFFN."""

    def __init__(self, channels: int, layer_scale: float):
        super().__init__()
        self.mixer = conv(channels, channels, 3, groups=channels)
        self.ffn = ConvFFN(channels)
        self.layer_scale = LayerScale(channels, layer_scale)

    def forward(self, x):
        x = self.mixer(x)
        return x + self.layer_scale(self.ffn(x))


class PatchEmbed(nn.Module):
    """Entry of a stage: grouped 7x7 convolution with the given stride, then 1x1 with GELU."""

    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.reduce = conv(cin, cout, 7, stride, groups=cin)
        self.project = conv(cout, cout, 1, act=True)

    def forward(self, x):
        return self.project(self.reduce(x))


class PositionEncoding(nn.Module):
    """x + depthwise7x7(x). `fused` computes the same with one convolution, the form DFC sees in fastvit_sa12."""

    def __init__(self, channels: int, zero_init: bool):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 7, 1, 3, groups=channels)
        self.fused = False
        if zero_init:
            nn.init.zeros_(self.conv.weight)
            nn.init.zeros_(self.conv.bias)

    def fuse(self) -> None:
        if self.fused:
            raise RuntimeError("the position encoding is already fused")
        with torch.no_grad():
            self.conv.weight[:, 0, 3, 3] += 1.0
        self.fused = True

    def forward(self, x):
        return self.conv(x) if self.fused else x + self.conv(x)


class Attention(nn.Module):
    """Multi-head self-attention over the H*W positions of a feature map."""

    def __init__(self, channels: int, heads: int):
        super().__init__()
        if channels % heads:
            raise ValueError(f"{channels} channels do not divide into {heads} heads")
        self.heads, self.head_dim = heads, channels // heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(channels, channels * 3, bias=False)
        self.proj = nn.Linear(channels, channels)

    def forward(self, x):
        batch, channels, height, width = x.shape
        count = height * width
        tokens = torch.flatten(x, start_dim=2).transpose(-2, -1)
        qkv = self.qkv(tokens).reshape(batch, count, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        weights = ((q * self.scale) @ k.transpose(-2, -1)).softmax(dim=-1)
        tokens = self.proj((weights @ v).transpose(1, 2).reshape(batch, count, channels))
        return tokens.transpose(-2, -1).reshape(batch, channels, height, width)


class AttentionBlock(nn.Module):
    """x + s1 * attention(norm(x)), then x + s2 * ConvFFN(x)."""

    def __init__(self, channels: int, heads: int, layer_scale: float):
        super().__init__()
        self.norm = nn.BatchNorm2d(channels)
        self.attention = Attention(channels, heads)
        self.layer_scale_1 = LayerScale(channels, layer_scale)
        self.ffn = ConvFFN(channels)
        self.layer_scale_2 = LayerScale(channels, layer_scale)

    def forward(self, x):
        x = x + self.layer_scale_1(self.attention(self.norm(x)))
        return x + self.layer_scale_2(self.ffn(x))


def attention_stage(channels: int, heads: int, layer_scale: float, zero_position: bool) -> nn.Sequential:
    return nn.Sequential(PositionEncoding(channels, zero_position),
                         AttentionBlock(channels, heads, layer_scale),
                         AttentionBlock(channels, heads, layer_scale))


class FastViTEncoder(nn.Module):
    def __init__(self, stage4: str = "attention", in_channels: int = 3, layer_scale: float = 1.0,
                 heads: int = HEADS, stage5: bool = False, new_layer_scale: float = 1e-5):
        """stage4: "attention" for fastvit_sa12, "repmixer" for fastvit_s12. in_channels: 3, or 6 with one frame of
        history. layer_scale: initial value in stages 1 to 4. heads: attention heads per block. stage5: append the fifth stage, whose
        layer scales start at new_layer_scale."""
        super().__init__()
        if stage4 not in ("attention", "repmixer"):
            raise ValueError(f"stage4 is 'attention' or 'repmixer', not {stage4!r}")
        if stage4 == "repmixer" and stage5:
            raise ValueError("stage 5 is defined for the attention variant only")
        c1, c2, c3, c4 = STAGE_CHANNELS
        self.stem = nn.Sequential(conv(in_channels, c1, 3, 2, act=True), conv(c1, c1, 3, 2, groups=c1, act=True),
                                  conv(c1, c1, 1, act=True))
        self.stage1 = nn.Sequential(*(RepMixerBlock(c1, layer_scale) for _ in range(STAGE_BLOCKS[0])))
        self.embed2 = PatchEmbed(c1, c2, stride=2)
        self.stage2 = nn.Sequential(*(RepMixerBlock(c2, layer_scale) for _ in range(STAGE_BLOCKS[1])))
        self.embed3 = PatchEmbed(c2, c3, stride=2)
        self.stage3 = nn.Sequential(*(RepMixerBlock(c3, layer_scale) for _ in range(STAGE_BLOCKS[2])))
        self.embed4 = PatchEmbed(c3, c4, stride=1)
        if stage4 == "attention":
            self.stage4 = attention_stage(c4, heads, layer_scale, zero_position=False)
        else:
            self.stage4 = nn.Sequential(*(RepMixerBlock(c4, layer_scale) for _ in range(STAGE_BLOCKS[3])))
        self.stage5 = attention_stage(c4, heads, new_layer_scale, zero_position=True) if stage5 else None

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: (N, in_channels, S, S), normalized, S a multiple of 16. Returns the feature map (N, 512, S/16, S/16)."""
        x = self.stage1(self.stem(images))
        x = self.stage2(self.embed2(x))
        x = self.stage3(self.embed3(x))
        x = self.stage4(self.embed4(x))
        return x if self.stage5 is None else self.stage5(x)

    @staticmethod
    def tokens(features: torch.Tensor) -> torch.Tensor:
        """(N, 512, H, W) -> (N, H*W, 512), row by row."""
        return features.flatten(2).transpose(1, 2)

    def frozen_modules(self) -> list[nn.Module]:
        """Stem and stages 1 to 3 with their entry convolutions: everything before stage 4."""
        return [self.stem, self.stage1, self.embed2, self.stage2, self.embed3, self.stage3]

    def freeze_through_stage3(self) -> None:
        for module in self.frozen_modules():
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)

    def attention_blocks(self) -> int:
        return sum(isinstance(module, AttentionBlock) for module in self.modules())

    def fuse(self) -> "FastViTEncoder":
        """Fold the identity of every position encoding into its convolution, for export."""
        for module in self.modules():
            if isinstance(module, PositionEncoding):
                module.fuse()
        return self
