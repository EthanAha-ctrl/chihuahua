"""RegNetX-1.6GF encoder of float_regnet.py with Dynamic Tanh in the place of normalization, for the ablation of
README.md against the weight standardization of nf_regnet.py.

Dynamic Tanh (Zhu et al., "Transformers without Normalization", CVPR 2025) is the elementwise map

    DyT(x) = weight * tanh(alpha * x) + bias

with one learned scalar alpha, initialized at 0.5, and a learned weight and bias per channel. Two placements:

    conv    one DyT after every convolution of the trunk, where the batch norm of RegNetX stands: after the stem,
            after each of the three convolutions of a block and after the shortcut convolution
    block   one DyT per residual block, on the residual branch before the addition

In both the weight of the DyT that ends a residual branch starts at zero, so that every block starts as
relu(shortcut(x)). Unlike weight standardization, DyT does not fold into the convolutions: the tanh stays in the
graph. The head and the interface are those of nf_regnet.NFRegNetXEncoder.

DyT keeps more activations for the backward pass than weight standardization: with one DyT per convolution a batch
of 3 clips does not fit in 16 GB where weight standardization holds 6. Under autograd every block is therefore run
with gradient checkpointing, which recomputes its activations in the backward pass and leaves the result unchanged.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from float_regnet import GROUP_WIDTH, STAGE_BLOCKS, STAGE_CHANNELS, STEM_CHANNELS, conv


class _DyTFunction(torch.autograd.Function):
    """weight * tanh(alpha * x) + bias in the dtype of x. The backward pass keeps x and tanh(alpha * x) only; the
    composition of elementwise operations would keep four tensors of the size of x, promoted to float32."""

    @staticmethod
    def forward(ctx, x, alpha, weight, bias):
        t = torch.tanh(x * alpha.to(x.dtype))
        ctx.save_for_backward(x, t, alpha, weight)
        return torch.addcmul(bias.to(x.dtype), t, weight.to(x.dtype))

    @staticmethod
    def backward(ctx, grad):
        x, t, alpha, weight = ctx.saved_tensors
        grad_t = grad * weight.to(grad.dtype)
        grad_u = grad_t * (1.0 - t * t)
        return (grad_u * alpha.to(grad.dtype), (grad_u * x).sum().to(alpha.dtype),
                (grad * t).sum(dim=(0, 2, 3), keepdim=True).to(weight.dtype),
                grad.sum(dim=(0, 2, 3), keepdim=True).to(weight.dtype))


class DyT(nn.Module):
    def __init__(self, channels: int, weight: float = 1.0):
        super().__init__()
        self.alpha = nn.Parameter(torch.full((), 0.5))
        self.weight = nn.Parameter(torch.full((1, channels, 1, 1), weight))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _DyTFunction.apply(x, self.alpha, self.weight, self.bias)


class DyTXBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, per_conv: bool):
        super().__init__()
        if cout % GROUP_WIDTH:
            raise ValueError(f"{cout} channels do not divide into groups of {GROUP_WIDTH}")
        self.reduce = conv(cin, cout, 1)
        self.grouped = conv(cout, cout, 3, stride, groups=cout // GROUP_WIDTH)
        self.project = conv(cout, cout, 1)
        self.shortcut = conv(cin, cout, 1, stride) if cin != cout or stride != 1 else None
        self.norm_reduce = DyT(cout) if per_conv else nn.Identity()
        self.norm_grouped = DyT(cout) if per_conv else nn.Identity()
        self.norm_shortcut = DyT(cout) if per_conv and self.shortcut is not None else nn.Identity()
        self.norm_branch = DyT(cout, weight=0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.norm_reduce(self.reduce(x)))
        y = F.relu(self.norm_grouped(self.grouped(y)))
        y = self.norm_branch(self.project(y))
        return F.relu(y + (x if self.shortcut is None else self.norm_shortcut(self.shortcut(x))))


class DyTAttentionBlock(nn.Module):
    """A transformer block on the 1/16 grid: self-attention over all positions of the frame pair, then a two-layer
    perceptron, each on a residual branch behind a DyT. The linear maps are 1 x 1 convolutions, so the block keeps
    the NCHW layout of the trunk. There is no position embedding: the zero padding of the convolutions before it
    already marks the position, and the views differ in grid size. The last map of each branch starts at zero, so
    the block starts as the identity."""

    def __init__(self, channels: int, heads: int = 8, ratio: int = 2):
        super().__init__()
        if channels % heads:
            raise ValueError(f"{channels} channels do not divide into {heads} heads")
        self.heads = heads
        self.norm_attention = DyT(channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.project = nn.Conv2d(channels, channels, 1)
        self.norm_mlp = DyT(channels)
        self.expand = nn.Conv2d(channels, ratio * channels, 1)
        self.reduce = nn.Conv2d(ratio * channels, channels, 1)

    fused = True  # the fused attention kernel; False for the explicit product in single precision

    def zero_branches(self) -> None:
        for module in (self.project, self.reduce):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        q, k, v = self.qkv(self.norm_attention(x)).reshape(n, 3, self.heads, c // self.heads, h * w).unbind(1)
        q, k, v = q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2)
        if self.fused:
            y = F.scaled_dot_product_attention(q, k, v)
        else:  # explicit product in single precision, outside the mixed-precision context
            with torch.autocast(x.device.type, enabled=False):
                q, k, v = q.float(), k.float(), v.float()
                y = ((q @ k.transpose(-1, -2)) * q.shape[-1] ** -0.5).softmax(-1) @ v
            y = y.to(x.dtype)
        x = x + self.project(y.transpose(-1, -2).reshape(n, c, h, w))
        return x + self.reduce(F.gelu(self.expand(self.norm_mlp(x))))


def dyt_stage(cin: int, cout: int, blocks: int, stride: int, per_conv: bool) -> nn.Sequential:
    return nn.Sequential(DyTXBlock(cin, cout, stride, per_conv),
                         *(DyTXBlock(cout, cout, 1, per_conv) for _ in range(blocks - 1)))


class DyTRegNetXEncoder(nn.Module):
    def __init__(self, width: int, placement: str, in_channels: int = 6, attention: int = 0,
                 stage4: int = STAGE_CHANNELS[3]):
        """width: D. placement: 'conv' or 'block'. attention: transformer blocks between stage 4 and the head.
        stage4: channels of stage 4, 912 in RegNetX-1.6GF; a multiple of the group width.
        Returns 2 * width channels on the 1/16 grid."""
        super().__init__()
        if placement not in ("conv", "block"):
            raise ValueError(f"placement is 'conv' or 'block', not {placement!r}")
        per_conv = placement == "conv"
        self.width = width
        c1, c2, c3 = STAGE_CHANNELS[:3]
        c4 = stage4
        self.stem = conv(in_channels, STEM_CHANNELS, 3, 2)
        self.norm_stem = DyT(STEM_CHANNELS) if per_conv else nn.Identity()
        self.stage1 = dyt_stage(STEM_CHANNELS, c1, STAGE_BLOCKS[0], 2, per_conv)
        self.stage2 = dyt_stage(c1, c2, STAGE_BLOCKS[1], 2, per_conv)
        self.stage3 = dyt_stage(c2, c3, STAGE_BLOCKS[2], 2, per_conv)
        self.stage4 = dyt_stage(c3, c4, STAGE_BLOCKS[3], 1, per_conv)
        self.attention = nn.ModuleList(DyTAttentionBlock(c4) for _ in range(attention))
        self.head = nn.Conv2d(c4, 2 * width, 1)
        nn.init.zeros_(self.head.bias)
        for module in self.modules():
            if isinstance(module, nn.Conv2d) and module is not self.head:
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)
        for block in self.attention:
            block.zero_branches()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.norm_stem(self.stem(images)))
        for stage in (self.stage1, self.stage2, self.stage3, self.stage4, self.attention):
            for block in stage:
                if torch.is_grad_enabled():
                    x = checkpoint(block, x, use_reentrant=False)
                else:
                    x = block(x)
        return self.head(x)

    def decay_parameters(self) -> list[nn.Parameter]:
        """Convolution weights; the parameters of DyT and the biases take no weight decay."""
        return [m.weight for m in self.modules() if isinstance(m, nn.Conv2d)]
