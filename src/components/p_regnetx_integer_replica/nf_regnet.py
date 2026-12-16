"""Training form of the RegNetX-1.6GF encoder of float_regnet.py: no normalization layer, scaled weight
standardization on every convolution of the trunk.

The topology is that of float_regnet.RegNetXEncoder, so that the trained network folds into it without a change of
the graph the Hailo-8 runs. Following Brock et al., "Characterizing signal propagation to close the performance gap
in unnormalized ResNets" (ICLR 2021), each convolution of the trunk uses the weight

    W_hat = gain * gamma * (W - mean(W)) / sqrt(fan_in * var(W))

with mean and variance over the fan-in of each output channel, a learned gain per output channel, and gamma the
constant that restores unit variance after the nonlinearity that precedes the convolution: sqrt(2 / (1 - 1/pi)) after
a ReLU, 1 on the image. The residual branch of every block is multiplied by alpha * skip, skip a learned scalar
initialized at zero (SkipInit), so that every block starts as relu(shortcut(x)).

Against the NF-RegNet of that paper the block keeps the post-activation form of RegNetX, relu(shortcut + branch), and
the input of a block is not divided by its expected standard deviation; both would change the graph on the chip.

The head is a plain 1x1 convolution from 912 to 2 * width channels without activation: the first width channels are
the increment g, the last width channels the logit a of the forgetting gate. Its bias starts at zero.

fold() returns a float_regnet.RegNetXEncoder with the same function, every W_hat written out as a plain weight.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from float_regnet import GROUP_WIDTH, STAGE_BLOCKS, STAGE_CHANNELS, STEM_CHANNELS, RegNetXEncoder

GAMMA_RELU = math.sqrt(2.0 / (1.0 - 1.0 / math.pi))
ALPHA = 0.2


class WSConv2d(nn.Conv2d):
    """Convolution with scaled weight standardization. gamma: 1 on the image, GAMMA_RELU after a ReLU."""

    def __init__(self, cin: int, cout: int, kernel: int, stride: int = 1, groups: int = 1, gamma: float = GAMMA_RELU):
        super().__init__(cin, cout, kernel, stride, kernel // 2, groups=groups)
        self.gain = nn.Parameter(torch.ones(cout, 1, 1, 1))
        self.fan_in = self.weight[0].numel()
        self.gamma = gamma
        nn.init.zeros_(self.bias)

    def standardized(self) -> torch.Tensor:
        weight = self.weight
        mean = weight.mean(dim=(1, 2, 3), keepdim=True)
        variance = weight.var(dim=(1, 2, 3), keepdim=True)
        return (weight - mean) * torch.rsqrt(variance * self.fan_in + 1e-8) * (self.gain * self.gamma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.standardized(), self.bias, self.stride, self.padding, self.dilation, self.groups)


class NFXBlock(nn.Module):
    """relu(shortcut(x) + ALPHA * skip * 1x1(relu(grouped3x3(relu(1x1(x)))))). The input x follows a ReLU."""

    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        if cout % GROUP_WIDTH:
            raise ValueError(f"{cout} channels do not divide into groups of {GROUP_WIDTH}")
        self.reduce = WSConv2d(cin, cout, 1)
        self.grouped = WSConv2d(cout, cout, 3, stride, groups=cout // GROUP_WIDTH)
        self.project = WSConv2d(cout, cout, 1)
        self.shortcut = WSConv2d(cin, cout, 1, stride) if cin != cout or stride != 1 else None
        self.skip = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.project(F.relu(self.grouped(F.relu(self.reduce(x)))))
        return F.relu(y * (ALPHA * self.skip) + (x if self.shortcut is None else self.shortcut(x)))


def nf_stage(cin: int, cout: int, blocks: int, stride: int) -> nn.Sequential:
    return nn.Sequential(NFXBlock(cin, cout, stride), *(NFXBlock(cout, cout, 1) for _ in range(blocks - 1)))


class NFRegNetXEncoder(nn.Module):
    def __init__(self, width: int, in_channels: int = 6):
        """width: D, the width of the latent. The network returns 2 * width channels on the 1/16 grid."""
        super().__init__()
        self.width = width
        self.in_channels = in_channels
        c1, c2, c3, c4 = STAGE_CHANNELS
        self.stem = WSConv2d(in_channels, STEM_CHANNELS, 3, 2, gamma=1.0)
        self.stage1 = nf_stage(STEM_CHANNELS, c1, STAGE_BLOCKS[0], stride=2)
        self.stage2 = nf_stage(c1, c2, STAGE_BLOCKS[1], stride=2)
        self.stage3 = nf_stage(c2, c3, STAGE_BLOCKS[2], stride=2)
        self.stage4 = nf_stage(c3, c4, STAGE_BLOCKS[3], stride=1)
        self.head = nn.Conv2d(c4, 2 * width, 1)
        nn.init.zeros_(self.head.bias)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: (N, in_channels, S, S), normalized, S a multiple of 16. Returns (N, 2 * width, S/16, S/16)."""
        x = F.relu(self.stem(images))
        return self.head(self.stage4(self.stage3(self.stage2(self.stage1(x)))))

    def decay_parameters(self) -> list[nn.Parameter]:
        """Convolution weights; gains, biases and skip scalars take no weight decay."""
        return [m.weight for m in self.modules() if isinstance(m, nn.Conv2d)]

    @torch.no_grad()
    def fold(self) -> RegNetXEncoder:
        """The same function as a float_regnet.RegNetXEncoder: plain convolutions, the graph compiled for the chip."""
        plain = RegNetXEncoder(in_channels=self.in_channels, stage4_stride=1, project=2 * self.width).to(self.head.weight)

        def copy(target: nn.Conv2d, source: WSConv2d, scale: torch.Tensor | float = 1.0) -> None:
            target.weight.copy_(source.standardized() * scale)
            target.bias.copy_(source.bias * scale)

        copy(plain.stem[0], self.stem)
        for name in ("stage1", "stage2", "stage3", "stage4"):
            for target, source in zip(getattr(plain, name), getattr(self, name), strict=True):
                copy(target.reduce, source.reduce)
                copy(target.grouped, source.grouped)
                copy(target.project, source.project, ALPHA * source.skip)
                if source.shortcut is not None:
                    copy(target.shortcut, source.shortcut)
        plain.projection.weight.copy_(self.head.weight)
        plain.projection.bias.copy_(self.head.bias)
        return plain


def check_fold(width: int = 256, side: int = 192) -> float:
    """Largest absolute difference between the training form and its folded form on a random input, with every skip
    scalar set to a nonzero value so that the residual branches take part."""
    torch.manual_seed(0)
    model = NFRegNetXEncoder(width).double().eval()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, NFXBlock):
                module.skip.fill_(0.7)
            if isinstance(module, WSConv2d):
                module.bias.normal_(std=0.1)
                module.gain.uniform_(0.5, 1.5)
        images = torch.randn(2, 6, side, side, dtype=torch.float64)
        return (model(images) - model.fold().double().eval()(images)).abs().max().item()


if __name__ == "__main__":
    difference = check_fold()
    print(f"fold: max abs difference {difference:.3e}")
    if difference > 1e-9:
        raise SystemExit("fold does not reproduce the training form")
