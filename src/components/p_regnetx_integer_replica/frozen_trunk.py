"""Frozen reference encoders as the trunk of the pretraining, for the comparison of README.md with the RegNetX
trunk trained from scratch.

The trunk takes the place of the stem and the four stages of dyt_regnet.DyTRegNetXEncoder: it reads the frame pair
and returns features on the 1/16 grid, and a trained head maps them to the 2 D channels (g and the logit of the
gate): a 1 x 1 convolution, after `hidden` layers of 3 x 3 convolution, 512 channels and GELU when hidden > 0. The
trunk takes no gradient and stays in evaluation mode; the recurrence, the velocity
field and the loss of pretrain.py are unchanged. The principal-axis hinge of the loss sets the scale of the state, so
the held-out objective of two trunks is on one scale.

Trunks, all at ImageNet input statistics:

    dinov3_vitb16      DINOv3 ViT-B/16 (transformers, local directory dinov3-vitb16-pretrain-lvd1689m with
                       config.json and model.safetensors). An encoder of single images: each frame of the pair is
                       encoded on its own and the two feature maps are concatenated along the channels, 2 x 768.
    vjepa21_vitb       V-JEPA 2.1 ViT-B/16 at 384, distilled from ViT-G (torch.hub, facebookresearch/vjepa2 at the
                       commit VJEPA_COMMIT; weights vjepa2_1_vitb_dist_vitG_384.pt). The pair is one tubelet, in the
                       order of time: 768 channels. Rotary position embedding, interpolated to the grid of the view.
    imagenet_regnetx   RegNetX-1.6GF trained with labels on ImageNet (timm, regnetx_016.tv2_in1k). Per frame, stage
                       3 (stride 16, 408 channels) and stage 4 (stride 32, 912 channels) upsampled by two; the two
                       frames concatenated, 2 x 1320.

The weights are read from the directory `weights` (dinov3) and from the caches of torch.hub and timm (the other
two); a missing file is an error.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

TRUNKS = ("dinov3_vitb16", "vjepa21_vitb", "imagenet_regnetx")
VJEPA_COMMIT = "204698b45b3712590f06245fbfba32d3be539812"
VJEPA_WEIGHTS = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt"


class DINOv3Trunk(nn.Module):
    channels = 2 * 768

    def __init__(self, weights: Path):
        super().__init__()
        from transformers import AutoModel
        directory = weights / "dinov3-vitb16-pretrain-lvd1689m"
        if not (directory / "model.safetensors").is_file():
            raise FileNotFoundError(f"no model.safetensors in {directory}")
        self.model = AutoModel.from_pretrained(directory, local_files_only=True)
        self.skip = 1 + self.model.config.num_register_tokens  # class token and registers come first

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        n, _, h, w = pairs.shape
        tokens = self.model(pixel_values=torch.cat([pairs[:, :3], pairs[:, 3:]])).last_hidden_state[:, self.skip:]
        maps = tokens.transpose(1, 2).unflatten(2, (h // 16, w // 16))
        return torch.cat([maps[:n], maps[n:]], dim=1)


class VJEPA21Trunk(nn.Module):
    channels = 768

    def __init__(self):
        super().__init__()
        # The hub entry of the repository fetches its weights from its own VJEPA_BASE_URL, which is not the public
        # address; the network is built without weights and the checkpoint its README lists is loaded here, with the
        # key and the cleaning of names that the hub entry uses.
        self.model, _ = torch.hub.load(f"facebookresearch/vjepa2:{VJEPA_COMMIT}", "vjepa2_1_vit_base_384",
                                       pretrained=False, trust_repo=True)
        state = torch.hub.load_state_dict_from_url(VJEPA_WEIGHTS, map_location="cpu")["ema_encoder"]
        state = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state.items()}
        self.model.load_state_dict(state, strict=True)

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        n, _, h, w = pairs.shape
        tokens = self.model(torch.stack([pairs[:, 3:], pairs[:, :3]], dim=2))  # (N, 3, 2, H, W): earlier frame first
        if tokens.shape[1] != (h // 16) * (w // 16):
            raise RuntimeError(f"V-JEPA 2.1 returned {tuple(tokens.shape)} for a {h} x {w} pair")
        return tokens.transpose(1, 2).unflatten(2, (h // 16, w // 16))


class ImageNetRegNetXTrunk(nn.Module):
    channels = 2 * (408 + 912)

    def __init__(self):
        super().__init__()
        import timm
        self.model = timm.create_model("regnetx_016.tv2_in1k", pretrained=True, features_only=True, out_indices=(3, 4))

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        n = pairs.shape[0]
        stage3, stage4 = self.model(torch.cat([pairs[:, :3], pairs[:, 3:]]))
        maps = torch.cat([stage3, F.interpolate(stage4, size=stage3.shape[-2:], mode="nearest")], dim=1)
        return torch.cat([maps[:n], maps[n:]], dim=1)


class FrozenTrunkEncoder(nn.Module):
    """The interface of dyt_regnet.DyTRegNetXEncoder: pairs (N, 6, S, S), frame t then frame t - 1, to 2 * width
    channels on the 1/16 grid. Only the head is trained; the state dict holds the head alone."""

    def __init__(self, width: int, trunk: str, weights: Path, hidden: int = 0):
        super().__init__()
        if trunk not in TRUNKS:
            raise ValueError(f"trunk is one of {TRUNKS}, not {trunk!r}")
        self.width = width
        self.trunk = {"dinov3_vitb16": lambda: DINOv3Trunk(weights), "vjepa21_vitb": VJEPA21Trunk,
                      "imagenet_regnetx": ImageNetRegNetXTrunk}[trunk]()
        self.trunk.requires_grad_(False).eval()
        layers, channels = [], self.trunk.channels
        for _ in range(hidden):
            layers += [nn.Conv2d(channels, 512, 3, padding=1), nn.GELU()]
            channels = 512
        self.head = nn.Sequential(*layers, nn.Conv2d(channels, 2 * width, 1))
        for module in self.head:
            if isinstance(module, nn.Conv2d):
                nn.init.zeros_(module.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.trunk.eval()
        return self

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.trunk(pairs)
        return self.head(features.contiguous(memory_format=torch.channels_last))

    def decay_parameters(self) -> list[nn.Parameter]:
        return [m.weight for m in self.head if isinstance(m, nn.Conv2d)]

    def state_dict(self, *args, **kwargs):
        return {k: v for k, v in super().state_dict(*args, **kwargs).items() if not k.startswith("trunk.")}

    def load_state_dict(self, state_dict, strict: bool = True, **kwargs):
        if strict and set(state_dict) != set(self.state_dict()):
            raise RuntimeError(f"the checkpoint holds {sorted(state_dict)[:4]}, the head {sorted(self.state_dict())[:4]}")
        return super().load_state_dict(state_dict, strict=False, **kwargs)
