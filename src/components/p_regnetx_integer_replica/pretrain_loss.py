"""Latent state and loss of the pretraining of README.md: Slow SVReg on video with a flow-matching predictor and
cross-view consistency.

Shapes. A clip is F consecutive frames; step t = 1 .. T, T = F - 1, reads frames t and t - 1. A view is the tensor of
its latents z of shape (N, T, H, W, D): the global view has N = B clips on a 24 x 24 grid, the local views
N = B * V crops on a 12 x 12 grid, crop n belonging to clip n // V.

    gamma(t) = (gamma_max * sigmoid(a(t))) ** (dt / DT0)       dt: frame interval of the clip
    z(t)     = gamma(t) * z(t-1) + (1 - gamma(t)) * g(t)       z(0) = 0

    x_tau    = (1 - tau) * eps + tau * z(t+k)                  eps ~ N(0, I), tau ~ U(0, 1)
    v        = MLP(x_tau, z(t), k * dt, tau)                   one hidden layer, per token
    flow     = mean (v - (z(t+k) - eps))^2

    loss = flow + lam * svreg + beta * slow + mu * dense + nu * pooled

    dense, pooled: the state of a local view against that of the global view at the same place, and the mean of a
    local view against the mean of the global view. Symmetric by default: a squared difference, with the gradient on
    both sides. Directed (LossConfig.directed): the local side goes through a predictor and the global side carries
    no gradient, so that the narrow view regresses what the wide view holds and the wide view is not drawn towards
    what the narrow view can see.

svreg and slow use the doubly centred residual of z: the mean over the clips at each position and step is removed,
then the mean over the positions of each frame. The first `burn_in` steps only update the state and enter no term.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

DT0 = 1.0 / 60.0  # the frame interval the gate is defined at, seconds


@dataclass
class LossConfig:
    gamma_max: float = 0.9
    burn_in: int = 2
    max_horizon: float = 0.100  # seconds, upper bound of k * dt
    directions: int = 256
    lam: float = 10.0
    beta: float = 0.1
    mu: float = 1.0
    nu: float = 1.0
    spectral: float = 0.0  # weight of the hinge along the principal axes; 0 in the reference loss
    globalvar: float = 0.0  # weight of the variance hinge on the pooled state of a clip; 0 in the reference loss
    single_centring: bool = False  # SVReg on the residual without the second centring; False in the reference loss
    slow_fraction: int = 8  # the last 1 / slow_fraction of the channels form the slow channel
    embedding: int = 32
    directed: bool = False  # cross-view terms as a regression of the global view from the local one; see above


def integrate(head: torch.Tensor, steps: int, dt: torch.Tensor, gamma_max: float) -> tuple[torch.Tensor, torch.Tensor]:
    """head: (N * T, 2D, H, W), the output of the encoder for the T steps of N sequences, sequence-major. dt: (N,),
    seconds. Returns z and gamma, both (N, T, H, W, D)."""
    head = head.float().permute(0, 2, 3, 1)
    head = head.reshape(-1, steps, *head.shape[1:])
    g, a = head.chunk(2, dim=-1)
    gamma = (gamma_max * torch.sigmoid(a)).pow((dt / DT0).view(-1, 1, 1, 1, 1))
    z = torch.zeros_like(g[:, 0])
    states = []
    for t in range(steps):
        z = gamma[:, t] * z + (1.0 - gamma[:, t]) * g[:, t]
        states.append(z)
    return torch.stack(states, dim=1), gamma


def sinusoid(x: torch.Tensor, dim: int, max_period: float) -> torch.Tensor:
    """x: (...,) -> (..., dim), sines and cosines at dim / 2 geometrically spaced frequencies."""
    half = dim // 2
    frequencies = torch.exp(-math.log(max_period) * torch.arange(half, device=x.device) / half)
    angles = x.unsqueeze(-1) * frequencies
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class VelocityField(nn.Module):
    """v(x_tau, z(t), horizon, tau): one hidden layer of the width of the latent, applied to every token."""

    def __init__(self, width: int, embedding: int, hidden: int | None = None):
        """hidden: the width of the hidden layer; that of the latent when None."""
        super().__init__()
        hidden = width if hidden is None else hidden
        self.embedding = embedding
        self.net = nn.Sequential(nn.Linear(2 * width + 2 * embedding, hidden), nn.SiLU(), nn.Linear(hidden, width))

    def forward(self, x_tau: torch.Tensor, condition: torch.Tensor, horizon: torch.Tensor, tau: torch.Tensor):
        """x_tau, condition: (..., D). horizon: (...,), in units of DT0. tau: (...,), in [0, 1]."""
        features = [x_tau, condition, sinusoid(horizon, self.embedding, 100.0), sinusoid(tau * 100.0, self.embedding, 100.0)]
        return self.net(torch.cat(features, dim=-1))


def flow_matching(z: torch.Tensor, dt: torch.Tensor, field: VelocityField, cfg: LossConfig,
                  generator: torch.Generator) -> torch.Tensor:
    """One horizon k per sequence, uniform on 1 .. floor(max_horizon / dt); every step t >= burn_in with t + k inside
    the window gives one pair. The target is not detached."""
    n, steps = z.shape[:2]
    device = z.device
    k_max = torch.clamp((cfg.max_horizon / dt + 1e-6).floor().long(), min=1)
    k_max = torch.minimum(k_max, torch.full_like(k_max, steps - 1 - cfg.burn_in))
    k = 1 + (torch.rand(n, device=device, generator=generator) * k_max).floor().long()
    start = torch.arange(cfg.burn_in, steps, device=device)
    target_index = start.unsqueeze(0) + k.unsqueeze(1)  # (N, S)
    valid = target_index < steps
    target_index = target_index.clamp(max=steps - 1)
    condition = z[:, cfg.burn_in:]
    target = torch.gather(z, 1, target_index.view(n, -1, 1, 1, 1).expand(-1, -1, *z.shape[2:]))
    eps = torch.randn(target.shape, device=device, generator=generator)
    tau = torch.rand(target.shape[:-1], device=device, generator=generator)
    x_tau = (1.0 - tau.unsqueeze(-1)) * eps + tau.unsqueeze(-1) * target
    horizon = (k.float() * dt / DT0).view(n, 1, 1, 1).expand_as(tau)
    error = (field(x_tau, condition, horizon, tau) - (target - eps)).pow(2).mean(dim=(-1, -2, -3))  # (N, S)
    if not valid.any():
        raise RuntimeError("no prediction pair lies inside the window")
    return (error * valid).sum() / valid.sum()


def residual(z: torch.Tensor, double: bool = True) -> torch.Tensor:
    """Doubly centred z: minus the mean over the sequences at each step and position, then minus the mean over the
    positions of each frame. With double False the second centring is left out, and the mean of a frame stays in."""
    r = z - z.mean(dim=0, keepdim=True)
    return r - r.mean(dim=(2, 3), keepdim=True) if double else r


def svreg(r: torch.Tensor, directions: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """r: (M, D) residuals. Squared hinge on the standard deviation of r along random unit directions, target 1.
    Returns the loss and the smallest of the standard deviations."""
    u = F.normalize(torch.randn(directions, r.shape[1], device=r.device, generator=generator), dim=1)
    std = (r @ u.T).var(dim=0).add(1e-8).sqrt()
    return F.relu(1.0 - std).pow(2).mean(), std.min()


def spectral(r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """r: (M, D) residuals. Squared hinge, target 1, on the standard deviation of r along the principal axes of its
    covariance. A random direction in D dimensions sees about tr(Cov) / D whatever the spectrum, so svreg bounds the
    mean variance and leaves the rank free; the principal axes are the directions it does not reach. The axes are
    held fixed in the gradient. Returns the loss and the effective rank exp(entropy of the normalized spectrum)."""
    cov = torch.cov(r.T.double())
    eigenvalues, axes = torch.linalg.eigh(cov.detach())
    std = (axes * (cov @ axes)).sum(dim=0).clamp(min=0).add(1e-8).sqrt()
    p = eigenvalues.clamp(min=0) / eigenvalues.clamp(min=0).sum()
    rank = torch.exp(-(p * torch.log(p + 1e-12)).sum())
    return F.relu(1.0 - std).pow(2).mean().float(), rank.float()


def spread(pooled: torch.Tensor, bank: torch.Tensor | None) -> torch.Tensor:
    """pooled: (B, D), the pooled states of the clips of the batch; bank: (K, D), those of earlier clips, no gradient.
    Squared hinge, target 1, on the standard deviation of the pooled states along the principal axes of the
    covariance of batch and bank together. The mean and the axes come from batch and bank; the deviation along an
    axis is that of the B clips of the batch alone, so that the gradient is not divided by the size of the bank."""
    reference = pooled.detach() if bank is None else torch.cat([pooled.detach(), bank])
    centre = reference.mean(dim=0, keepdim=True)
    _, axes = torch.linalg.eigh(torch.cov(reference.T.double()))
    std = ((pooled - centre).double() @ axes).pow(2).mean(dim=0).add(1e-8).sqrt()
    return F.relu(1.0 - std).pow(2).mean().float()


def slowness(z: torch.Tensor, r: torch.Tensor, channels: int) -> torch.Tensor:
    """E |b(t+1) - b(t)|^2 / (2 tr Var(b)), b the last `channels` channels; the variance is that of the residual r.
    z: (N, T', H, W, D) after burn-in. r: (M, D)."""
    b = z[..., -channels:]
    step = (b[:, 1:] - b[:, :-1]).pow(2).sum(dim=-1).mean()
    return step / (2.0 * r[:, -channels:].var(dim=0).sum() + 1e-8)


class CrossViewPredictor(nn.Module):
    """The predictors of the directed cross-view terms, one hidden layer of the width of the latent each: `dense`
    per token, from the state of a local view pooled 2 x 2 to the state of the global view in the same cell;
    `pooled` from the mean of a local view to the mean of the global view. Used in training only."""

    def __init__(self, width: int, hidden: int | None = None):
        """hidden: the width of the hidden layers; that of the latent when None."""
        super().__init__()
        hidden = width if hidden is None else hidden
        self.dense = nn.Sequential(nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, width))
        self.pooled = nn.Sequential(nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, width))


def cross_view(z_global: torch.Tensor, z_local: torch.Tensor, cells: torch.Tensor, views: int,
               predictor: CrossViewPredictor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """z_global: (B, T', 24, 24, D). z_local: (B * V, T', 12, 12, D). cells: (B * V, 2), the row and column in the
    global grid of the top-left cell of each crop. Returns the dense and the pooled consistency. With a predictor
    the terms are directed: the local side passes through it and the global side is detached."""
    n, steps, side = z_local.shape[:3]
    half = side // 2
    pooled = z_local.reshape(n, steps, half, 2, half, 2, -1).mean(dim=(3, 5))
    clip = torch.arange(n, device=z_local.device) // views
    offsets = torch.arange(half, device=z_local.device)
    rows = (cells[:, 0:1] + offsets).view(n, 1, half, 1)
    cols = (cells[:, 1:2] + offsets).view(n, 1, 1, half)
    region = z_global[clip.view(n, 1, 1, 1), torch.arange(steps, device=z_local.device).view(1, steps, 1, 1), rows, cols]
    whole = z_global.mean(dim=(2, 3))[clip]
    mean = z_local.mean(dim=(2, 3))
    if predictor is not None:
        pooled, mean = predictor.dense(pooled), predictor.pooled(mean)
        region, whole = region.detach(), whole.detach()
    return (pooled - region).pow(2).mean(), (mean - whole).pow(2).mean()


def total_loss(z_global: torch.Tensor, z_local: torch.Tensor, dt: torch.Tensor, cells: torch.Tensor, views: int,
               field: VelocityField, cfg: LossConfig, generator: torch.Generator,
               bank: torch.Tensor | None = None, predictor: CrossViewPredictor | None = None) -> dict[str, torch.Tensor]:
    """dt: (B,), the frame interval of each clip in seconds. Returns every term and their weighted sum under 'loss'.

    The double centring takes the mean of every frame out of SVReg, and the pooled cross-view term is zero when that
    mean is the same for every clip: a constant pooled state costs nothing. 'globalvar' is the hinge of spectral() on
    the pooled states of the clips (spread()); bank, (K, D), holds pooled states of earlier steps without gradient.
    'clip_share' is the share of the variance of the state, per channel, that lies between the pooled states of clips. 'pooled_state', (B, D), is what the caller appends to the bank; it is not a scalar."""
    if cfg.directed != (predictor is not None):
        raise ValueError("the directed cross-view terms and the predictor go together: "
                         f"directed is {cfg.directed}, predictor is {'given' if predictor is not None else 'missing'}")
    if z_global.shape[0] < 2:
        raise ValueError("the mean over the clips needs at least 2 clips in a batch")
    width = z_global.shape[-1]
    dt_local = dt.repeat_interleave(views)
    tokens_global = z_global.shape[2] * z_global.shape[3] * z_global.shape[0]
    tokens_local = z_local.shape[2] * z_local.shape[3] * z_local.shape[0]
    share = tokens_global / (tokens_global + tokens_local)

    def mix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return share * a + (1.0 - share) * b

    flow = mix(flow_matching(z_global, dt, field, cfg, generator), flow_matching(z_local, dt_local, field, cfg, generator))
    kept_global, kept_local = z_global[:, cfg.burn_in:], z_local[:, cfg.burn_in:]
    double = not cfg.single_centring
    r_global = residual(kept_global, double).reshape(-1, width)
    r_local = residual(kept_local, double).reshape(-1, width)
    sv_global, min_global = svreg(r_global, cfg.directions, generator)
    sv_local, min_local = svreg(r_local, cfg.directions, generator)
    slow_channels = width // cfg.slow_fraction
    slow = mix(slowness(kept_global, r_global, slow_channels), slowness(kept_local, r_local, slow_channels))
    dense, pooled = cross_view(kept_global, kept_local, cells, views, predictor)
    sv = mix(sv_global, sv_local)
    sp_global, rank_global = spectral(r_global)
    sp_local, rank_local = spectral(r_local)
    sp = mix(sp_global, sp_local)
    pooled_state = kept_global.mean(dim=(1, 2, 3))
    gv = spread(pooled_state, bank)
    clip_share = pooled_state.var(dim=0).sum() / kept_global.flatten(0, 3).var(dim=0).sum()
    loss = (flow + cfg.lam * sv + cfg.beta * slow + cfg.mu * dense + cfg.nu * pooled + cfg.spectral * sp
            + cfg.globalvar * gv)
    return {"loss": loss, "flow": flow, "svreg": sv, "slow": slow, "dense": dense, "pooled": pooled,
            "spectral": sp.detach() if cfg.spectral == 0 else sp, "rank": rank_global.detach(),
            "rank_local": rank_local.detach(), "globalvar": gv.detach() if cfg.globalvar == 0 else gv,
            "clip_share": clip_share.detach(), "pooled_state": pooled_state.detach(),
            "std_min": torch.minimum(min_global, min_local).detach(),
            "std_residual": r_global.std(dim=0).mean().detach(), "std_raw": kept_global.std().detach()}
