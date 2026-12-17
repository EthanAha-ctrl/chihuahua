"""Diagnostics of a pretraining run on its held-out clips: what the numbers of the loss do not show.

    CUDA_LAUNCH_BLOCKING=0 python diagnose.py --run <run directory> --data <data root> [--gpu 0] [--batches 4]

Reads <run directory>/checkpoint.pt, draws the held-out clips the training evaluates on, and writes
<run directory>/diagnostics/<dataset>.json and <dataset>.png. Per dataset:

gate        The forgetting gate s = sigmoid(a) of the FiLM-form recurrence, gamma = (gamma_max * s)^(dt / 16.7 ms):
            its histogram over clips, steps, positions and channels; its mean per channel and the memory time
            -dt / ln(gamma) that the mean stands for; how its variance divides between channels, clips, steps and
            positions (a gate that is a constant per channel reads as 'channel' near 1); its map over the grid; and
            its correlation with the change of the input feature g between consecutive steps.
spectrum    Eigenvalues of the covariance of the doubly centred state, the effective rank exp(entropy), and the
            standard deviation of every channel.
change      E|z(t+k) - z(t)|^2 over 2 Var(z) per horizon k, for the state z and for the feature g: 0 when the state does
            not move over the horizon, 1 when the two are independent. A state that barely moves makes the prediction
            term easy to satisfy without content.
flow        The flow-matching error per horizon k and per quarter of tau.
gradient    Norm of the gradient of every weighted term of the loss with respect to the state, global and local
            views: the share each term has in what the encoder is asked to change.
supply      After Sun et al. (arXiv 2611.21596): for the input H of the head (the output of the trunk), the feature g and
            the state z, the share of the uncentred energy that is variation between samples (positions of all
            clips and steps), the effective rank of that variation, how its variance divides between channels,
            clips, steps and positions, and the distance between the pooled outputs of two clips. Shows whether
            the differences between clips are absent from the trunk or removed by the head.
dyt         For a DyT encoder, per block: alpha, the mean of |alpha x|, and the share of activations with
            |alpha x| > 2 (tanh above 0.96, saturated).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dyt_regnet import DyT
from pretrain import EVAL_BATCH, EVAL_UNROLL, EVAL_VIEWS, build, make_views
from pretrain_loss import DT0, LossConfig, integrate, residual, total_loss

WEIGHTS = {"flow": lambda c: 1.0, "svreg": lambda c: c.lam, "slow": lambda c: c.beta, "dense": lambda c: c.mu,
           "pooled": lambda c: c.nu}


def variance_shares(s: torch.Tensor) -> dict[str, float]:
    """s: (N, T, H, W, D). Shares of the variance of s between channels, and within a channel between clips,
    between steps of a clip, and between positions of a frame."""
    total = s.var().item()
    per_channel = s.mean(dim=(0, 1, 2, 3), keepdim=True)
    per_clip = s.mean(dim=(1, 2, 3), keepdim=True)
    per_step = s.mean(dim=(2, 3), keepdim=True)
    parts = {"channel": per_channel.var(unbiased=False).item() * 1.0,
             "clip": (per_clip - per_channel).pow(2).mean().item(),
             "step": (per_step - per_clip).pow(2).mean().item(),
             "position": (s - per_step).pow(2).mean().item()}
    return {name: value / total for name, value in parts.items()}


def between_clips(z: torch.Tensor) -> dict[str, float]:
    """z: (N, T, H, W, D). The pooled state of a clip is its mean over steps and positions. Reports the mean distance
    between the pooled states of two clips over the norm of a pooled state (0 when every clip gives the same output),
    and the mean cosine between the pooled states of two clips after the mean over the clips is removed from none."""
    pooled = z.mean(dim=(1, 2, 3))
    n = pooled.shape[0]
    distance = torch.cdist(pooled, pooled)
    off = ~torch.eye(n, dtype=torch.bool)
    cosine = torch.nn.functional.cosine_similarity(pooled.unsqueeze(1), pooled.unsqueeze(0), dim=-1)
    return {"distance_over_norm": (distance[off].mean() / pooled.norm(dim=1).mean()).item(),
            "cosine_mean": cosine[off].mean().item(), "cosine_min": cosine[off].min().item(),
            "norm_of_mean_over_mean_norm": (pooled.mean(dim=0).norm() / pooled.norm(dim=1).mean()).item()}


def sample_variation(x: torch.Tensor) -> dict:
    """x: (N, T, H, W, D). f = tr(Sigma) / (D e) of Sun et al., the share of the uncentred energy of x that is
    variation between samples, the effective rank of the covariance over samples, and the shares of variance_shares
    and distances of between_clips."""
    rows = x.flatten(0, 3).double()
    centred = rows - rows.mean(dim=0)
    eigenvalues = torch.linalg.eigvalsh(centred.T @ centred / rows.shape[0]).clamp(min=0)
    p = eigenvalues / eigenvalues.sum()
    return {"energy_fraction": (centred.pow(2).sum() / rows.pow(2).sum()).item(),
            "effective_rank": torch.exp(-(p * torch.log(p + 1e-12)).sum()).item(), "width": x.shape[-1],
            "variance_shares": variance_shares(x), "between_clip_distance": between_clips(x)}


def flow_by_horizon(z, dt, field, cfg, generator) -> dict[int, list[float]]:
    """Error of the velocity field per horizon k (frames) and per quarter of tau, over the sequences whose k * dt
    lies inside the horizon bound."""
    steps, out = z.shape[1], {}
    for k in range(1, steps - cfg.burn_in):
        rows = (k * dt <= cfg.max_horizon + 1e-6).nonzero().flatten()
        if rows.numel() == 0:
            break
        condition, target = z[rows, cfg.burn_in:steps - k], z[rows, cfg.burn_in + k:]
        eps = torch.randn(target.shape, device=z.device, generator=generator)
        tau = torch.rand(target.shape[:-1], device=z.device, generator=generator)
        x_tau = (1.0 - tau.unsqueeze(-1)) * eps + tau.unsqueeze(-1) * target
        horizon = (k * dt[rows] / DT0).view(-1, 1, 1, 1).expand_as(tau)
        error = (field(x_tau, condition, horizon, tau) - (target - eps)).pow(2).mean(dim=-1)
        quarter = (tau * 4).long().clamp(max=3)
        out[k] = [error[quarter == q].mean().item() for q in range(4)]
    return out


def change(x: torch.Tensor, burn_in: int) -> list[float]:
    """E|x(t+k) - x(t)|^2 / (2 tr Var(x)) for k = 1 .. 6, x: (N, T, H, W, D), the variance that of the residual."""
    x = x[:, burn_in:]
    scale = 2.0 * residual(x).flatten(0, 3).var(dim=0).sum()
    return [((x[:, k:] - x[:, :-k]).pow(2).sum(dim=-1).mean() / scale).item() for k in range(1, min(7, x.shape[1]))]


def heads(encoder, view: torch.Tensor, chunk: int = 32) -> torch.Tensor:
    """The output of the encoder for every step of view (N, F, 3, S, S), computed `chunk` frame pairs at a time."""
    pairs = torch.cat([view[:, 1:], view[:, :-1]], dim=2).flatten(0, 1)
    out = []
    for part in pairs.split(chunk):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(encoder(part.contiguous(memory_format=torch.channels_last)).float())
    return torch.cat(out)


def diagnose(encoder, field, batches, cfg: LossConfig, device) -> tuple[dict, dict]:
    generator = torch.Generator(device=device).manual_seed(1234)
    dyt = {name: [] for name, module in encoder.named_modules() if isinstance(module, DyT)}
    hooks = []
    for name, module in encoder.named_modules():
        if isinstance(module, DyT):
            def hook(m, inputs, _output, name=name):
                y = (m.alpha.detach() * inputs[0].detach().float()).abs()
                dyt[name].append((y.mean().item(), (y > 2.0).float().mean().item()))
            hooks.append(module.register_forward_hook(hook))

    gates, states, features, trunks, gradient, flow = [], [], [], [], {}, {}
    capture = []  # inputs of the head while the global view passes
    hooks.append(encoder.head.register_forward_hook(lambda m, inputs, _output: capture.append(inputs[0].float().cpu())))
    for clips, dt in batches:
        clips, dt = clips.to(device), dt.to(device)
        view_global, view_local, cells = make_views(clips, EVAL_VIEWS, generator)
        with torch.no_grad():
            head = heads(encoder, view_global)
            h = torch.cat(capture).permute(0, 2, 3, 1)
            trunks.append(h.reshape(clips.shape[0], -1, *h.shape[1:]))
            z, gamma = integrate(head, view_global.shape[1] - 1, dt, cfg.gamma_max)
            g = head.float().permute(0, 2, 3, 1).reshape(z.shape[0], z.shape[1], *z.shape[2:4], -1)[..., :z.shape[-1]]
            s = gamma.pow((DT0 / dt).view(-1, 1, 1, 1, 1)) / cfg.gamma_max  # sigmoid(a)
            z_local, _ = integrate(heads(encoder, view_local, 128), view_local.shape[1] - 1,
                                   dt.repeat_interleave(EVAL_VIEWS), cfg.gamma_max)
            for k, errors in flow_by_horizon(z, dt, field, cfg, generator).items():
                flow.setdefault(k, []).append(errors)
        capture.clear()
        gates.append(s.cpu()); states.append(z.cpu()); features.append(g.cpu())
        del head, view_global, view_local
        z_leaf, local_leaf = z.clone().requires_grad_(), z_local.clone().requires_grad_()
        terms = total_loss(z_leaf, local_leaf, dt, cells, EVAL_VIEWS, field, cfg, generator)
        for name, weight in WEIGHTS.items():
            grads = torch.autograd.grad(weight(cfg) * terms[name], [z_leaf, local_leaf], retain_graph=True,
                                        allow_unused=True)
            for view, grad in zip(("global", "local"), grads):
                gradient.setdefault(f"{name}/{view}", []).append(0.0 if grad is None else grad.norm().item())
    for h in hooks:
        h.remove()

    s, z, g = torch.cat(gates), torch.cat(states), torch.cat(features)
    width = z.shape[-1]
    channel_gate = s.mean(dim=(0, 1, 2, 3))
    moved = (g[:, 1:] - g[:, :-1]).pow(2).mean(dim=-1).flatten()
    opening = (1.0 - s[:, 1:]).mean(dim=-1).flatten()
    r = residual(z[:, cfg.burn_in:]).flatten(0, 3)
    eigenvalues = torch.linalg.eigvalsh(torch.cov(r.T.double())).flip(0).clamp(min=0).float()
    p = eigenvalues / eigenvalues.sum()
    slow = width // cfg.slow_fraction
    report = {
        "gate": {"mean": s.mean().item(), "quantiles": torch.quantile(s.flatten()[::97], torch.tensor(
                     [0.01, 0.1, 0.5, 0.9, 0.99])).tolist(),
                 "above_0.9": (s > 0.9).float().mean().item(), "below_0.1": (s < 0.1).float().mean().item(),
                 "variance_shares": variance_shares(s),
                 "mean_fast_channels": channel_gate[:-slow].mean().item(),
                 "mean_slow_channels": channel_gate[-slow:].mean().item(),
                 "memory_ms_channel_quantiles": torch.quantile(
                     -1000.0 * DT0 / torch.log(cfg.gamma_max * channel_gate), torch.tensor([0.1, 0.5, 0.9])).tolist(),
                 "correlation_opening_with_change_of_g": torch.corrcoef(torch.stack([opening, moved]))[0, 1].item()},
        "spectrum": {"effective_rank": torch.exp(-(p * torch.log(p + 1e-12)).sum()).item(), "width": width,
                     "top_eigenvalue_share": p[0].item(), "eigenvalues_above_1_percent": (p > 0.01).sum().item(),
                     "channel_std_quantiles": torch.quantile(r.std(dim=0), torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0])).tolist()},
        "state_variance_shares": variance_shares(z[:, cfg.burn_in:]),
        "between_clip_distance": between_clips(z[:, cfg.burn_in:]),
        "supply": {"trunk_h": sample_variation(torch.cat(trunks)[:, cfg.burn_in:]),
                   "feature_g": sample_variation(g[:, cfg.burn_in:]), "state_z": sample_variation(z[:, cfg.burn_in:])},
        "change": {"state_z": change(z, cfg.burn_in), "feature_g": change(g, cfg.burn_in)},
        "flow": {k: [sum(col) / len(col) for col in zip(*rows)] for k, rows in flow.items()},
        "gradient": {name: sum(v) / len(v) for name, v in gradient.items()},
        "dyt": {name: {"alpha": dict(encoder.named_modules())[name].alpha.item(),
                       "mean_abs": sum(a for a, _ in v) / len(v), "saturated": sum(b for _, b in v) / len(v)}
                for name, v in dyt.items()},
    }
    arrays = {"gate_histogram": torch.histc(s.flatten(), bins=50, min=0.0, max=1.0) / s.numel(),
              "channel_gate": channel_gate, "gate_map": s.mean(dim=(0, 1, 4)), "gate_by_step": s.mean(dim=(0, 2, 3, 4)),
              "eigenvalues": eigenvalues, "channel_std": r.std(dim=0)}
    return report, arrays


def plot(report: dict, arrays: dict, title: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 3, figsize=(16, 13))
    ax[0, 0].bar(torch.linspace(0.01, 0.99, 50), arrays["gate_histogram"], width=0.02)
    ax[0, 0].set(title="gate s = sigmoid(a): histogram", xlabel="s (1 keeps the state)")
    ax[0, 1].plot(arrays["channel_gate"], ".", ms=3)
    ax[0, 1].axvline(len(arrays["channel_gate"]) * (1 - 1 / LossConfig.slow_fraction), color="gray", ls="--")
    ax[0, 1].set(title="mean gate per channel (right of the line: slow channels)", xlabel="channel", ylim=(0, 1))
    image = ax[0, 2].imshow(arrays["gate_map"], vmin=0, vmax=1)
    fig.colorbar(image, ax=ax[0, 2]); ax[0, 2].set(title="mean gate over the grid")
    shares = report["gate"]["variance_shares"]
    ax[1, 0].bar(list(shares), list(shares.values())); ax[1, 0].set(title="where the variance of the gate lies", ylim=(0, 1))
    ax[1, 1].semilogy(arrays["eigenvalues"].clamp(min=1e-8))
    ax[1, 1].set(title=f"spectrum of the state, effective rank {report['spectrum']['effective_rank']:.0f} of "
                       f"{report['spectrum']['width']}", xlabel="component")
    ax[1, 2].plot(sorted(arrays["channel_std"].tolist()), ".", ms=3)
    ax[1, 2].axhline(1.0, color="gray", ls="--"); ax[1, 2].set(title="standard deviation per channel, sorted")
    horizons = range(1, len(report["change"]["state_z"]) + 1)
    ax[2, 0].plot(horizons, report["change"]["state_z"], "o-", label="state z")
    ax[2, 0].plot(horizons, report["change"]["feature_g"], "s-", label="feature g")
    ax[2, 0].set(title="change over k steps / 2 Var (1: independent)", xlabel="k", ylim=(0, None)); ax[2, 0].legend()
    for k, errors in report["flow"].items():
        ax[2, 1].plot([0.125, 0.375, 0.625, 0.875], errors, "o-", label=f"k = {k}")
    ax[2, 1].set(title="flow-matching error by tau and horizon", xlabel="tau"); ax[2, 1].legend()
    names = list(report["gradient"])
    ax[2, 2].barh(names, [report["gradient"][n] for n in names])
    ax[2, 2].set(title="gradient norm of each weighted term at the state")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batches", type=int, default=4, help=f"held-out batches of {EVAL_BATCH} clips per dataset")
    args = parser.parse_args()
    from pretrain_data import ClipStream

    device = torch.device(f"cuda:{args.gpu}")
    run = Path(args.run)
    saved = torch.load(run / "checkpoint.pt", map_location=device)
    settings = argparse.Namespace(**{"beta2": 0.95, "attention": 0, "attention_fp32": False, "datasets": None, "trunk": "regnet", "trunk_head": 0, "stage4_width": 912, "predictor_width": 0, **saved["args"]})
    encoder, field, _ = build(settings, device)
    encoder.load_state_dict(saved["encoder"]); field.load_state_dict(saved["field"])
    encoder.eval()
    out = run / "diagnostics"
    out.mkdir(exist_ok=True)
    stream = ClipStream(Path(args.data), "eval", EVAL_UNROLL + 1, device.index, 1000, shuffle=True,
                        names=settings.datasets)
    for reader in stream.readers:
        batches = []
        for _ in range(args.batches):
            clips, intervals = zip(*(reader.next() for _ in range(EVAL_BATCH)))
            batches.append((torch.stack(clips), torch.tensor(intervals)))
        report, arrays = diagnose(encoder, field, batches, LossConfig(gamma_max=saved["args"].get("gamma_max", LossConfig.gamma_max)),
                                  device)
        (out / f"{reader.name}.json").write_text(json.dumps(report, indent=1))
        plot(report, {k: v.cpu() for k, v in arrays.items()}, f"{run.name}, step {saved['step']}, {reader.name}",
             out / f"{reader.name}.png")
        print(f"{reader.name}: {json.dumps(report, indent=1)}", flush=True)


if __name__ == "__main__":
    main()
