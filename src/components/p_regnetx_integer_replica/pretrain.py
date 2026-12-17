"""Pretraining of the modified RegNetX-1.6GF encoder with the loss of README.md, one job on one GPU.

    CUDA_LAUNCH_BLOCKING=0 python pretrain.py --bench                                   memory and throughput of one step, synthetic clips
    CUDA_LAUNCH_BLOCKING=0 python pretrain.py --data <root> --out <dir> --steps 2000    training, with the loss on held-out videos

CUDA_LAUNCH_BLOCKING=1 in the environment makes every kernel launch synchronous and a step 2.2 times slower
(measured on an RTX 5070 Ti); the command line sets it to 0, and the script prints a warning when it finds 1.

A clip of F = unroll + 1 frames at 768 x 768 gives two kinds of view, each run through the full recurrence:

    global   the frame resized to 384 x 384, a 24 x 24 grid
    local    V crops of 192 x 192 from the 768 x 768 frame, a 12 x 12 grid each; the corner of a crop is a multiple
             of 32 pixels, so that a 2 x 2 block of its grid coincides with one cell of the global grid. A crop keeps
             its place over the frames of the clip.

The encoder runs in bfloat16; the recurrence and the loss in float32. Progress goes to <out>/log.jsonl, one JSON
object per logged step with every term of the loss, and to the standard output.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from dyt_regnet import DyTAttentionBlock, DyTRegNetXEncoder
from nf_regnet import NFRegNetXEncoder
from pretrain_loss import CrossViewPredictor, LossConfig, VelocityField, integrate, total_loss

FRAME_SIDE = 768
GLOBAL_SIDE = 384
LOCAL_SIDE = 192
CELL = 32  # pixels of the 768 frame covered by one cell of the global grid
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
EVAL_BATCH = 6
EVAL_VIEWS = 8
EVAL_UNROLL = 10


def make_views(clips: torch.Tensor, views: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """clips: (B, F, 768, 768, 3) uint8. Returns the global view (B, F, 3, 384, 384), the local views
    (B * V, F, 3, 192, 192), both normalized, and the cells (B * V, 2): row and column in the global grid of the
    top-left cell of each crop."""
    b, f = clips.shape[:2]
    if clips.shape[2:] != (FRAME_SIDE, FRAME_SIDE, 3):
        raise ValueError(f"clips of shape {tuple(clips.shape)}, expected (B, F, {FRAME_SIDE}, {FRAME_SIDE}, 3)")
    mean = torch.tensor(MEAN, device=clips.device).view(1, 3, 1, 1) * 255.0
    std = torch.tensor(STD, device=clips.device).view(1, 3, 1, 1) * 255.0
    cells = torch.randint((FRAME_SIDE - LOCAL_SIDE) // CELL + 1, (b * views, 2), device=clips.device, generator=generator)
    crops = []
    for n, (row, col) in enumerate((cells * CELL).tolist()):
        crops.append(clips[n // views, :, row:row + LOCAL_SIDE, col:col + LOCAL_SIDE])
    local = torch.stack(crops).flatten(0, 1).permute(0, 3, 1, 2).float()
    local = ((local - mean) / std).unflatten(0, (b * views, f))
    frames = clips.flatten(0, 1).permute(0, 3, 1, 2).float()
    frames = F.interpolate(frames, size=GLOBAL_SIDE, mode="bilinear", antialias=True, align_corners=False)
    return ((frames - mean) / std).unflatten(0, (b, f)), local, cells


def augment(clips: torch.Tensor, flip: bool, jitter: float, generator: torch.Generator) -> torch.Tensor:
    """Per clip, the same for all its frames: a horizontal flip with probability 1/2, and a contrast and a
    brightness change drawn uniformly within the fraction `jitter`. clips: (B, F, H, W, 3) uint8."""
    b = clips.shape[0]
    if flip:
        mirrored = torch.rand(b, device=clips.device, generator=generator) < 0.5
        clips = torch.where(mirrored.view(b, 1, 1, 1, 1), clips.flip(3), clips)
    if jitter > 0:
        contrast = 1.0 + jitter * (2.0 * torch.rand(b, 1, 1, 1, 1, device=clips.device, generator=generator) - 1.0)
        brightness = 255.0 * jitter * (2.0 * torch.rand(b, 1, 1, 1, 1, device=clips.device, generator=generator) - 1.0)
        clips = ((clips.float() - 127.5) * contrast + 127.5 + brightness).clamp_(0.0, 255.0).to(torch.uint8)
    return clips


def encode(encoder: torch.nn.Module, view: torch.Tensor, dt: torch.Tensor, gamma_max: float):
    """view: (N, F, 3, S, S). Step t reads frame t, then frame t - 1, along the channels. Returns z and gamma,
    (N, F - 1, S/16, S/16, D)."""
    pairs = torch.cat([view[:, 1:], view[:, :-1]], dim=2).flatten(0, 1).contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        head = encoder(pairs)
    return integrate(head, view.shape[1] - 1, dt, gamma_max)


def step_loss(encoder, field, clips, dt, views, cfg: LossConfig, generator, bank=None, predictor=None) -> dict[str, torch.Tensor]:
    view_global, view_local, cells = make_views(clips, views, generator)
    z_global, gamma = encode(encoder, view_global, dt, cfg.gamma_max)
    z_local, _ = encode(encoder, view_local, dt.repeat_interleave(views), cfg.gamma_max)
    terms = total_loss(z_global, z_local, dt, cells, views, field, cfg, generator, bank, predictor)
    relative = gamma.detach() / cfg.gamma_max ** (dt / (1.0 / 60.0)).view(-1, 1, 1, 1, 1)
    terms["gate_mean"] = relative.mean()
    terms["gate_saturated"] = (relative > 0.9).float().mean()
    return terms


def build(args, device):
    if args.trunk != "regnet":
        from frozen_trunk import FrozenTrunkEncoder
        encoder = FrozenTrunkEncoder(args.width, args.trunk, Path(args.trunk_weights), args.trunk_head).to(device)
    elif args.norm == "nf":
        encoder = NFRegNetXEncoder(args.width)
    else:
        DyTAttentionBlock.fused = not args.attention_fp32
        encoder = DyTRegNetXEncoder(args.width, placement=args.norm.removeprefix("dyt_"), attention=args.attention,
                                    stage4=args.stage4_width)
    if args.trunk == "regnet":  # the tubelet convolution of V-JEPA 2.1 has five dimensions and keeps its layout
        encoder = encoder.to(device).to(memory_format=torch.channels_last)
    field = VelocityField(args.width, LossConfig.embedding, args.predictor_width or None).to(device)
    decay = encoder.decay_parameters()
    decay_ids = {id(p) for p in decay}
    rest = [p for p in encoder.parameters() if id(p) not in decay_ids and p.requires_grad] + list(field.parameters())
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                                   {"params": rest, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, args.beta2))
    return encoder, field, optimizer


def bench(args, device) -> None:
    """Peak memory and time of one training step on synthetic clips, for each batch size until one does not fit."""
    cfg = LossConfig()
    generator = torch.Generator(device=device).manual_seed(0)
    print(f"{torch.cuda.get_device_name(device)}, {args.norm}, width {args.width}, unroll {args.unroll}, {args.views} local views")
    print("clips  peak GiB  s/step  clips/s  frames/s")
    for clips_per_batch in args.bench_batches:
        encoder, field, optimizer = build(args, device)
        torch.cuda.reset_peak_memory_stats(device)
        try:
            times = []
            for _ in range(4):
                clips = torch.randint(0, 256, (clips_per_batch, args.unroll + 1, FRAME_SIDE, FRAME_SIDE, 3),
                                      dtype=torch.uint8, device=device, generator=generator)
                dt = torch.full((clips_per_batch,), 1.0 / 60.0, device=device)
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                terms = step_loss(encoder, field, clips, dt, args.views, cfg, generator)
                optimizer.zero_grad(set_to_none=True)
                terms["loss"].backward()
                optimizer.step()
                torch.cuda.synchronize(device)
                times.append(time.perf_counter() - start)
        except torch.OutOfMemoryError:
            print(f"{clips_per_batch:5d}  out of memory")
            break
        seconds = min(times[1:])
        peak = torch.cuda.max_memory_allocated(device) / 2 ** 30
        print(f"{clips_per_batch:5d}  {peak:8.2f}  {seconds:6.3f}  {clips_per_batch / seconds:7.2f}  "
              f"{clips_per_batch * (args.unroll + 1) / seconds:8.1f}")
        del encoder, field, optimizer, terms
        torch.cuda.empty_cache()


@torch.no_grad()
def evaluate(encoder, field, held_out, cfg, device, predictor=None) -> dict[str, float]:
    """Mean of every term over the fixed held-out batches, with fixed noise, horizons and crops. The batches hold
    EVAL_BATCH clips and EVAL_VIEWS local views whatever the training uses, so that runs compare."""
    encoder.eval()
    generator = torch.Generator(device=device).manual_seed(1234)
    sums: dict[str, float] = {}
    for clips, dt in held_out:
        terms = step_loss(encoder, field, clips.to(device), dt.to(device), EVAL_VIEWS, cfg, generator, predictor=predictor)
        terms.pop("pooled_state")
        for key, value in terms.items():
            sums[key] = sums.get(key, 0.0) + value.item()
    encoder.train()
    return {key: value / len(held_out) for key, value in sums.items()}


def clip_adaptively(parameters, factor: float) -> None:
    """Adaptive gradient clipping of Brock et al., "High-performance large-scale image recognition without
    normalization" (ICML 2021): the gradient of every output unit is scaled down so that its norm is at most
    factor times the norm of the unit's weights."""
    for p in parameters:
        if p.grad is None or p.ndim < 2:
            continue
        dims = tuple(range(1, p.ndim))
        weight_norm = torch.linalg.vector_norm(p.detach(), dim=dims, keepdim=True).clamp_(min=1e-3)
        grad_norm = torch.linalg.vector_norm(p.grad, dim=dims, keepdim=True).clamp_(min=1e-6)
        p.grad.mul_((factor * weight_norm / grad_norm).clamp_(max=1.0))


class Average:
    """Exponential moving average of the parameters of a module, swapped in for an evaluation."""

    def __init__(self, modules, decay: float):
        self.parameters = [p for m in modules for p in m.parameters()]
        self.shadow = [p.detach().clone() for p in self.parameters]
        self.decay = decay

    @torch.no_grad()
    def update(self, step: int) -> None:
        decay = min(self.decay, (1.0 + step) / (10.0 + step))
        for shadow, p in zip(self.shadow, self.parameters):
            shadow.lerp_(p.detach(), 1.0 - decay)

    @torch.no_grad()
    def swap(self) -> None:
        for shadow, p in zip(self.shadow, self.parameters):
            held = p.detach().clone()
            p.copy_(shadow)
            shadow.copy_(held)


def train(args, device) -> None:
    from pretrain_data import ClipStream

    # the held-out loss always uses the reference weights, so that runs stay comparable; gamma_max and the form of the
    # cross-view terms belong to the model. The dense and pooled terms of a directed run are regression errors of
    # the predictor and do not compare with those of a symmetric run.
    cfg = LossConfig(gamma_max=args.gamma_max, directed=args.directed)
    train_cfg = replace(cfg, lam=args.lam, beta=args.beta, mu=args.mu, nu=args.nu, directions=args.directions,
                        spectral=args.spectral, globalvar=args.globalvar, single_centring=args.single_centring)
    bank = None  # pooled states of the clips of earlier steps, newest first
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    encoder, field, optimizer = build(args, device)
    predictor = None
    if args.directed:
        predictor = CrossViewPredictor(args.width, args.predictor_width or None).to(device)
        optimizer.add_param_group({"params": list(predictor.parameters()), "weight_decay": 0.0})
    trained = [m for m in (encoder, field, predictor) if m is not None]
    frames = args.unroll + 1
    train_stream = ClipStream(Path(args.data), "train", frames, device.index, args.seed, names=args.datasets)
    eval_stream = ClipStream(Path(args.data), "eval", EVAL_UNROLL + 1, device.index, 1000, shuffle=True,
                             names=args.datasets)
    print(f"train: {train_stream.describe()}\neval: {eval_stream.describe()}", flush=True)
    held_out = {}  # per dataset, the same clips for every run and every evaluation
    for reader in eval_stream.readers:
        batches = []
        for _ in range(args.eval_clips // EVAL_BATCH):
            clips, intervals = zip(*(reader.next() for _ in range(EVAL_BATCH)))
            batches.append((torch.stack(clips).cpu(), torch.tensor(intervals)))
        held_out[reader.name] = batches
    del eval_stream

    def record_evaluation(split: str, step: int) -> None:
        for name, batches in held_out.items():
            record({"split": split, "dataset": name, "step": step, **evaluate(encoder, field, batches, cfg, device, predictor)})
    average = Average(trained, args.ema) if args.ema > 0 else None
    (out / "config.json").write_text(json.dumps({"args": vars(args), "loss": asdict(cfg), "train_loss": asdict(train_cfg)}, indent=2))

    def learning_rate(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        floor = args.lr * args.min_lr
        return floor + (args.lr - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    log = (out / "log.jsonl").open("a")

    def record(entry: dict) -> None:
        log.write(json.dumps(entry) + "\n")
        log.flush()
        print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in entry.items()), flush=True)

    record_evaluation("eval", 0)
    window: dict[str, float] = {}
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step - 1)
        clips, dt = train_stream.batch(args.batch)
        clips = augment(clips, args.flip, args.jitter, generator)
        terms = step_loss(encoder, field, clips, dt, args.views, train_cfg, generator, bank, predictor)
        state = terms.pop("pooled_state")
        if args.globalvar > 0:
            bank = state if bank is None else torch.cat([state, bank])[:args.bank]
        if not torch.isfinite(terms["loss"]):
            raise RuntimeError(f"step {step}: the loss is {terms['loss'].item()}")
        optimizer.zero_grad(set_to_none=True)
        terms["loss"].backward()
        if args.agc > 0:
            clip_adaptively(encoder.parameters(), args.agc)
        norm = torch.nn.utils.clip_grad_norm_([p for m in trained for p in m.parameters()], args.clip)
        optimizer.step()
        if average is not None:
            average.update(step)
        for key, value in terms.items():
            window[key] = window.get(key, 0.0) + value.item()
        window["grad_norm"] = window.get("grad_norm", 0.0) + norm.item()
        if step % args.log_every == 0:
            elapsed = time.perf_counter() - start
            record({"split": "train", "step": step, **{k: v / args.log_every for k, v in window.items()},
                    "lr": learning_rate(step - 1), "clips_per_s": args.log_every * args.batch / elapsed,
                    "peak_gib": torch.cuda.max_memory_allocated(device) / 2 ** 30})
            window, start = {}, time.perf_counter()
        if step % args.eval_every == 0 or step == args.steps:
            record_evaluation("eval", step)
            if average is not None:
                average.swap()
                record_evaluation("eval_ema", step)
                average.swap()
            saved = {"encoder": encoder.state_dict(), "field": field.state_dict(), "step": step, "args": vars(args)}
            if predictor is not None:
                saved["predictor"] = predictor.state_dict()
            torch.save(saved, out / "checkpoint.pt")
            start = time.perf_counter()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bench", action="store_true", help="measure memory and throughput on synthetic clips")
    parser.add_argument("--bench-batches", type=int, nargs="+", default=[2, 3, 4, 6, 8, 12, 16])
    parser.add_argument("--data", help="data root written by prepare_clips.sh")
    parser.add_argument("--datasets", nargs="+", help="datasets of the data root, in this order; all of them, sorted, "
                        "when omitted")
    parser.add_argument("--out", help="directory of the log and the checkpoint")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--width", type=int, default=256, help="D, the width of the latent")
    parser.add_argument("--stage4-width", type=int, default=912,
                        help="channels of stage 4 with --norm dyt_*; 912 in RegNetX-1.6GF")
    parser.add_argument("--predictor-width", type=int, default=0,
                        help="hidden width of the velocity field and of the cross-view predictors; 0: D")
    parser.add_argument("--norm", choices=("nf", "dyt_conv", "dyt_block"), default="nf",
                        help="nf: scaled weight standardization; dyt_conv, dyt_block: Dynamic Tanh per convolution or per block")
    parser.add_argument("--trunk", choices=("regnet", "dinov3_vitb16", "vjepa21_vitb", "imagenet_regnetx"),
                        default="regnet", help="regnet: the trunk trained here; the others: frozen_trunk.py, with a "
                        "trained head")
    parser.add_argument("--trunk-weights", default=str(Path(__file__).resolve().parents[3] / "artifacts/p/reference_encoders"),
                        help="directory of the weights of frozen_trunk.py")
    parser.add_argument("--trunk-head", type=int, default=0,
                        help="hidden 3 x 3 convolution layers of the head on a frozen trunk; 0: a 1 x 1 convolution alone")
    parser.add_argument("--attention", type=int, default=0,
                        help="transformer blocks between stage 4 and the head, with --norm dyt_*")
    parser.add_argument("--attention-fp32", action="store_true",
                        help="attention as an explicit product in single precision instead of the fused kernel")
    parser.add_argument("--unroll", type=int, default=10, help="steps of the recurrence per clip")
    parser.add_argument("--views", type=int, default=8, help="local views per clip")
    parser.add_argument("--batch", type=int, default=4, help="clips per step")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--clip", type=float, default=1.0, help="bound on the norm of the gradient")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--eval-clips", type=int, default=96, help="held-out clips, fixed over runs and evaluations")
    parser.add_argument("--beta2", type=float, default=0.95, help="second moment decay of AdamW")
    parser.add_argument("--min-lr", type=float, default=0.0, help="learning rate at the last step, as a fraction of --lr")
    parser.add_argument("--flip", action="store_true", help="horizontal flip of half of the training clips")
    parser.add_argument("--jitter", type=float, default=0.0, help="contrast and brightness change of the training clips")
    parser.add_argument("--lam", type=float, default=LossConfig.lam, help="weight of SVReg in the training loss")
    parser.add_argument("--beta", type=float, default=LossConfig.beta, help="weight of slowness in the training loss")
    parser.add_argument("--mu", type=float, default=LossConfig.mu, help="weight of the dense cross-view term in training")
    parser.add_argument("--nu", type=float, default=LossConfig.nu, help="weight of the pooled cross-view term in training")
    parser.add_argument("--directed", action="store_true",
                        help="cross-view terms as a regression: the local view predicts the detached global view")
    parser.add_argument("--spectral", type=float, default=0.0,
                        help="weight in training of the variance hinge along the principal axes")
    parser.add_argument("--gamma-max", type=float, default=LossConfig.gamma_max,
                        help="upper bound of the forgetting gate at a frame interval of 1/60 s")
    parser.add_argument("--globalvar", type=float, default=0.0,
                        help="weight in training of the variance hinge on the pooled state of a clip")
    parser.add_argument("--bank", type=int, default=1024, help="pooled states of earlier clips kept for --globalvar")
    parser.add_argument("--single-centring", action="store_true",
                        help="SVReg in training on the residual without the second centring")
    parser.add_argument("--directions", type=int, default=LossConfig.directions, help="directions of SVReg in training")
    parser.add_argument("--agc", type=float, default=0.0, help="adaptive gradient clipping factor, 0 for none")
    parser.add_argument("--ema", type=float, default=0.0, help="decay of the average of the parameters, 0 for none")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.stage4_width != 912 and (args.trunk != "regnet" or args.norm == "nf"):
        parser.error("--stage4-width applies to the trunk trained here with --norm dyt_conv or dyt_block")
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device")
    if os.environ.get("CUDA_LAUNCH_BLOCKING") == "1":
        print("WARNING: CUDA_LAUNCH_BLOCKING=1, every kernel launch is synchronous; set it to 0 on the command line",
              flush=True)
    device = torch.device("cuda", args.gpu)
    torch.backends.cudnn.benchmark = True
    if args.bench:
        bench(args, device)
    else:
        if not args.data or not args.out:
            parser.error("--data and --out are required without --bench")
        train(args, device)


if __name__ == "__main__":
    main()
