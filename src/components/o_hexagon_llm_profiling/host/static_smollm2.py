"""Static-shape decoder with an explicit KV cache, in the I/O convention of Qualcomm Genie.

Covers the Llama-family decoders used in component o: SmolLM2-135M (no projection biases,
tied head), Qwen2.5-0.5B (biases on the q/k/v projections, tied head) and the dense Granite
4.0 models (fused gate/up projection; embedding, attention, residual and logit multipliers,
all folded into the weights).

The convention was read from the metadata of a working Hexagon v68 Genie context binary
(Radxa Qwen2.5-0.5B, QAIRT 2.40.1) and agrees with the ai-hub-models LLM onboarding notes:

    inputs   input_ids          int32   [1, N]
             attention_mask     float   [1, 1, N, CL]      additive, finite negative
             position_ids_cos   float   [1, 1, N, D/2]
             position_ids_sin   float   [1, 1, N, D/2]
             past_key_{l}_in    float   [H_kv, 1, D, CL-N]  keys stored transposed
             past_value_{l}_in  float   [H_kv, 1, CL-N, D]
    outputs  logits             float   [1, N, V]
             past_key_{l}_out   float   [H_kv, 1, D, N]     keys of the N new tokens only
             past_value_{l}_out float   [H_kv, 1, N, D]

N is the number of tokens processed per call (AR-N) and CL the context length. The caller
owns the cache: it writes the new keys and values into its buffers and builds the mask.
"""

from dataclasses import dataclass

import torch
from torch import nn

MASK_NEG = -50.0


@dataclass(frozen=True)
class Config:
    vocab: int
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    eps: float
    rope_theta: float

    @classmethod
    def from_hf(cls, c) -> "Config":
        return cls(
            vocab=c.vocab_size,
            hidden=c.hidden_size,
            layers=c.num_hidden_layers,
            heads=c.num_attention_heads,
            kv_heads=c.num_key_value_heads,
            head_dim=c.hidden_size // c.num_attention_heads,
            intermediate=c.intermediate_size,
            eps=getattr(c, "rms_norm_eps", None) or c.norm_eps,
            rope_theta=float(c.rope_parameters["rope_theta"] if hasattr(c, "rope_parameters") and c.rope_parameters else c.rope_theta),
        )


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # Reference form only; the exported graphs use L2Norm with the gain folded downstream.
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps) * weight


class L2Norm(torch.autograd.Function):
    """x / ||x||_2 over one axis, exported as a single ONNX LpNormalization (p=2).

    RMSNorm(x) * g equals L2Norm(x) * (sqrt(C) * g) up to the epsilon. Keeping the reduction
    inside one operator matters for quantization: the decomposed form quantizes x * x, whose
    range is the square of the residual stream's massive activations, and per-tensor 16-bit
    quantization then rounds the squares of ordinary tokens to zero."""

    @staticmethod
    def forward(ctx, x, axis: int):
        return x / torch.linalg.vector_norm(x, dim=axis, keepdim=True).clamp_min(1e-12)

    @staticmethod
    def symbolic(g, x, axis: int):
        return g.op("LpNormalization", x, axis_i=axis, p_i=2)


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # Half-split rotation, identical to transformers' rotate_half with cos = cat(f, f).
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)


def hadamard(n: int) -> torch.Tensor:
    """Sylvester Hadamard matrix of order n (a power of two), scaled to be orthonormal."""
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    if h.shape[0] != n:
        raise ValueError(f"head dimension {n} is not a power of two")
    return h / n**0.5


def rope_tables(cfg: Config, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float64) / cfg.head_dim))
    ang = positions.to(torch.float64)[:, None] * inv[None, :]
    return torch.cos(ang).float()[None, None], torch.sin(ang).float()[None, None]


class StaticSmolLM2(nn.Module):
    """layout="conv" keeps activations channel-first, [1, C, 1, N], and runs every projection
    as a 1x1 convolution, so that weights take per-output-channel quantization on the HTP.
    layout="matmul" is the plain row-major form, kept as a numerical reference."""

    def __init__(self, hf_model, ar: int, cl: int, layout: str = "conv", rotate: bool = True):
        super().__init__()
        if layout not in ("conv", "matmul"):
            raise ValueError(layout)
        self.cfg = Config.from_hf(hf_model.config)
        self.ar, self.cl, self.layout, self.rotate = ar, cl, layout, rotate
        # Orthonormal Hadamard matrix over the head dimension (SpinQuant R2 and R3). It
        # spreads per-channel outliers of keys and values before their 8-bit quantization.
        self.register_buffer("had", hadamard(self.cfg.head_dim))
        # Block-diagonal forms for the conv layout, stored [Cin, Cout] like the projections.
        self.register_buffer("rot_q", torch.block_diag(*[self.had] * self.cfg.heads))
        self.register_buffer("rot_k", torch.block_diag(*[self.had] * self.cfg.kv_heads))
        m = hf_model.model
        root_c = self.cfg.hidden ** 0.5

        def fold(gain, w):  # RMSNorm gain (and sqrt(C)) into the input rows of a [Cin, Cout] weight
            return nn.Parameter((root_c * gain.detach())[:, None] * w.detach().t())

        def bias(proj, scale=1.0):  # absent biases become zeros, so both families share one graph
            b = proj.bias
            return nn.Parameter(b.detach() * scale if b is not None else torch.zeros(proj.weight.shape[0]))

        hc = hf_model.config
        if getattr(hc, "num_local_experts", 0) or any(t not in ("attention", "full_attention") for t in getattr(hc, "layer_types", None) or ["attention"]):
            raise ValueError("unsupported: mixture-of-experts or non-attention layers")
        emb_mult = float(getattr(hc, "embedding_multiplier", 1.0))
        res_mult = float(getattr(hc, "residual_multiplier", 1.0))
        logit_div = float(getattr(hc, "logits_scaling", 1.0))
        attn_scale = float(getattr(hc, "attention_multiplier", None) or 1.0 / self.cfg.head_dim ** 0.5)
        self.embed = nn.Parameter(m.embed_tokens.weight.detach() * emb_mult)
        # The output head (tied or not) is a separate tensor here because it absorbs the final norm gain.
        self.head = nn.Parameter(hf_model.lm_head.weight.detach() * (root_c * m.norm.weight.detach())[None, :] / logit_div)
        self.layers = nn.ModuleList()
        for layer in m.layers:
            p = nn.Module()
            a = layer.self_attn
            if hasattr(layer, "mlp"):
                f = layer.mlp
                gate, up, down = f.gate_proj, f.up_proj, f.down_proj
                gate_w, up_w = gate.weight, up.weight
            else:  # Granite: input_linear holds [gate; up], output_linear is the down projection
                f = layer.shared_mlp
                gate_w, up_w = f.input_linear.weight.chunk(2, dim=0)
                gate = up = f.input_linear
                down = f.output_linear
            for proj in (a.o_proj, gate, up, down):
                if proj.bias is not None:
                    raise ValueError("unsupported: bias on o/gate/up/down projection")
            g1, g2 = layer.input_layernorm.weight, layer.post_attention_layernorm.weight
            # The attention scale is folded into the query projection as well.
            p.wq, p.bq = fold(g1, a.q_proj.weight * attn_scale), bias(a.q_proj, attn_scale)
            p.wk, p.bk = fold(g1, a.k_proj.weight), bias(a.k_proj)
            p.wv, p.bv = fold(g1, a.v_proj.weight), bias(a.v_proj)
            p.wo = nn.Parameter(a.o_proj.weight.detach().t().contiguous() * res_mult)
            p.wg = fold(g2, gate_w)
            p.wu = fold(g2, up_w)
            p.wd = nn.Parameter(down.weight.detach().t().contiguous() * res_mult)
            if rotate:
                # R2, folded offline: v' = v H per head (weights and bias), H^T into the rows of W_o.
                c, hd = self.cfg, self.had
                wv = p.wv.data.reshape(c.hidden, c.kv_heads, c.head_dim) @ hd
                bv = p.bv.data.reshape(c.kv_heads, c.head_dim) @ hd
                wo = hd.t() @ p.wo.data.reshape(c.heads, c.head_dim, c.hidden)
                p.wv = nn.Parameter(wv.reshape(c.hidden, -1).contiguous())
                p.bv = nn.Parameter(bv.reshape(-1).contiguous())
                p.wo = nn.Parameter(wo.reshape(-1, c.hidden).contiguous())
            self.layers.append(p)

    def input_names(self) -> list[str]:
        names = ["input_ids", "attention_mask", "position_ids_cos", "position_ids_sin"]
        for i in range(self.cfg.layers):
            names += [f"past_key_{i}_in", f"past_value_{i}_in"]
        return names

    def output_names(self) -> list[str]:
        names = ["logits"]
        for i in range(self.cfg.layers):
            names += [f"past_key_{i}_out", f"past_value_{i}_out"]
        return names

    def example_inputs(self) -> tuple[torch.Tensor, ...]:
        c, n, past = self.cfg, self.ar, self.cl - self.ar
        cos, sin = rope_tables(c, torch.arange(n))
        mask = torch.full((1, 1, n, self.cl), MASK_NEG)
        xs = [torch.zeros((1, n), dtype=torch.int32), mask, cos, sin]
        for _ in range(c.layers):
            xs += [torch.zeros(c.kv_heads, 1, c.head_dim, past), torch.zeros(c.kv_heads, 1, past, c.head_dim)]
        return tuple(xs)

    def forward(self, input_ids, attention_mask, cos, sin, *past):
        if self.layout == "conv":
            return self._forward_conv(input_ids, attention_mask, cos, sin, *past)
        return self._forward_matmul(input_ids, attention_mask, cos, sin, *past)

    def _forward_conv(self, input_ids, attention_mask, cos, sin, *past):
        c, n = self.cfg, self.ar
        group = c.heads // c.kv_heads
        f = nn.functional

        def conv(x, w, b=None):  # x [1, Cin, 1, N], w stored as [Cin, Cout]
            return f.conv2d(x, w.t()[:, :, None, None], b)

        def norm(x):  # channel-first; gains are folded into the next projection
            return L2Norm.apply(x, 1)

        def rope_cf(x, cos_t, sin_t):  # x [h, D, N], tables [D/2, N]
            half = x.shape[1] // 2
            a, b = x[:, :half], x[:, half:]
            return torch.cat([a * cos_t - b * sin_t, b * cos_t + a * sin_t], dim=1)

        x = self.embed[input_ids.reshape(-1)].t().reshape(1, c.hidden, 1, n)
        cos_t = cos.reshape(n, -1).t()[None]
        sin_t = sin.reshape(n, -1).t()[None]
        mask = attention_mask.reshape(1, 1, n, self.cl)
        outs = []
        for i, p in enumerate(self.layers):
            h = norm(x)
            q = rope_cf(conv(h, p.wq, p.bq).reshape(c.heads, c.head_dim, n), cos_t, sin_t)  # [H, D, N]
            k = rope_cf(conv(h, p.wk, p.bk).reshape(c.kv_heads, c.head_dim, n), cos_t, sin_t)  # [Hkv, D, N]
            if self.rotate:
                # R3, online after RoPE: q' = H^T q, k' = H^T k leaves q.k unchanged. Run as a
                # 1x1 Conv with a block-diagonal weight: a MatMul with a constant left operand
                # fails HTP validation (QNN error 3110), and +-1/8 is exact in int8.
                q = conv(q.reshape(1, -1, 1, n), self.rot_q).reshape(c.heads, c.head_dim, n)
                k = conv(k.reshape(1, -1, 1, n), self.rot_k).reshape(c.kv_heads, c.head_dim, n)
            v = conv(h, p.wv, p.bv).reshape(c.kv_heads, c.head_dim, n).transpose(1, 2)  # [Hkv, N, D]
            k_out, v_out = k.unsqueeze(1), v.unsqueeze(1)
            k_all = torch.cat([past[2 * i], k_out], dim=-1).squeeze(1)  # [Hkv, D, CL]
            v_all = torch.cat([past[2 * i + 1], v_out], dim=2).squeeze(1)  # [Hkv, CL, D]
            qg = q.transpose(1, 2).reshape(c.kv_heads, group * n, c.head_dim)
            s = (qg @ k_all).reshape(c.kv_heads, group, n, self.cl) + mask
            a = torch.softmax(s, dim=-1).reshape(c.kv_heads, group * n, self.cl)
            o = (a @ v_all).reshape(c.heads, n, c.head_dim).transpose(1, 2).reshape(1, c.hidden, 1, n)
            x = x + conv(o, p.wo)
            h = norm(x)
            g = conv(h, p.wg)
            x = x + conv(g * torch.sigmoid(g) * conv(h, p.wu), p.wd)
            outs += [k_out, v_out]
        logits = f.conv2d(norm(x), self.head[:, :, None, None])  # [1, V, 1, N]
        return (logits.reshape(c.vocab, n).t().reshape(1, n, c.vocab), *outs)

    def _forward_matmul(self, input_ids, attention_mask, cos, sin, *past):
        c, n = self.cfg, self.ar
        group = c.heads // c.kv_heads
        x = self.embed[input_ids.reshape(-1)]  # [N, hidden]
        cos2, sin2 = cos.reshape(1, n, -1), sin.reshape(1, n, -1)
        mask = attention_mask.reshape(1, 1, n, self.cl)
        outs = []

        def lin(x, w, b=None):  # 2-D F.linear exports as Gemm, which TFLite lowers to FULLY_CONNECTED
            return nn.functional.linear(x, w.t(), b)

        for i, p in enumerate(self.layers):
            h = L2Norm.apply(x, -1)
            q = lin(h, p.wq, p.bq).reshape(n, c.heads, c.head_dim).transpose(0, 1)  # [H, N, D]
            k = lin(h, p.wk, p.bk).reshape(n, c.kv_heads, c.head_dim).transpose(0, 1)  # [Hkv, N, D]
            v = lin(h, p.wv, p.bv).reshape(n, c.kv_heads, c.head_dim).transpose(0, 1)
            q, k = rope(q, cos2, sin2), rope(k, cos2, sin2)
            if self.rotate:  # R3, rows are [.., N, D]
                q = lin(q.reshape(-1, c.head_dim), self.had).reshape(c.heads, n, c.head_dim)
                k = lin(k.reshape(-1, c.head_dim), self.had).reshape(c.kv_heads, n, c.head_dim)
            k_out = k.transpose(1, 2).unsqueeze(1)  # [Hkv, 1, D, N]
            v_out = v.unsqueeze(1)  # [Hkv, 1, N, D]
            k_all = torch.cat([past[2 * i], k_out], dim=-1).squeeze(1)  # [Hkv, D, CL]
            v_all = torch.cat([past[2 * i + 1], v_out], dim=2).squeeze(1)  # [Hkv, CL, D]
            qg = q.reshape(c.kv_heads, group * n, c.head_dim)
            s = (qg @ k_all).reshape(c.kv_heads, group, n, self.cl) + mask
            a = torch.softmax(s, dim=-1).reshape(c.kv_heads, group * n, self.cl)
            o = (a @ v_all).reshape(c.heads, n, c.head_dim).transpose(0, 1).reshape(n, c.hidden)
            x = x + lin(o, p.wo)
            h = L2Norm.apply(x, -1)
            g = lin(h, p.wg)
            x = x + lin(g * torch.sigmoid(g) * lin(h, p.wu), p.wd)
            outs += [k_out, v_out]
        logits = nn.functional.linear(L2Norm.apply(x, -1), self.head)
        return (logits.reshape(1, n, c.vocab), *outs)


class CacheState:
    """Host-side KV cache for one sequence, laid out as the graphs expect.

    The buffers hold CL - N slots for a given AR-N graph. Slots fill from the left; the mask
    exposes the filled slots plus the causal block of the N new tokens.
    """

    def __init__(self, cfg: Config, cl: int):
        self.cfg, self.cl = cfg, cl
        self.k = [torch.zeros(cfg.kv_heads, 1, cfg.head_dim, cl) for _ in range(cfg.layers)]
        self.v = [torch.zeros(cfg.kv_heads, 1, cl, cfg.head_dim) for _ in range(cfg.layers)]
        self.length = 0

    def inputs(self, ids: list[int], ar: int) -> tuple[torch.Tensor, ...]:
        cfg, n, past = self.cfg, len(ids), self.cl - ar
        if n > ar or self.length + ar > self.cl:
            raise ValueError(f"chunk of {n} at length {self.length} does not fit AR-{ar} with CL {self.cl}")
        padded = ids + [0] * (ar - n)
        pos = torch.arange(self.length, self.length + ar)
        cos, sin = rope_tables(cfg, pos)
        mask = torch.full((ar, self.cl), MASK_NEG)
        mask[:, : self.length] = 0.0
        causal = torch.triu(torch.full((ar, ar), MASK_NEG), diagonal=1)
        mask[:, past:] = causal
        xs = [torch.tensor([padded], dtype=torch.int32), mask[None, None], cos, sin]
        for i in range(cfg.layers):
            xs += [self.k[i][..., :past].contiguous(), self.v[i][:, :, :past].contiguous()]
        return tuple(xs)

    def commit(self, outs: tuple[torch.Tensor, ...], n: int) -> None:
        s = self.length
        for i in range(self.cfg.layers):
            self.k[i][..., s : s + n] = outs[1 + 2 * i][..., :n]
            self.v[i][:, :, s : s + n] = outs[2 + 2 * i][:, :, :n]
        self.length += n
