"""Static-shape LFM2 / LFM2.5 decoder (Liquid AI) for the HTP, same I/O convention as static_smollm2.

LFM2 interleaves two block types: gated short convolutions and grouped-query attention with
per-head RMSNorm on q and k (QK-norm). Attention layers carry the usual KV cache; convolution
layers carry their last L-1 inputs as state instead:

    inputs   past_conv_{l}_in   float   [1, C, 1, L-1]   convolution history of layer l
    outputs  past_conv_{l}_out  float   [1, C, 1, L-1]   history after the N new tokens

so that a prefill chunk continues exactly where the previous one stopped. The layout is
channel-first ([1, C, 1, N]); projections are 1x1 convolutions with the RMSNorm gains
folded in, as in static_smollm2. The last N columns define the history, so a caller that
pads a chunk must not reuse past_conv_{l}_out of a padded chunk.
"""

import torch
from torch import nn

from static_smollm2 import MASK_NEG, Config, L2Norm, rope_tables  # noqa: F401  (rope_tables re-exported)


def rms_l2(x: torch.Tensor, eps: float) -> torch.Tensor:
    """x / ||[x, c]|| over dim 1 with one constant channel c = sqrt(dim * eps), times sqrt(dim).

    Equals RMSNorm(x) = x / sqrt(mean(x^2) + eps) exactly, while the reduction stays a single
    LpNormalization. LFM2's embeddings are small enough (max |x| ~ 0.25) that dropping eps,
    as static_smollm2 does, changes the first layers by ~5 %."""
    dim = x.shape[1]
    shape = list(x.shape)
    shape[1] = 1
    c = torch.full(shape, (dim * eps) ** 0.5, dtype=x.dtype)
    return L2Norm.apply(torch.cat([x, c], dim=1), 1)[:, :dim] * dim**0.5


class StaticLfm2(nn.Module):
    def __init__(self, hf_model, ar: int, cl: int):
        super().__init__()
        hc = hf_model.config
        self.cfg = Config.from_hf(hc)
        self.ar, self.cl = ar, cl
        self.kinds = ["attn" if t != "conv" else "conv" for t in hc.layer_types]
        self.lc = hc.conv_L_cache
        m = hf_model.model
        root_d = self.cfg.head_dim ** 0.5

        def fold(gain, w):  # rms_l2 already includes sqrt(C); only the gain is folded
            return nn.Parameter(gain.detach()[:, None] * w.detach().t())

        def plain(w):
            return nn.Parameter(w.detach().t().contiguous())

        self.embed = nn.Parameter(m.embed_tokens.weight.detach().clone())
        self.head = nn.Parameter(hf_model.lm_head.weight.detach() * m.embedding_norm.weight.detach()[None, :])
        self.layers = nn.ModuleList()
        for layer, kind in zip(m.layers, self.kinds):
            p = nn.Module()
            g1, g2 = layer.operator_norm.weight, layer.ffn_norm.weight
            if kind == "attn":
                a = layer.self_attn
                p.wq, p.wk, p.wv = fold(g1, a.q_proj.weight), fold(g1, a.k_proj.weight), fold(g1, a.v_proj.weight)
                p.wo = plain(a.out_proj.weight)
                # QK-norm gains; the 1/sqrt(D) attention scale goes into the q gain.
                p.gq = nn.Parameter(a.q_layernorm.weight.detach() / root_d)
                p.gk = nn.Parameter(a.k_layernorm.weight.detach().clone())
            else:
                cv = layer.conv
                if cv.in_proj.bias is not None or cv.conv.bias is not None:
                    raise ValueError("unsupported: biased short convolution")
                p.win = fold(g1, cv.in_proj.weight)  # [C, 3C]: B, C, x
                p.wout = plain(cv.out_proj.weight)
                p.kconv = nn.Parameter(cv.conv.weight.detach()[:, :, None, :].clone())  # [C, 1, 1, L]
            f = layer.feed_forward
            p.wg, p.wu, p.wd = fold(g2, f.w1.weight), fold(g2, f.w3.weight), plain(f.w2.weight)
            self.layers.append(p)

    def input_names(self) -> list[str]:
        names = ["input_ids", "attention_mask", "position_ids_cos", "position_ids_sin"]
        for i, k in enumerate(self.kinds):
            names += [f"past_key_{i}_in", f"past_value_{i}_in"] if k == "attn" else [f"past_conv_{i}_in"]
        return names

    def output_names(self) -> list[str]:
        names = ["logits"]
        for i, k in enumerate(self.kinds):
            names += [f"past_key_{i}_out", f"past_value_{i}_out"] if k == "attn" else [f"past_conv_{i}_out"]
        return names

    def example_inputs(self) -> tuple[torch.Tensor, ...]:
        c, n, past = self.cfg, self.ar, self.cl - self.ar
        cos, sin = rope_tables(c, torch.arange(n))
        xs = [torch.zeros((1, n), dtype=torch.int32), torch.full((1, 1, n, self.cl), MASK_NEG), cos, sin]
        for k in self.kinds:
            if k == "attn":
                xs += [torch.zeros(c.kv_heads, 1, c.head_dim, past), torch.zeros(c.kv_heads, 1, past, c.head_dim)]
            else:
                xs += [torch.zeros(1, c.hidden, 1, self.lc - 1)]
        return tuple(xs)

    def forward(self, input_ids, attention_mask, cos, sin, *past):
        c, n = self.cfg, self.ar
        group = c.heads // c.kv_heads
        f = nn.functional

        def conv(x, w):
            return f.conv2d(x, w.t()[:, :, None, None])

        def norm(x):  # exact RMSNorm (with eps) over the channels; gains are folded downstream
            return rms_l2(x, c.eps)

        def rope_cf(x, cos_t, sin_t):
            half = x.shape[1] // 2
            a, b = x[:, :half], x[:, half:]
            return torch.cat([a * cos_t - b * sin_t, b * cos_t + a * sin_t], dim=1)

        x = self.embed[input_ids.reshape(-1)].t().reshape(1, c.hidden, 1, n)
        cos_t, sin_t = cos.reshape(n, -1).t()[None], sin.reshape(n, -1).t()[None]
        mask = attention_mask.reshape(1, 1, n, self.cl)
        outs, j = [], 0
        for p, kind in zip(self.layers, self.kinds):
            h = norm(x)
            if kind == "attn":
                q = conv(h, p.wq).reshape(c.heads, c.head_dim, n)
                k = conv(h, p.wk).reshape(c.kv_heads, c.head_dim, n)
                v = conv(h, p.wv).reshape(c.kv_heads, c.head_dim, n).transpose(1, 2)
                q = rope_cf(rms_l2(q, c.eps) * p.gq[None, :, None], cos_t, sin_t)
                k = rope_cf(rms_l2(k, c.eps) * p.gk[None, :, None], cos_t, sin_t)
                k_out, v_out = k.unsqueeze(1), v.unsqueeze(1)
                k_all = torch.cat([past[j], k_out], dim=-1).squeeze(1)
                v_all = torch.cat([past[j + 1], v_out], dim=2).squeeze(1)
                j += 2
                qg = q.transpose(1, 2).reshape(c.kv_heads, group * n, c.head_dim)
                s = (qg @ k_all).reshape(c.kv_heads, group, n, self.cl) + mask
                a = torch.softmax(s, dim=-1).reshape(c.kv_heads, group * n, self.cl)
                o = (a @ v_all).reshape(c.heads, n, c.head_dim).transpose(1, 2).reshape(1, c.hidden, 1, n)
                x = x + conv(o, p.wo)
                outs += [k_out, v_out]
            else:
                bcx = conv(h, p.win)
                b, cg, xv = bcx[:, : c.hidden], bcx[:, c.hidden : 2 * c.hidden], bcx[:, 2 * c.hidden :]
                bx = torch.cat([past[j], b * xv], dim=-1)  # [1, C, 1, L-1+N]
                j += 1
                y = cg * f.conv2d(bx, p.kconv, groups=c.hidden)  # depthwise, causal: [1, C, 1, N]
                x = x + conv(y, p.wout)
                outs += [bx[..., -(self.lc - 1) :]]
            h = norm(x)
            g = conv(h, p.wg)
            x = x + conv(g * torch.sigmoid(g) * conv(h, p.wu), p.wd)
        logits = f.conv2d(norm(x), self.head[:, :, None, None])
        return (logits.reshape(c.vocab, n).t().reshape(1, n, c.vocab), *outs)
