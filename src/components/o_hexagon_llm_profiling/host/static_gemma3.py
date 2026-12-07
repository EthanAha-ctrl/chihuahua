"""Static-shape Gemma 3 text decoder (Gemma3ForCausalLM) for the HTP, I/O convention of static_smollm2.

Differences from the Llama family, and how they are expressed:

  * RMSNorm scales by (1 + w); the gain is folded into the following projection where one
    exists (pre-attention, pre-feedforward, final norm) and multiplied in otherwise.
  * Sandwich norms: the attention and MLP outputs are normalised again before the residual
    add (post_attention_layernorm, post_feedforward_layernorm).
  * QK-norm over the head dimension; the attention scale query_pre_attn_scalar^-1/2 is folded
    into the q gain.
  * Embeddings are multiplied by sqrt(hidden) (folded into the table); the head is tied.
  * GELU (tanh approximation) in the gated MLP.
  * Two RoPE bases: global layers use rope_parameters["full_attention"], sliding-window
    layers rope_parameters["sliding_attention"]; the graph therefore takes a second pair of
    tables, position_ids_cos_local / position_ids_sin_local.
  * Optional logit soft-capping (attention and final), tanh(x / cap) * cap.

Sliding-window layers are given the same full-length cache and mask as the global layers.
This is exact while the context is shorter than the window (512 for gemma-3-270m), which
covers the first-chunk prefill measured here; past the window the graph would attend too far.

All norms use rms_l2 (static_lfm2), which keeps eps exactly inside one LpNormalization.
"""

from dataclasses import replace

import torch
from torch import nn

from static_lfm2 import rms_l2
from static_smollm2 import MASK_NEG, Config, rope_tables


class StaticGemma3(nn.Module):
    def __init__(self, hf_model, ar: int, cl: int):
        super().__init__()
        hc = hf_model.config
        rp = hc.rope_parameters
        for t in set(hc.layer_types):
            if t not in ("full_attention", "sliding_attention"):
                raise ValueError(f"unsupported layer type {t}")
            if rp[t]["rope_type"] != "default":
                raise ValueError(f"unsupported RoPE type {rp[t]['rope_type']} for {t} layers")
        if hc.attention_bias:
            raise ValueError("unsupported: attention projection biases")
        if hc.hidden_activation != "gelu_pytorch_tanh":
            raise ValueError(f"unsupported activation {hc.hidden_activation}")
        self.cfg = Config(vocab=hc.vocab_size, hidden=hc.hidden_size, layers=hc.num_hidden_layers,
                          heads=hc.num_attention_heads, kv_heads=hc.num_key_value_heads, head_dim=hc.head_dim,
                          intermediate=hc.intermediate_size, eps=hc.rms_norm_eps,
                          rope_theta=float(rp["full_attention"]["rope_theta"]))
        self.cfg_local = replace(self.cfg, rope_theta=float(rp["sliding_attention"]["rope_theta"]))
        self.sliding = [t == "sliding_attention" for t in hc.layer_types]
        self.ar, self.cl = ar, cl
        self.attn_cap = hc.attn_logit_softcapping
        self.final_cap = hc.final_logit_softcapping
        m = hf_model.model
        scaling = float(hc.query_pre_attn_scalar) ** -0.5

        def fold(norm, w):  # rms_l2 already includes sqrt(C); only the (1 + w) gain is folded
            return nn.Parameter((1.0 + norm.weight.detach())[:, None] * w.detach().t())

        def plain(w):
            return nn.Parameter(w.detach().t().contiguous())

        def gain(norm, factor=1.0):
            return nn.Parameter((1.0 + norm.weight.detach()) * factor)

        self.embed = nn.Parameter(m.embed_tokens.weight.detach() * float(m.embed_tokens.scalar_embed_scale))
        self.head = nn.Parameter(hf_model.lm_head.weight.detach() * (1.0 + m.norm.weight.detach())[None, :])
        self.layers = nn.ModuleList()
        for layer in m.layers:
            a, f = layer.self_attn, layer.mlp
            p = nn.Module()
            p.wq, p.wk, p.wv = (fold(layer.input_layernorm, x.weight) for x in (a.q_proj, a.k_proj, a.v_proj))
            p.wo = plain(a.o_proj.weight)
            p.gq, p.gk = gain(a.q_norm, scaling), gain(a.k_norm)
            p.g_post_attn = gain(layer.post_attention_layernorm)
            p.wg, p.wu = fold(layer.pre_feedforward_layernorm, f.gate_proj.weight), fold(layer.pre_feedforward_layernorm, f.up_proj.weight)
            p.wd = plain(f.down_proj.weight)
            p.g_post_ffn = gain(layer.post_feedforward_layernorm)
            self.layers.append(p)

    def rope_inputs(self, positions: torch.Tensor) -> list[torch.Tensor]:
        return [*rope_tables(self.cfg, positions), *rope_tables(self.cfg_local, positions)]

    def input_names(self) -> list[str]:
        names = ["input_ids", "attention_mask", "position_ids_cos", "position_ids_sin",
                 "position_ids_cos_local", "position_ids_sin_local"]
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
        xs = [torch.zeros((1, n), dtype=torch.int32), torch.full((1, 1, n, self.cl), MASK_NEG),
              *self.rope_inputs(torch.arange(n))]
        for _ in range(c.layers):
            xs += [torch.zeros(c.kv_heads, 1, c.head_dim, past), torch.zeros(c.kv_heads, 1, past, c.head_dim)]
        return tuple(xs)

    def forward(self, input_ids, attention_mask, cos, sin, cos_local, sin_local, *past):
        c, n = self.cfg, self.ar
        group = c.heads // c.kv_heads
        f = nn.functional

        def conv(x, w):
            return f.conv2d(x, w.t()[:, :, None, None])

        def norm(x):
            return rms_l2(x, c.eps)

        def cf(t):  # [1, 1, n, D/2] -> [1, D/2, n]
            return t.reshape(n, -1).t()[None]

        def rope_cf(x, cos_t, sin_t):
            half = x.shape[1] // 2
            a, b = x[:, :half], x[:, half:]
            return torch.cat([a * cos_t - b * sin_t, b * cos_t + a * sin_t], dim=1)

        tables = {False: (cf(cos), cf(sin)), True: (cf(cos_local), cf(sin_local))}
        x = self.embed[input_ids.reshape(-1)].t().reshape(1, c.hidden, 1, n)
        mask = attention_mask.reshape(1, 1, n, self.cl)
        outs = []
        for i, (p, sliding) in enumerate(zip(self.layers, self.sliding)):
            cos_t, sin_t = tables[sliding]
            h = norm(x)
            q = conv(h, p.wq).reshape(c.heads, c.head_dim, n)
            k = conv(h, p.wk).reshape(c.kv_heads, c.head_dim, n)
            v = conv(h, p.wv).reshape(c.kv_heads, c.head_dim, n).transpose(1, 2)
            q = rope_cf(rms_l2(q, c.eps) * p.gq[None, :, None], cos_t, sin_t)
            k = rope_cf(rms_l2(k, c.eps) * p.gk[None, :, None], cos_t, sin_t)
            k_out, v_out = k.unsqueeze(1), v.unsqueeze(1)
            k_all = torch.cat([past[2 * i], k_out], dim=-1).squeeze(1)
            v_all = torch.cat([past[2 * i + 1], v_out], dim=2).squeeze(1)
            qg = q.transpose(1, 2).reshape(c.kv_heads, group * n, c.head_dim)
            s = (qg @ k_all).reshape(c.kv_heads, group, n, self.cl)
            if self.attn_cap is not None:
                s = torch.tanh(s / self.attn_cap) * self.attn_cap
            a = torch.softmax(s + mask, dim=-1).reshape(c.kv_heads, group * n, self.cl)
            o = (a @ v_all).reshape(c.heads, n, c.head_dim).transpose(1, 2).reshape(1, c.heads * c.head_dim, 1, n)
            x = x + norm(conv(o, p.wo)) * p.g_post_attn[None, :, None, None]
            outs += [k_out, v_out]
            h = norm(x)
            g = f.gelu(conv(h, p.wg), approximate="tanh")
            x = x + norm(conv(g * conv(h, p.wu), p.wd)) * p.g_post_ffn[None, :, None, None]
        logits = f.conv2d(norm(x), self.head[:, :, None, None])
        if self.final_cap is not None:
            logits = torch.tanh(logits / self.final_cap) * self.final_cap
        return (logits.reshape(c.vocab, n).t().reshape(1, n, c.vocab), *outs)
