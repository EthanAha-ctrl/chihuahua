"""Integer atomic ops of the Hailo-8, reimplemented in PyTorch from the bit-exact paths of the Hailo DFC 3.34.0.

Each function takes the configuration and integer parameters that capture.py extracted for one atomic op, and its
integer input tensors (NHWC, int64), and returns its integer output tensors. The semantics follow
`call_bit_exact` of the corresponding class in `hailo_model_optimization.acceleras.atomic_ops`; where that path
calls HSim (conv, depthwise conv), they follow its pure-TensorFlow fallback (`lossy_conv2d`), and verify.py checks
the result against HSim itself.

Two families of rounding and saturation coexist in the DFC and are kept apart here:

- integer paths: `round_shift` (per-product round half to even), `bankers_shift` (round half to even on the top
  bits of the discarded part only) and `saturate` (optional wraparound, then a clip whose lower bound is -2^(b-1));
- float paths of the ops without their own call_bit_exact: `quantize`, i.e. round half to even, then wraparound or a
  clip whose lower bound is -(2^(b-1)-1) for symmetric elements.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------------------------------------------------
# rounding and saturation


def round_shift(value: torch.Tensor, shift: int) -> torch.Tensor:
    """round(value / 2**shift), ties to even (acceleras.utils.opt_utils.bankers_round_int_shift)."""
    if shift <= 0:
        return value * (1 << -shift)
    half = 1 << (shift - 1)
    div_plus = torch.div(value + half, 1 << shift, rounding_mode="floor")
    tie = torch.remainder(value, 1 << shift) == half
    return div_plus - torch.remainder(div_plus, 2) * tie


def _bankers_unsigned(value: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    floor = value >> shift
    odd = torch.remainder(floor, 2)
    modulus = torch.ones_like(shift) << shift
    mod = torch.remainder(value, modulus)
    threshold = modulus.to(torch.float32) / 2
    mod_f = mod.to(torch.float32)
    return floor + (mod_f > threshold).to(value.dtype) + (mod_f == threshold).to(value.dtype) * odd


def bankers_shift(value: torch.Tensor, shift, rounding_bits: int = 3, signed: bool = False) -> torch.Tensor:
    """BaseAtomicOp.bankers_round_with_shift: shift right, rounding half to even on `rounding_bits` bits only."""
    shift = torch.as_tensor(shift, dtype=value.dtype, device=value.device)
    bits = torch.minimum(shift, torch.as_tensor(rounding_bits, dtype=value.dtype, device=value.device))
    if signed:
        return _bankers_unsigned(value >> (shift - bits), bits)
    return torch.sign(value) * _bankers_unsigned(value.abs() >> (shift - bits), bits)


def wrap(value: torch.Tensor, bits: int, signed: bool) -> torch.Tensor:
    low = -(1 << (bits - 1)) if signed else 0
    return torch.remainder(value - low, 1 << bits) + low


def saturate(value: torch.Tensor, element: dict, symmetric: bool = False) -> torch.Tensor:
    """BaseAtomicOp.hw_simulation_by_lossy_element."""
    bits, signed = element["bits"], element["signed"]
    if element.get("wraparound"):
        value = wrap(value, bits, signed)
    if signed:
        low, high = -(1 << (bits - 1)) + (1 if symmetric else 0), (1 << (bits - 1)) - 1
    else:
        low, high = 0, (1 << bits) - 1
    return value.clamp(low, high)


def quantize(value: torch.Tensor, element: dict) -> torch.Tensor:
    """QuantElement.__call__ outside training: round half to even, then wraparound or clip. Returns int64."""
    if element["kind"] == "IdentityElement" or "bits" not in element:
        raise ValueError(f"not a quantizing element: {element}")
    rounded = torch.round(value).to(torch.int64)
    bits, signed = element["bits"], element["signed"]
    if element["wraparound"]:
        return wrap(rounded, bits, signed)
    if signed:
        high = (1 << (bits - 1)) - 1
        low = -high if element.get("symmetric", True) else -high - 1
    else:
        low, high = 0, (1 << bits) - 1
    return rounded.clamp(low, high)


# --------------------------------------------------------------------------------------------------------------------
# convolution with per-product rounding


def _residue_table(shift: int, device) -> torch.Tensor:
    """d[a, b] = p - 2**shift * round_half_even(p / 2**shift) for any p with p mod 2**(shift+1) == a*b mod ..."""
    modulus = 1 << (shift + 1)
    p = torch.arange(modulus, dtype=torch.int64)
    residue = p - (round_shift(p, shift) << shift)  # depends on p mod 2**(shift+1) only
    a = torch.arange(modulus).view(-1, 1)
    b = torch.arange(modulus).view(1, -1)
    return residue[(a * b) % modulus].to(device)


def rounded_conv(x: torch.Tensor, kernel: torch.Tensor, shift: int, stride, dilation, groups: int) -> torch.Tensor:
    """sum_i round_half_even(x_i * k_i / 2**shift) as convolutions (NCHW, int64 in, int64 out).

    Each rounded product is (p - d(p)) / 2**shift, where d depends only on p mod 2**(shift+1), hence only on the
    residues of x and k. The sum is one plain convolution minus 2**(shift+1) convolutions of residue indicators
    with residue-indexed kernels. Every term is an integer below 2**53, so float64 convolutions are exact.
    """
    xf, kf = x.to(torch.float64), kernel.to(torch.float64)
    total = F.conv2d(xf, kf, stride=stride, dilation=dilation, groups=groups)
    if shift <= 0:
        return total.to(torch.int64) * (1 << -shift)
    modulus = 1 << (shift + 1)
    table = _residue_table(shift, x.device).to(torch.float64)
    x_res, k_res = torch.remainder(x, modulus), torch.remainder(kernel, modulus)
    correction = torch.zeros_like(total)
    for a in range(1, modulus):  # residue 0 of x contributes d(0) = 0
        indicator = (x_res == a).to(torch.float64)
        correction += F.conv2d(indicator, table[a][k_res], stride=stride, dilation=dilation, groups=groups)
    exact = total - correction
    return (exact.to(torch.int64)) >> shift  # exact division: exact is a multiple of 2**shift


def pad_nhwc(x: torch.Tensor, pads, value: torch.Tensor) -> torch.Tensor:
    top, bottom, left, right = pads
    if not any(pads):
        return x
    n, h, w, c = x.shape
    out = torch.empty((n, h + top + bottom, w + left + right, c), dtype=x.dtype, device=x.device)
    out[...] = value.to(x.dtype).reshape(-1) if value.numel() > 1 else value.to(x.dtype)
    out[:, top:top + h, left:left + w, :] = x
    return out


# --------------------------------------------------------------------------------------------------------------------
# atomic ops; each returns a list of output tensors


def conv_stripped(cfg, arr, inputs):
    if cfg["force_zero_output"]:
        raise NotImplementedError("ConvStrippedOp with force_zero_output")
    x = pad_nhwc(inputs[0], cfg["pads"], arr["padding_value"])
    if cfg["spatial_flatten_output"]:
        n, h, w, c = x.shape
        x = x.reshape(n, 1, h * w, c)
    kernel = arr["kernel"]  # TF layout: kh, kw, cin, cout (depthwise: kh, kw, c, 1)
    if cfg["depthwise"]:
        channels = x.shape[-1]
        weight = kernel.permute(2, 3, 0, 1).reshape(channels, 1, kernel.shape[0], kernel.shape[1])
        groups = channels
    else:
        # Grouped convolution: group g reads input channels [g*cin_g, (g+1)*cin_g) and writes output channels
        # [g*cout_g, (g+1)*cout_g); only equal group sizes (all 1) are supported, which is torch's grouped conv.
        groups = cfg["groups"]
        if groups != 1 and set(cfg["group_sizes"]) != {1}:
            raise NotImplementedError(f"ConvStrippedOp with unequal group sizes {cfg['group_sizes']}")
        if x.shape[-1] != kernel.shape[2] * groups:
            raise ValueError(f"grouped conv: {x.shape[-1]} input channels, kernel {tuple(kernel.shape)}, {groups} groups")
        weight = kernel.permute(3, 2, 0, 1)
    out = rounded_conv(x.permute(0, 3, 1, 2), weight, cfg["pre_acc_shift"], cfg["strides"], cfg["dilation"], groups)
    # HSim returns the sum wrapped to the accumulator width (verified: all residual differences were k * 2**16).
    acc = cfg["accumulator"]
    if not acc["wraparound"]:
        raise NotImplementedError("ConvStrippedOp with a saturating accumulator")
    return [wrap(out, acc["bits"], acc["signed"]).permute(0, 2, 3, 1)]


def add_bias(cfg, arr, inputs):
    x, bias = inputs[0], arr["bias"]
    if cfg["precision_split_zp"]:
        n, h, w, c = x.shape
        out = (x.reshape(n, h, w // 2, 2, c) + bias).reshape(n, h, w, c)
    else:
        out = x + bias
    return [saturate(out, cfg["output_lossy"][0])]


def activation(cfg, arr, inputs):
    x = inputs[0]
    threshold = arr["threshold_f"]  # pieces+1, C (float64)
    xf = x.to(torch.float64).unsqueeze(-2)  # ..., 1, C
    mask = (xf >= threshold[:-1]) & (threshold[1:] > xf)  # ..., pieces, C
    mask = mask.to(torch.int64)
    mantissa = (mask * arr["mantissa"]).sum(-2)
    shift = (mask * arr["shift"]).sum(-2)
    offset = (mask * arr["offset"]).sum(-2)
    value = bankers_shift(mantissa * x, shift, rounding_bits=6, signed=cfg["mantissa_signed"])
    value = saturate(value, cfg["clip1"]) + offset
    value = saturate(value, cfg["clip2"])
    value = bankers_shift(value, cfg["final_shift"], rounding_bits=cfg["final_shift"])
    out_el = cfg["output_lossy"][0]
    return [saturate(value, out_el, symmetric=out_el["signed"])]


def _quantize_outputs(cfg, outputs):
    return [quantize(o, e) for o, e in zip(outputs, cfg["output_lossy"])]


def elementwise_add(cfg, arr, inputs):  # the add of conv&add, base call_bit_exact over call_hw_sim
    acc, l3 = (t.to(torch.float32) for t in inputs)
    factor = torch.as_tensor(cfg["elwa_factor"], dtype=torch.float32, device=acc.device)
    repeat = torch.as_tensor(cfg["elwa_feed_repeat"], dtype=torch.float32, device=acc.device)
    l3_total = quantize(l3 * factor / 2.0 ** cfg["pre_acc_shift"], cfg["output_lossy"][0]).to(torch.float32) * repeat
    return _quantize_outputs(cfg, [acc + l3_total])


def _repeat_inputs(cfg, inputs):
    inputs = list(inputs)
    if any(r != [1, 1, 1] for r in cfg["input_repeats"]):
        for i, repeats in enumerate(cfg["input_repeats"]):
            for dim, r in enumerate(repeats):
                if r >= 2:
                    inputs[i] = torch.repeat_interleave(inputs[i], r, dim=dim + 1)
    elif any(t != [1, 1, 1] for t in cfg["input_tiles"]):
        for i, tiles in enumerate(cfg["input_tiles"]):
            inputs[i] = inputs[i].repeat(1, *[max(t, 1) for t in tiles])
    return inputs


def elementwise_add_direct(cfg, arr, inputs):  # also ElementwiseSubDirectOp (sign is in the kernel)
    x0, x1 = _repeat_inputs(cfg, inputs)
    kernel, shift, el = arr["kernel"], cfg["pre_acc_shift"], cfg["output_lossy"][0]
    in0 = saturate(bankers_shift(x0 * kernel[0], shift, signed=True), el)
    in1 = saturate(bankers_shift(x1 * kernel[1], shift, signed=True), el)
    return [in0 + in1]


def mock_conv(cfg, arr, inputs):
    value = bankers_shift(inputs[0] * arr["kernel"], cfg["pre_acc_shift"], signed=True)
    return [saturate(value, cfg["output_lossy"][0])]


def elementwise_mult(cfg, arr, inputs):  # base call_bit_exact: float32 product, then quantize
    x0, x1 = (t.to(torch.float32) for t in _repeat_inputs(cfg, inputs))
    return _quantize_outputs(cfg, [x0 * x1 / torch.tensor(2.0 ** cfg["shift"], dtype=torch.float32)])


def reduce_max(cfg, arr, inputs):
    x = inputs[0]
    groups = cfg["groups"]
    if cfg["reduce_axes"] != [3]:
        raise NotImplementedError(f"ReduceMaxOp over axes {cfg['reduce_axes']}")
    n, h, w, c = x.shape
    return [x.reshape(n, h, w, groups, c // groups).amax(-1)]


def reduce_sum(cfg, arr, inputs):  # base call_bit_exact over call_hw_sim
    # call_hw_sim writes `mult_res = [x * 2**-s]; mult_res *= kernel_q`: the list multiply falls through to the
    # tensor's __rmul__, so the kernel (a scalar, e.g. -8) does scale the input.
    if arr["kernel"].numel() != 1:
        raise NotImplementedError("ReduceSumOp with a non-scalar kernel")
    if cfg["reduce_axes"] != [3] or cfg["height_groups"] != 1:
        raise NotImplementedError("ReduceSumOp layout")
    x = inputs[0].to(torch.float32) * torch.tensor(2.0 ** -cfg["pre_acc_shift"], dtype=torch.float32)
    x = x * arr["kernel"].to(torch.float32)
    x = quantize(x, cfg["output_lossy"][0]).to(torch.float32)
    n, h, w, c = x.shape
    groups = cfg["groups"]
    return _quantize_outputs(cfg, [x.reshape(n, h, w, groups, c // groups).sum(-1)])


def matmul(cfg, arr, inputs):  # base call_bit_exact over call_hw_sim, without HSim and without online zp compensation
    if cfg["input_windows"] != [1, 1, 1] or cfg["input_tiles"] != [[1, 1, 1], [1, 1, 1]] or \
            cfg["zp_comp_rank"] not in (0, 1) or cfg["zp_comp_added"] != (cfg["zp_comp_rank"] == 1):
        raise NotImplementedError("MatmulOp layout")
    data, weights = (t.to(torch.float32) for t in inputs)
    groups, shift, acc_el = cfg["groups"], cfg["shift"], cfg["output_lossy"][0]
    n, h, w, c0 = data.shape
    c1 = weights.shape[-1]
    data = data.reshape(n, h * w, groups, c0 // groups).permute(0, 2, 1, 3)  # n, g, L, f
    weights = weights.reshape(n, h * w, groups, c1 // groups).permute(0, 2, 1, 3)  # n, g, L, f (+ zp column)
    if cfg["zp_comp_added"]:
        zp_comp = weights[..., -1:]  # n, g, L, 1
        weights = weights[..., :-1]
        if cfg["transpose"]:
            zp_comp = zp_comp.transpose(-1, -2)  # n, g, 1, L: one value per output column
    if cfg["transpose"]:
        weights = weights.transpose(-1, -2)  # n, g, f, L
    # per product: quantize(a * b / 2**shift), then the sum over the contracted dimension
    scale = torch.tensor(2.0 ** shift, dtype=torch.float32)
    products = quantize(data.unsqueeze(-1) * weights.unsqueeze(-3) / scale, acc_el).to(torch.float32)
    result = products.sum(-2)  # n, g, L, out
    if cfg["zp_comp_added"]:
        zp = torch.as_tensor(arr["input_zero_point"], dtype=torch.float32, device=data.device)
        residue = quantize(zp * zp_comp / scale, acc_el).to(torch.float32) * cfg["feed_repeat"]
        result = result + residue
    out = result.permute(0, 2, 1, 3).reshape(n, h, w, -1)
    return _quantize_outputs(cfg, [out])


def avgpool(cfg, arr, inputs):  # base call_bit_exact over call_hw_sim (bit-exact branch)
    x = pad_nhwc(inputs[0], cfg["pads"], arr["padding_value"]).to(torch.float32)
    kh, kw = cfg["kernel_size"]
    sh, sw = cfg["strides"]
    kernel = torch.as_tensor(arr["kernel"], dtype=torch.float32, device=x.device)
    terms = quantize(x * kernel / 2.0 ** cfg["pre_acc_shift"], cfg["output_lossy"][0]).to(torch.float32)
    n, h, w, c = terms.shape
    patches = terms.permute(0, 3, 1, 2).unfold(2, kh, sh).unfold(3, kw, sw)  # n, c, oh, ow, kh, kw
    return _quantize_outputs(cfg, [patches.sum((-1, -2)).permute(0, 2, 3, 1)])


def flatten(cfg, arr, inputs):  # the dense layers keep NHWC with H = W = 1
    x = inputs[0]
    return [x.reshape(x.shape[0], 1, 1, -1)]


def resize_nearest(cfg, arr, inputs):
    x = inputs[0]
    if cfg["f_ratios"] != [1.0] or any(r != int(r) for r in cfg["h_ratios"] + cfg["w_ratios"]):
        raise NotImplementedError("ResizeNearestNeighborOp with non-integer ratios")
    for r in cfg["h_ratios"]:
        x = torch.repeat_interleave(x, int(r), dim=1)
    for r in cfg["w_ratios"]:
        x = torch.repeat_interleave(x, int(r), dim=2)
    return [x]


def spatial_reshape(cfg, arr, inputs):
    if cfg["input_windows"] != [1, 1, 1] or cfg["output_windows"] != [1, 1, 1]:
        raise NotImplementedError("SpatialReshapeOp with windows")
    x = inputs[0]
    return [x.reshape(x.shape[0], *cfg["sizes"])]


def passthru(cfg, arr, inputs):
    return list(inputs)


OPS = {
    "ConvStrippedOp": conv_stripped, "AddBiasOp": add_bias, "ActivationOp": activation,
    "ElementwiseAddOp": elementwise_add, "ElementwiseAddDirectOp": elementwise_add_direct,
    "ElementwiseSubDirectOp": elementwise_add_direct, "MockConvOp": mock_conv, "ElementwiseMultOp": elementwise_mult,
    "ReduceMaxOp": reduce_max, "ReduceSumOp": reduce_sum, "MatmulOp": matmul, "AvgPoolOp": avgpool,
    "FlattenOp": flatten, "ResizeNearestNeighborOp": resize_nearest, "SpatialReshapeOp": spatial_reshape,
    "PassthruOp": passthru,
}


def run_op(cfg: dict, arr: dict, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
    return OPS[cfg["class"]](cfg, arr, inputs)


def load_op_arrays(params, name: str, device) -> dict[str, torch.Tensor]:
    """Parameter arrays of one op from params.npz: integers as int64, thresholds and f_* arrays as float64."""
    prefix = f"{name}|"
    arrays = {}
    for key in params.files:
        if key.startswith(prefix):
            value = params[key]
            short = key[len(prefix):]
            if short == "threshold":
                arrays["threshold_f"] = torch.as_tensor(value, dtype=torch.float64, device=device)
            elif short == "input_zero_point" or short.startswith("f_"):
                arrays[short] = torch.as_tensor(value, dtype=torch.float64, device=device)
            else:
                arrays[short] = torch.as_tensor(value, dtype=torch.int64, device=device)
    return arrays


def writable(keys) -> list[str]:
    """Kernel and bias keys of the layers built around a ConvStrippedOp named conv_op (conv, depthwise, dense,
    conv&add, batch_norm, normalization). Other layers (avgpool, softmax parts, elementwise) keep their parameters:
    their biases are constrained (e.g. avgpool requires a scalar native bias) and are not written."""
    keys = set(keys)
    out = []
    for key in sorted(keys):
        name, kind = key.split("|")
        layer, op = name.rsplit("/", 1)
        if f"{layer}/conv_op|kernel" in keys and ((op, kind) == ("conv_op", "kernel") or
                                                   (op, kind) == ("bias_add_op", "bias")):
            out.append(key)
    return out
