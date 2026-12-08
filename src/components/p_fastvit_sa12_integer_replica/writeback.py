"""Stages P3 and P5: write integer kernels and biases into a quantized HAR through the DFC's own export.

Targets are an npz in the layout of a capture's params.npz:

    "<op>|kernel"   ConvStrippedOp: effective kernel integers, (q - zp) * 2**weight_placement_shift, TF layout
    "<op>|bias"     AddBiasOp: accumulator bias integers, as the op adds them

The write follows ClientRunner.set_keras_model: build the SDK_QUANTIZED acceleras model of the HAR, set each native
kernel and bias so that the op's own quantizer returns the target integers, then load export_acceleras() as
HAILO_OPTIMIZED and export_hw_params() as TRANSLATED parameters, and save the HAR. Scales, zero points, shifts and
activation tables are left as they are.

The written HAR is then captured again with HSim (capture.run_capture, CPU): every kernel and bias must equal its
target, and every other parameter array must equal that of the source HAR. Any difference stops the run with
status 1. The capture of the written HAR is saved next to it, so that verify.py can check the replica on it.

--perturb builds the targets from the source capture instead, by moving a random subset of kernel and bias
integers by +-1; it tests the write path on values that differ from what the DFC chose.

    python writeback.py --har ../../../artifacts/f/fastvit_sa12_official/fastvit_sa12.quantized.har \
        --source-capture ../../../artifacts/p/capture_val2 --targets ../../../artifacts/p/capture_val2/params.npz \
        --out-har ../../../artifacts/p/identity/fastvit_sa12.quantized.har
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # the verification capture runs HSim, which must run on the CPU

import argparse
import json
from pathlib import Path

import numpy as np

import capture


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


def perturbed_targets(params, fraction: float, seed: int) -> dict[str, np.ndarray]:
    """Move a random `fraction` of every kernel and bias by +-1 (kernels in units of 2**wps, inside int8)."""
    rng = np.random.default_rng(seed)
    targets = {}
    for key in writable(params.files):
        kind = key.split("|")[1]
        value = params[key].astype(np.int64)
        step = 1
        if kind == "kernel":
            nonzero = np.abs(value[value != 0])
            step = int(np.gcd.reduce(nonzero)) if nonzero.size else 1  # 2**wps
        move = rng.choice([-1, 0, 1], size=value.shape, p=[fraction / 2, 1 - fraction, fraction / 2]) * step
        new = value + move
        if kind == "kernel":
            new = np.where(np.abs(new // step) > 127, value, new)  # stay inside the symmetric int8 range
        targets[key] = new
    return targets


def _acceleras_model(backend, input_shape):
    from hailo_sdk_client import InferenceContext

    model = backend.build_acceleras_model(InferenceContext.SDK_QUANTIZED)
    model.build((1, *input_shape[1:]))
    ops = {}
    for layer in model.layers.values():
        layer.enforce_internal_encoding()
        for op in layer.atomic_ops:
            ops[op.full_name] = op
    return model, ops


def _bias_q(op) -> np.ndarray:
    bias = op.weight_lossy_elements.bias_decompose(op.encode_bias(), training=False)
    return np.rint(capture.to_np(bias)).astype(np.int64)


def _assign(obj, attr: str, value: np.ndarray) -> None:
    import tensorflow as tf

    current = getattr(obj, attr)
    if isinstance(current, tf.Variable):
        current.assign(value)
    else:
        setattr(obj, attr, tf.constant(value))


def _set_kernel(op, target: np.ndarray) -> None:
    name = op.full_name
    if type(op).__name__ != "ConvStrippedOp":
        raise SystemExit(f"{name}: kernels are written for ConvStrippedOp only, not {type(op).__name__}")
    placement = 2.0 ** float(capture.to_np(op.weight_placement_shift))
    q_minus_zp = target.astype(np.float64) / placement
    if not np.array_equal(q_minus_zp, np.rint(q_minus_zp)):
        raise SystemExit(f"{name}: kernel target is not a multiple of 2**weight_placement_shift")
    scale = capture.to_np(op.kernel_scale).astype(np.float64)
    _assign(op, "kernel", (q_minus_zp * scale).astype(np.float32))
    if getattr(op, "kernel_scale_forced_to_save", False):
        op.kernel_q_forced = q_minus_zp.astype(np.float32)
    quant = capture.to_np(op.get_quant_kernel(training=False)) - capture.to_np(op.zp_kernel)
    got = np.rint(quant * placement).astype(np.int64)
    if not np.array_equal(got, target):
        raise SystemExit(f"{name}: quantized kernel misses the target at {int((got != target).sum())} elements")


def _set_bias(op, target: np.ndarray) -> None:
    """Set the native bias so that bias_decompose(encode_bias()) == target, under the op's current encodings."""
    name = op.full_name
    if type(op).__name__ != "AddBiasOp":
        raise SystemExit(f"{name}: biases are written for AddBiasOp only, not {type(op).__name__}")
    scale = capture.to_np(op.output_scale).astype(np.float64)
    residue = (capture.to_np(op.input_zero_points[0]).astype(np.float64)
               - capture.to_np(op.output_zero_point).astype(np.float64))
    native = np.broadcast_to((target + residue) * scale, target.shape).astype(np.float64)
    lsb = np.broadcast_to(scale, target.shape)
    for _ in range(5):  # a float32 round trip can land one LSB off: move those channels by half an LSB
        _assign(op, "_bias", native.astype(np.float32))
        got = _bias_q(op)
        bad = got != target
        if not bad.any():
            return
        native = np.where(bad, native + (target - got) * lsb * 0.5, native)
    raise SystemExit(f"{name}: bias not representable at {int(bad.sum())} channels "
                     f"(want {target[bad][:4]}, got {got[bad][:4]})")


def write(har: Path, targets: dict[str, np.ndarray], out_har: Path, passes: int = 4) -> None:
    """Write the targets and save out_har. Stops (SystemExit) if a kernel or bias cannot be made to match."""
    from hailo_sdk_client import ClientRunner
    from hailo_sdk_common.targets.inference_targets import ParamsKinds

    runner = ClientRunner(har=str(har))
    backend = runner._sdk_backend
    input_shape = runner.get_hn_model().get_input_layers()[0].input_shape
    model, ops = _acceleras_model(backend, input_shape)
    for key in targets:
        if key.split("|")[0] not in ops:
            raise SystemExit(f"{key}: no such op in {har}")

    kernel_keys = [k for k in targets if k.endswith("|kernel")]
    bias_keys = [k for k in targets if k.endswith("|bias")]
    if len(kernel_keys) + len(bias_keys) != len(targets):
        raise SystemExit("only kernel and bias targets are written")
    for key in kernel_keys:
        _set_kernel(ops[key.split("|")[0]], targets[key])
    # Zero points propagate forward from the native kernels (unrounded native / scale): the accumulator zero point
    # that a bias compensates moves with the kernel, so the encodings are re-enforced before the biases are set.
    for layer in model.layers.values():
        layer.enforce_internal_encoding()

    # HSim runs the TRANSLATED parameters, and there `<layer>/bias:0` is the accumulator bias it adds. In the
    # conv&add layers the exported bias:0 differs from the in-memory bias by a per-layer constant (e.g. -3 in conv4,
    # +10 in conv6), which the in-memory model does not show. Pre-compensate against the exported values until every
    # exported bias equals its target.
    offset = {k: np.zeros_like(targets[k]) for k in bias_keys}
    for attempt in range(passes):
        for key in bias_keys:
            _set_bias(ops[key.split("|")[0]], targets[key] - offset[key])
        for layer in model.layers.values():
            layer.enforce_internal_encoding()
        moved = [k for k in bias_keys if not np.array_equal(_bias_q(ops[k.split("|")[0]]), targets[k] - offset[k])]
        if moved:
            raise SystemExit(f"{len(moved)} biases moved when the encodings were re-enforced, e.g. {moved[:3]}")
        hw_params = model.export_hw_params()
        bad = {}
        for key in bias_keys:
            layer = key.split("|")[0].rsplit("/", 1)[0]
            exported = np.rint(np.asarray(hw_params[f"{layer}/bias:0"], np.float64)).astype(np.int64).reshape(-1)
            difference = exported - targets[key].reshape(-1)
            if difference.any():
                bad[key] = difference.reshape(targets[key].shape)
        if not bad:
            break
        print(f"[writeback] pass {attempt}: {len(bad)} exported biases shifted: "
              + ", ".join(f"{k.split('/')[1]} {np.unique(v)[:3].tolist()}" for k, v in list(bad.items())[:8]),
              flush=True)
        for key, difference in bad.items():
            offset[key] = offset[key] + difference
    else:
        raise SystemExit(f"exported biases still shifted after {passes} passes: {sorted(bad)[:6]}")
    backend.load_params(model.export_acceleras(), ParamsKinds.HAILO_OPTIMIZED)
    backend.load_params(hw_params, ParamsKinds.TRANSLATED)
    out_har.parent.mkdir(parents=True, exist_ok=True)
    runner.save_har(str(out_har))
    print(f"[writeback] {len(kernel_keys)} kernels, {len(bias_keys)} biases -> {out_har}", flush=True)


def compare(source_params, written_params, targets, output_layer: str) -> list[str]:
    """Integer parameters must equal the target or the source. The f_* arrays are float encodings; the accumulator
    zero points among them move with the kernels (and are compensated by the biases), so only those of the output
    layer, which dequantize the logits, are compared."""
    problems = []
    if set(source_params.files) != set(written_params):
        problems.append(f"parameter sets differ: {sorted(set(source_params.files) ^ set(written_params))[:6]}")
    for key in source_params.files:
        if key not in written_params:
            continue
        if "|f_" in key and not key.startswith(f"{output_layer}/"):
            continue
        want = targets[key] if key in targets else source_params[key]
        got = written_params[key]
        if np.shape(want) != np.shape(got) or not np.array_equal(np.asarray(want), np.asarray(got)):
            where = "target" if key in targets else "unchanged"
            count = int((np.asarray(want) != np.asarray(got)).sum()) if np.shape(want) == np.shape(got) else -1
            problems.append(f"{key} ({where}): {count} elements differ")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--har", type=Path, required=True, help="source quantized HAR")
    parser.add_argument("--source-capture", type=Path, required=True, help="capture of the source HAR (capture.py)")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--targets", type=Path, help="npz of kernel and bias targets")
    target.add_argument("--perturb", type=float, help="fraction of kernel and bias integers to move by +-1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-har", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()

    source_params = np.load(args.source_capture / "params.npz")
    if args.perturb is not None:
        targets = perturbed_targets(source_params, args.perturb, args.seed)
        moved = sum(int((targets[k] != source_params[k]).sum()) for k in targets)
        print(f"[writeback] perturbed {moved} integers in {len(targets)} arrays", flush=True)
    else:
        loaded = np.load(args.targets)
        targets = {k: loaded[k].astype(np.int64) for k in writable(loaded.files)}
    write(args.har, targets, args.out_har)

    images = np.load(args.source_capture / "images.npy").astype(np.float32)
    graph, params, tensors, logits = capture.run_capture(args.out_har, images, args.batch, record_op_tensors=False)
    capture_dir = args.out_har.parent / "capture"
    graph.update(count=len(images), source=f"images of {args.source_capture}")
    capture.save_capture(capture_dir, graph, params, tensors, images, logits)
    np.savez(args.out_har.parent / "targets.npz", **targets)
    (output_layer,) = [layer["name"] for layer in graph["layers"] if layer["hn_type"] == "output_layer"]
    problems = compare(source_params, params, targets, output_layer)
    source_logits = np.load(args.source_capture / "logits.npy")
    changed = not np.array_equal(source_logits, logits)
    report = {"targets": len(targets), "problems": problems, "logits_changed": changed,
              "max_abs_logit_change": float(np.abs(source_logits - logits).max())}
    (args.out_har.parent / "writeback_report.json").write_text(json.dumps(report, indent=1))
    for line in problems[:40]:
        print(f"  {line}")
    print(f"[writeback] {'PASS' if not problems else f'FAIL: {len(problems)} arrays'}; HSim logits "
          f"{'changed' if changed else 'unchanged'} (max |diff| {report['max_abs_logit_change']:g})", flush=True)
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
