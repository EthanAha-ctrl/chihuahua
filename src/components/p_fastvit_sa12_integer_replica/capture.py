"""Stage P1: capture the integer model that Hailo's bit-exact emulator (HSim) runs for a quantized HAR.

For every layer of the HAR this records the op graph of the layer, the integer parameters of every atomic op
(kernels, biases, shifts, activation-unit tables, rounding and saturation elements), and, for a few images, the
integer inputs and outputs of every layer and every atomic op. These are the ground truth that the PyTorch replica
(replica.py) must reproduce bit for bit.

HSim runs on the CPU only. On the GPU its results depend on the execution mode and the batch size: in graph mode
every output is wrong, and in eager mode batch 8 corrupts some images; the CPU results are reproducible and equal
to the eager GPU results at batch 1. Any visible GPU therefore stops the run.

Run inside the DFC environment of component f (source ../f_inference_engine_trial_compile/.venv/bin/activate):

    python capture.py \
        --har ../../../artifacts/f/fastvit_sa12_official/fastvit_sa12.quantized.har \
        --images-dir ../../../artifacts/imagenette2-320/val --count 4 \
        --out ../../../artifacts/p/capture_val4
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # before TensorFlow is imported; see the module docstring

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

COMPONENT_F = Path(__file__).resolve().parents[1] / "f_inference_engine_trial_compile"
sys.path.insert(0, str(COMPONENT_F))
from trial_compile import load_calibration_set  # noqa: E402  (component f: Model Zoo preprocessing)


def to_np(value) -> np.ndarray:
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value)


def to_int(value, what: str) -> np.ndarray:
    array = to_np(value).astype(np.float64)
    rounded = np.rint(array)
    if not np.array_equal(array, rounded):
        raise SystemExit(f"{what}: expected integers, max deviation {np.abs(array - rounded).max()}")
    return rounded.astype(np.int64)


def lossy(element) -> dict:
    """Describe a lossy element: its class and, for quantizing elements, bit width, sign, wraparound, symmetry."""
    info = {"kind": type(element).__name__}
    for attr in ("bits", "signed", "wraparound", "symmetric"):
        if hasattr(element, attr):
            value = getattr(element, attr)
            info[attr] = None if value is None else (bool(value) if isinstance(value, (bool, np.bool_)) else int(value))
    return info


def scalars(obj) -> dict:
    """JSON-friendly scalar attributes of an op, kept for inspection of flags that the replica may depend on."""
    out = {}
    for key, value in vars(obj).items():
        if isinstance(value, (bool, int, float, str, np.integer, np.floating, np.bool_)):
            out[key] = value.item() if hasattr(value, "item") else value
        elif isinstance(value, (list, tuple)) and len(value) <= 16 and all(
                isinstance(v, (bool, int, float, str, list, tuple)) for v in value):
            out[key] = json.loads(json.dumps(value, default=str))
        elif hasattr(value, "value") and isinstance(getattr(value, "value"), str):  # enums
            out[key] = value.value
    return out


def same_padding(op, input_shape) -> list[int]:
    """Begin/end padding of height and width as handle_padding applies it, after the stride-align swap."""
    from hailo_model_optimization.acceleras.atomic_ops._misc_internals import get_tf_same_padding
    from hailo_model_optimization.acceleras.utils.acceleras_definitions import PaddingType, StrideAlignType

    if op.padding == PaddingType.VALID:
        return [0, 0, 0, 0]
    if op.padding != PaddingType.SAME:
        raise SystemExit(f"{op.full_name}: unsupported padding {op.padding}")
    dilation = getattr(op, "dilation_rate", (1, 1))
    pb_h, pe_h, pb_w, pe_w = get_tf_same_padding(dilation, *input_shape[1:3], *op.kernel_size, *op.strides)
    if op.stride_align == StrideAlignType.NW:
        pb_h, pe_h, pb_w, pe_w = pe_h, pb_h, pe_w, pb_w
    elif op.stride_align != StrideAlignType.SE:
        raise SystemExit(f"{op.full_name}: unsupported stride align {op.stride_align}")
    return [int(pb_h), int(pe_h), int(pb_w), int(pe_w)]


def op_params(op, input_shapes) -> tuple[dict, dict]:
    """Integer parameters (arrays) and configuration (JSON) of one atomic op, as its call_bit_exact uses them."""
    kind = type(op).__name__
    arrays: dict[str, np.ndarray] = {}
    config: dict = {"class": kind, "attrs": scalars(op),
                    "input_lossy": [lossy(e) for e in op.input_lossy_elements],
                    "output_lossy": [lossy(e) for e in op.output_lossy_elements],
                    "input_shapes": [list(s) for s in input_shapes]}
    if kind == "ConvStrippedOp":
        quant_kernel = op.get_quant_kernel(training=False)
        kernel = (to_np(quant_kernel) - to_np(op.zp_kernel)) * 2.0 ** float(to_np(op.weight_placement_shift))
        arrays["kernel"] = to_int(kernel, f"{op.full_name} kernel")
        arrays["padding_value"] = to_int(op.padding_const_value_q, f"{op.full_name} padding value")
        config.update(pre_acc_shift=int(to_np(op.pre_acc_shift)), strides=list(op.strides),
                      dilation=list(op.dilation_rate), pads=same_padding(op, input_shapes[0]),
                      depthwise=bool(op.is_depthwise), groups=int(op.groups),
                      group_sizes=[int(g) for g in op.group_sizes],
                      spatial_flatten_output=bool(op.spatial_flatten_output),
                      force_zero_output=bool(op._force_zero_output_when_quant),
                      accumulator=lossy(op.output_lossy_element))
    elif kind == "AddBiasOp":
        bias = op.weight_lossy_elements.bias_decompose(op.encode_bias(), training=False)
        arrays["bias"] = to_int(bias, f"{op.full_name} bias")
        config.update(precision_split_zp=bool(op._precision_split_zp))
    elif kind == "ActivationOp":
        w = op.weight_lossy_elements
        arrays["mantissa"] = to_int(w.mantissa(op.mantissas_candidate), f"{op.full_name} mantissa")
        arrays["shift"] = -(to_int(op.exponents, "exponents") + to_int(op.shift_data, "shift data"))
        arrays["offset"] = to_int(op.real_offsets, f"{op.full_name} offsets")
        arrays["threshold"] = to_np(op.acc_thresholds).astype(np.float64)
        config.update(final_shift=int(to_np(op.apu_final_shift)), mantissa_signed=bool(w.mantissa.signed),
                      clip1=lossy(w.clip1), clip2=lossy(w.clip2), activation=str(op.act_name.value))
    elif kind == "ElementwiseAddOp":
        config.update(elwa_factor=to_np(op.elwa_factor).tolist(), pre_acc_shift=int(to_np(op.pre_acc_shift)),
                      elwa_feed_repeat=to_np(op.elwa_feed_repeat).tolist(), bit_exact=bool(op.bit_exact))
    elif kind in ("ElementwiseAddDirectOp", "ElementwiseSubDirectOp"):
        arrays["kernel"] = to_int(op.get_quant_kernel(training=False), f"{op.full_name} kernel")
        config.update(pre_acc_shift=int(to_np(op.pre_acc_shift)), input_repeats=op.input_repeats,
                      input_tiles=op.input_tiles)
    elif kind == "MatmulOp":
        config.update(groups=int(op.groups), transpose=bool(op._transpose_matmul_input),
                      zp_comp_added=bool(op._zp_comp_added), zp_comp_rank=int(op.zp_comp_rank),
                      input_windows=list(op._input_windows), input_tiles=op._input_tiles,
                      shift=int(to_np(op._multiplier_shift)), feed_repeat=to_np(op.feed_repeat).tolist(),
                      use_hsim=bool(op.BIT_EXACT_USE_HSIM), bit_exact=bool(op.bit_exact))
        arrays["input_zero_point"] = to_np(op.input_zero_points[0]).astype(np.float64)
    elif kind == "ReduceMaxOp":
        config.update(groups=int(op._groups), reduce_axes=list(op._reduce_axes))
    elif kind == "ReduceSumOp":
        arrays["kernel"] = to_int(op.kernel_q, f"{op.full_name} kernel")
        config.update(groups=int(op._groups), height_groups=int(op._height_groups),
                      reduce_axes=list(op._reduce_axes), pre_acc_shift=int(to_np(op.pre_acc_shift)),
                      bit_exact=bool(op.bit_exact))
    elif kind == "MockConvOp":
        arrays["kernel"] = to_int(op.get_quant_kernel(training=False), f"{op.full_name} kernel")
        config.update(pre_acc_shift=int(to_np(op.pre_acc_shift)))
    elif kind == "ElementwiseMultOp":
        config.update(shift=int(to_np(op._multiplier_shift)), input_repeats=op.input_repeats,
                      input_tiles=op.input_tiles)
    elif kind == "AvgPoolOp":
        arrays["kernel"] = to_int(op.get_quant_kernel(training=False), f"{op.full_name} kernel")
        arrays["padding_value"] = to_int(op.padding_const_value_q, f"{op.full_name} padding value")
        config.update(kernel_size=list(op.kernel_size), strides=list(op.strides),
                      pads=same_padding(op, input_shapes[0]), pre_acc_shift=int(to_np(op.pre_acc_shift)),
                      bit_exact=bool(op.bit_exact))
    elif kind == "ResizeNearestNeighborOp":
        config.update(h_ratios=[float(r) for r in op._h_ratios], w_ratios=[float(r) for r in op._w_ratios],
                      f_ratios=[float(r) for r in op._f_ratios])
    elif kind == "SpatialReshapeOp":
        config.update(sizes=list(op.spatial_reshape_sizes), input_windows=list(op.input_windows),
                      output_windows=list(op.output_windows))
    elif kind not in ("PassthruOp", "FlattenOp"):
        raise SystemExit(f"{op.full_name}: atomic op {kind} has no parameter extractor")
    # Output encoding (native = (q - zero point) * scale); float arrays carry the prefix f_.
    arrays["f_output_scale"] = to_np(op.output_scale).astype(np.float64)
    arrays["f_output_zero_point"] = to_np(op.output_zero_point).astype(np.float64)
    return arrays, config


def run_capture(har: Path, images: np.ndarray, batch: int, record_op_tensors: bool):
    """Run HSim (SDK_BIT_EXACT, CPU) on images; return (graph, params, tensors, logits) as written by main()."""
    import tensorflow as tf

    if tf.config.list_physical_devices("GPU"):
        raise SystemExit("a GPU is visible to TensorFlow; HSim must run on the CPU (see the module docstring)")
    tf.config.run_functions_eagerly(True)  # the hooks below read tensor values
    from hailo_model_optimization.acceleras.atomic_ops.base_atomic_op import BaseAtomicOp
    from hailo_model_optimization.acceleras.hailo_layers.base_hailo_layer import BaseHailoLayer
    from hailo_sdk_client import ClientRunner, InferenceContext

    runner = ClientRunner(har=str(har))
    hn = runner.get_hn_dict()
    output_layers = {name for name, layer in hn["layers"].items() if layer["type"] == "output_layer"}

    layers: dict[str, object] = {}
    layer_io: dict[str, dict[str, list]] = {}
    ops: dict[str, object] = {}
    op_io: dict[str, dict[str, list]] = {}
    op_shapes: dict[str, list] = {}

    original_layer_call = BaseHailoLayer.call
    original_bit_exact_run = BaseAtomicOp._bit_exact_run

    def layer_call(self, inputs, *rest, **kwargs):
        outputs = original_layer_call(self, inputs, *rest, **kwargs)
        layers[self.full_name] = self
        record = layer_io.setdefault(self.full_name, {"in": [], "out": []})
        ins = inputs if isinstance(inputs, (list, tuple)) else [inputs]
        outs = outputs if isinstance(outputs, (list, tuple)) else [outputs]
        # The output layer emits dequantized values; every other layer tensor is integer, which to_int checks.
        record["in"].append([to_int(x, f"{self.full_name} input") for x in ins])
        record["out"].append([to_np(x).astype(np.float64) if self.full_name in output_layers
                              else to_int(x, f"{self.full_name} output") for x in outs])
        return outputs

    def bit_exact_run(self, inputs, training, **kwargs):
        # Same steps as BaseAtomicOp._bit_exact_run, with the integer tensors recorded in between.
        inputs_num = self._to_numeric(inputs, training=training)
        inputs_num = [tf.cast(x, self.INT_TYPE_TF) for x in inputs_num]
        if record_op_tensors:
            record = op_io.setdefault(self.full_name, {"raw_in": [], "in": [], "out": []})
            record["raw_in"].append([to_np(x) for x in inputs])
            record["in"].append([to_int(x, f"{self.full_name} input") for x in inputs_num])
        outputs = self.call_bit_exact(inputs_num, training=training, **kwargs)
        outputs = outputs if isinstance(outputs, list) else [outputs]
        if record_op_tensors:
            record["out"].append([to_int(x, f"{self.full_name} output") for x in outputs])
        ops[self.full_name] = self
        op_shapes[self.full_name] = [list(x.shape) for x in inputs]
        return self._from_numeric(outputs, should_quant=False, training=training)

    BaseHailoLayer.call = layer_call
    BaseAtomicOp._bit_exact_run = bit_exact_run
    start = time.time()
    try:
        with runner.infer_context(InferenceContext.SDK_BIT_EXACT) as context:
            logits = np.asarray(runner.infer(context, images, batch_size=batch))
    finally:
        BaseHailoLayer.call = original_layer_call
        BaseAtomicOp._bit_exact_run = original_bit_exact_run
    print(f"[capture] bit-exact inference of {len(images)} images: {time.time() - start:.0f} s", flush=True)

    graph = {"har": str(har), "layers": []}
    params: dict[str, np.ndarray] = {}
    for lname in hn["layers"]:
        if lname not in layers:
            raise SystemExit(f"layer {lname} of the HN was not executed")
        flow = layers[lname]._layer_flow
        entry = {"name": lname, "class": type(layers[lname]).__name__, "hn_type": hn["layers"][lname]["type"],
                 "hn_inputs": hn["layers"][lname].get("input", []), "flow_inputs": list(flow.get_inputs()),
                 "flow_outputs": {o: flow.predecessors_sorted(o) for o in flow.get_outputs()}, "ops": []}
        for op_name in flow.toposort_ops():
            op = flow.get_op(op_name)
            if op.full_name not in ops:
                raise SystemExit(f"{op.full_name} ({type(op).__name__}) did not run _bit_exact_run")
            arrays, config = op_params(op, op_shapes[op.full_name])
            config["name"] = op.full_name
            config["preds"] = flow.predecessors_sorted(op_name)
            entry["ops"].append(config)
            for key, value in arrays.items():
                params[f"{op.full_name}|{key}"] = value
        graph["layers"].append(entry)

    def stack(records):  # per batch lists of per-port arrays -> per-port arrays over all images
        return [np.concatenate([b[i] for b in records]) for i in range(len(records[0]))]

    tensors = {}
    for name, record in layer_io.items():
        for kind in ("in", "out"):
            for port, array in enumerate(stack(record[kind])):
                tensors[f"layer|{name}|{kind}{port}"] = (array.astype(np.float32) if array.dtype == np.float64
                                                         else array.astype(np.int32))
    for name, record in op_io.items():
        for kind in ("raw_in", "in", "out"):
            for port, array in enumerate(stack(record[kind])):
                tensors[f"op|{name}|{kind}{port}"] = (array.astype(np.float32) if kind == "raw_in"
                                                      else array.astype(np.int32))
    return graph, params, tensors, logits


def save_capture(out: Path, graph, params, tensors, images, logits) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "graph.json").write_text(json.dumps(graph, indent=1, default=str))
    np.savez(out / "params.npz", **params)
    np.save(out / "images.npy", images.astype(np.uint8))
    np.save(out / "logits.npy", logits)
    np.savez(out / "tensors.npz", **tensors)
    print(f"[capture] {len(graph['layers'])} layers, {len(params)} parameter arrays, {len(tensors)} tensors "
          f"-> {out}", flush=True)


def make_images(images_dir: Path | None, noise: bool, count: int, side: int, seed: int) -> np.ndarray:
    if noise:
        return np.random.default_rng(seed).integers(0, 256, (count, side, side, 3)).astype(np.float32)
    return load_calibration_set(images_dir, count, side, seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--har", type=Path, required=True, help="quantized HAR (output of component f, optimize)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images-dir", type=Path, help="images, preprocessed as for calibration (component f)")
    source.add_argument("--noise", action="store_true",
                        help="uniform random uint8 images, to exercise saturation and wraparound paths")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--input-side", type=int, default=224)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-op-tensors", action="store_true", help="record layer tensors only, not op tensors")
    args = parser.parse_args()

    images = make_images(args.images_dir, args.noise, args.count, args.input_side, args.seed)
    graph, params, tensors, logits = run_capture(args.har, images, args.batch, not args.no_op_tensors)
    graph.update(count=args.count, seed=args.seed, source="noise" if args.noise else str(args.images_dir))
    save_capture(args.out, graph, params, tensors, images, logits)


if __name__ == "__main__":
    main()
