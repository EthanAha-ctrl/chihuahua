"""Static full-integer quantization of the float TFLite graph with ai-edge-quantizer (path 8b).

Recipe: int16 activations and int8 channelwise weights for every supported op, MinMax over
the shared calibration samples (dump_calibration.py). With --kv8 the BATCH_MATMULs, which in
the graph of tf_smollm2.py are exactly the attention products of two activations, take int8
activations: v68 has no 16 x 16 MatMul. All projections are FULLY_CONNECTED (16 x 8 kernel).

Usage: quantize_tflite.py FLOAT.tflite CALIB.npz OUT.tflite [--kv8]
"""

import argparse
import collections
import pathlib

import numpy as np
from ai_edge_quantizer import qtyping, quantizer


def load_samples(path: pathlib.Path) -> list[dict[str, np.ndarray]]:
    data = np.load(path)
    items: dict[int, dict[str, np.ndarray]] = collections.defaultdict(dict)
    for key in data.files:
        i, name = key.split("/", 1)
        items[int(i)][name] = data[key]
    return [items[i] for i in sorted(items)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("float_tflite", type=pathlib.Path)
    ap.add_argument("calib", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--kv8", action="store_true",
                    help="int8 attention inside an int16 graph; LiteRT cannot prepare it (no int8->int16 QUANTIZE)")
    ap.add_argument("--act-bits", type=int, choices=[8, 16], default=16)
    args = ap.parse_args()
    qt = quantizer.Quantizer(str(args.float_tflite))
    qt.add_static_config(".*", qtyping.TFLOperationName.ALL_SUPPORTED, activation_num_bits=args.act_bits, weight_num_bits=8)
    if args.kv8:
        qt.add_static_config(".*", qtyping.TFLOperationName.BATCH_MATMUL, activation_num_bits=8, weight_num_bits=8)
    calib = qt.calibrate({"serving_default": load_samples(args.calib)})
    result = qt.quantize(calib)
    result.export_model(str(args.out), overwrite=True)
    print({"out": str(args.out), "bytes": args.out.stat().st_size, "kv8": args.kv8})


if __name__ == "__main__":
    main()
