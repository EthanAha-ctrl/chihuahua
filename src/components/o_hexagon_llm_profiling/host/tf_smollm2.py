"""TensorFlow re-implementation of the static row-major SmolLM2 graph, converted to TFLite (path 8b).

Same I/O contract and the same folded, rotated weights as StaticSmolLM2(layout="matmul")
(see dump_weights.py). Written in TensorFlow because the TFLite converter lowers a matmul
with a constant 2-D right operand to FULLY_CONNECTED, which has an int16 x int8 kernel,
whereas onnx2tf emits BATCH_MATMUL, which LiteRT cannot prepare in that type combination.
tf.math.l2_normalize over the last axis lowers to the L2_NORMALIZATION builtin.

The float TFLite graph is checked against the float ONNX graph of the same shape before it
is written; a mismatch stops the script.

Usage: tf_smollm2.py WEIGHTS.npz ONNX_DIR OUT_DIR --ar 1 --cl 1024
"""

import argparse
import json
import pathlib

import numpy as np
import onnxruntime as ort
import tensorflow as tf

MASK_NEG = -50.0


def build(w, cfg: dict, ar: int, cl: int):
    L, H, KV, D, C = cfg["layers"], cfg["heads"], cfg["kv_heads"], cfg["head_dim"], cfg["hidden"]
    group, past = H // KV, cl - ar
    module = tf.Module()
    module.weights_ = {k.replace("/", "_"): tf.Variable(w[k], trainable=False) for k in w.files}
    const = {k: module.weights_[k.replace("/", "_")] for k in w.files}
    spec = [tf.TensorSpec([1, ar], tf.int32, "input_ids"),
            tf.TensorSpec([1, 1, ar, cl], tf.float32, "attention_mask"),
            tf.TensorSpec([1, 1, ar, D // 2], tf.float32, "position_ids_cos"),
            tf.TensorSpec([1, 1, ar, D // 2], tf.float32, "position_ids_sin")]
    for i in range(L):
        spec += [tf.TensorSpec([KV, 1, D, past], tf.float32, f"past_key_{i}_in"),
                 tf.TensorSpec([KV, 1, past, D], tf.float32, f"past_value_{i}_in")]

    def rope(x, cos, sin):  # x [h, N, D]
        a, b = x[..., : D // 2], x[..., D // 2 :]
        return tf.concat([a * cos - b * sin, b * cos + a * sin], axis=-1)

    @tf.function(input_signature=spec)
    def graph(input_ids, attention_mask, position_ids_cos, position_ids_sin, *past):
        x = tf.gather(const["embed"], tf.reshape(input_ids, [-1]))  # [N, C]
        cos = tf.reshape(position_ids_cos, [1, ar, D // 2])
        sin = tf.reshape(position_ids_sin, [1, ar, D // 2])
        mask = tf.reshape(attention_mask, [1, 1, ar, cl])
        out = {}
        for i in range(L):
            h = tf.math.l2_normalize(x, axis=-1)
            q = tf.transpose(tf.reshape(tf.matmul(h, const[f"{i}/wq"]), [ar, H, D]), [1, 0, 2])
            k = tf.transpose(tf.reshape(tf.matmul(h, const[f"{i}/wk"]), [ar, KV, D]), [1, 0, 2])
            v = tf.transpose(tf.reshape(tf.matmul(h, const[f"{i}/wv"]), [ar, KV, D]), [1, 0, 2])
            q, k = rope(q, cos, sin), rope(k, cos, sin)
            q = tf.reshape(tf.matmul(tf.reshape(q, [-1, D]), const["had"]), [H, ar, D])
            k = tf.reshape(tf.matmul(tf.reshape(k, [-1, D]), const["had"]), [KV, ar, D])
            k_out = tf.expand_dims(tf.transpose(k, [0, 2, 1]), 1)  # [KV, 1, D, N]
            v_out = tf.expand_dims(v, 1)  # [KV, 1, N, D]
            k_all = tf.squeeze(tf.concat([past[2 * i], k_out], axis=-1), 1)  # [KV, D, CL]
            v_all = tf.squeeze(tf.concat([past[2 * i + 1], v_out], axis=2), 1)  # [KV, CL, D]
            qg = tf.reshape(q, [KV, group * ar, D])
            s = tf.reshape(tf.matmul(qg, k_all), [KV, group, ar, cl]) + mask
            a = tf.reshape(tf.nn.softmax(s, axis=-1), [KV, group * ar, cl])
            o = tf.reshape(tf.transpose(tf.reshape(tf.matmul(a, v_all), [H, ar, D]), [1, 0, 2]), [ar, C])
            x = x + tf.matmul(o, const[f"{i}/wo"])
            h = tf.math.l2_normalize(x, axis=-1)
            g = tf.matmul(h, const[f"{i}/wg"])
            x = x + tf.matmul(g * tf.sigmoid(g) * tf.matmul(h, const[f"{i}/wu"]), const[f"{i}/wd"])
            out[f"past_key_{i}_out"], out[f"past_value_{i}_out"] = k_out, v_out
        out["logits"] = tf.reshape(tf.matmul(tf.math.l2_normalize(x, axis=-1), const["head"], transpose_b=True), [1, ar, -1])
        return out

    module.graph = graph
    return module


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=pathlib.Path)
    ap.add_argument("onnx_dir", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--ar", type=int, default=1)
    ap.add_argument("--cl", type=int, default=1024)
    ap.add_argument("--calib", type=pathlib.Path, required=True, help="npz from dump_calibration.py, for the check")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    w = np.load(args.weights)
    cfg = json.loads(args.weights.with_suffix(".json").read_text())["config"]
    cfg = {"layers": cfg["layers"], "heads": cfg["heads"], "kv_heads": cfg["kv_heads"], "head_dim": cfg["head_dim"], "hidden": cfg["hidden"]}
    module = build(w, cfg, args.ar, args.cl)
    saved = args.out / f"saved_ar{args.ar}_cl{args.cl}"
    tf.saved_model.save(module, str(saved), signatures={"serving_default": module.graph.get_concrete_function()})
    conv = tf.lite.TFLiteConverter.from_saved_model(str(saved))
    tfl = args.out / f"smollm2_135m_ar{args.ar}_cl{args.cl}_float32.tflite"
    tfl.write_bytes(conv.convert())
    # Check against the float ONNX graph on the first calibration sample.
    data = np.load(args.calib)
    feed = {k.split("/", 1)[1]: data[k] for k in data.files if k.startswith("0/")}
    ref = ort.InferenceSession(str(args.onnx_dir / f"smollm2_135m_ar{args.ar}_cl{args.cl}.onnx"),
                               providers=["CPUExecutionProvider"]).run(None, feed)[0]
    it = tf.lite.Interpreter(model_path=str(tfl))
    got = it.get_signature_runner()(**feed)["logits"]
    err = float(np.abs(got - ref).max() / np.abs(ref).max())
    ops = {}
    for d in it._get_ops_details():
        ops[d["op_name"]] = ops.get(d["op_name"], 0) + 1
    print(json.dumps({"tflite": str(tfl), "logit_rel_err_vs_onnx": err, "ops": ops}))
    if err > 1e-3:
        tfl.unlink()
        raise SystemExit(f"FATAL TFLite graph deviates from ONNX: {err}")


if __name__ == "__main__":
    main()
