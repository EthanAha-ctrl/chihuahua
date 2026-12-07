"""Smoke test of the ONNX Runtime QNN execution provider on the Hexagon v68 HTP.

Builds a two-layer MatMul network, quantizes it to QDQ (uint8 activations and weights),
and runs it with CPU fallback disabled. A session that cannot place every node on the
HTP raises, which is the intended failure mode.
"""

import pathlib
import sys

import numpy as np
import onnx
import onnxruntime as ort
import onnxruntime_qnn
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static

work = pathlib.Path(sys.argv[1])
work.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
w1 = rng.standard_normal((64, 128)).astype(np.float32) * 0.1
w2 = rng.standard_normal((128, 32)).astype(np.float32) * 0.1
graph = helper.make_graph(
    [
        helper.make_node("MatMul", ["x", "w1"], ["h"]),
        helper.make_node("Relu", ["h"], ["r"]),
        helper.make_node("MatMul", ["r", "w2"], ["y"]),
    ],
    "smoke",
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 64])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 32])],
    [numpy_helper.from_array(w1, "w1"), numpy_helper.from_array(w2, "w2")],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
onnx.save(model, work / "smoke_fp32.onnx")


class Reader(CalibrationDataReader):
    def __init__(self):
        self.items = iter([{"x": rng.standard_normal((1, 64)).astype(np.float32)} for _ in range(16)])

    def get_next(self):
        return next(self.items, None)


quantize_static(
    str(work / "smoke_fp32.onnx"),
    str(work / "smoke_qdq.onnx"),
    Reader(),
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QUInt8,
)

ort.register_execution_provider_library("QNNExecutionProvider", onnxruntime_qnn.get_library_path())
device = next(d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider" and d.device.type == ort.OrtHardwareDeviceType.NPU)
options = ort.SessionOptions()
options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
options.add_provider_for_devices([device], {"backend_path": onnxruntime_qnn.get_qnn_htp_path()})
session = ort.InferenceSession(str(work / "smoke_qdq.onnx"), sess_options=options)
x = rng.standard_normal((1, 64)).astype(np.float32)
y_htp = session.run(None, {"x": x})[0]
# Reference: the same QDQ model on the CPU EP, so that quantization error cancels out.
y_cpu = ort.InferenceSession(str(work / "smoke_qdq.onnx"), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
y_fp = np.maximum(x @ w1, 0) @ w2
scale = float(np.abs(y_cpu).max())
err_cpu = float(np.abs(y_htp - y_cpu).max() / scale)
err_fp = float(np.abs(y_htp - y_fp).max() / scale)
print({"providers": session.get_providers(), "htp_vs_cpu_qdq": err_cpu, "htp_vs_fp32": err_fp})
if err_cpu > 0.02:
    raise SystemExit(f"FATAL HTP output deviates from the CPU QDQ reference: {err_cpu}")
