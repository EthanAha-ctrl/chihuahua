 # o4：片上模型的复刻与 QAT

组件 o 的第四个子组件，总览见[上级 README](../README.md)。状态：未开始。

## 1. 范围

以 PyTorch 或 ONNX 重建 HTP 上执行的模型，使用与片上相同的 scale、offset 与位宽，使其可在 NVIDIA GPU 上运行；随后在该结构上做 QAT，使训练所得模型与片上模型一致。对象为三个语言模型与 o3 的音频编码器。o1 遗留的量化输出失真（Gemma 3 270M 的 top-1 一致率 26 %，LFM2.5-230M 为 55 %）在此解决。

依赖：o1（自建图与 context binary）；o2（NPU 与 GPU 的层划分决定复刻对象）；o3（音频编码器）。

## 2. 要点

- 同类工作见组件 p（`fastvit_sa12` 在 Hailo-8 上的整数复刻）。QAIRT 接受外部给定的 encoding，o1 已以 overrides 固定过 KV cache、RoPE 表与 mask 的范围，训练所得参数上片有官方支持的路径。
- HTP 的舍入与饱和规则没有公开文档，复刻以 x86 HTP 模拟器为参照逐层比对；能否做到逐位一致就不知道了。

## 3. 完成判据

复刻模型与 x86 HTP 模拟器及板端输出的 top-1 一致率；QAT 后相对 float32 的困惑度。
