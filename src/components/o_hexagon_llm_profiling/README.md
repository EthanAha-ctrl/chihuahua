# o：Hexagon v68 NPU 上的语言模型

本组件在 Thundercomm RUBIK Pi 3（Qualcomm QCS6490，Hexagon v68 HTP）上经 QNN 部署小型语言模型与音频编码器，目标是在不占用小脑 MLP 所需 CPU 时间的前提下，让机体上的语言模型可用、可训练。

对象模型为 Gemma 3 270M、LFM2.5-230M 与 Qwen2.5-0.5B。

## 子组件

| 子组件 | 目录                                                           | 内容                                                                                          | 依赖               | 状态                                                                                            | 完成判据                                                                   |
| --- | ------------------------------------------------------------ | ------------------------------------------------------------------------------------------- | ---------------- | --------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| o1  | [`o1_profiling`](o1_profiling/README.md)                     | 三个模型在 v68 HTP 上的自建路径与速度测量：AR-128 的 prefill 图、AR-1 的 decode 图、经 Genie 的端到端运行                 | —                | 进行中：Gemma 3 270M 与 LFM2.5-230M 的自建 prefill 已测；Qwen2.5-0.5B 的自建路径未打通；三个模型的自建 decode 图与端到端运行均未做 | 三个模型均有自建 context binary，并在板上实测单块 prefill 时间、端到端 TTFT、decode 速率与 CPU 占用 |
| o2  | [`o2_cpu_offload`](o2_cpu_offload/README.md)                 | 把 CPU 负载移到 Adreno GPU，试验 NPU 与 GPU 分层执行并重新 profile                                          | o1               | 未开始                                                                                           | LLM 运行时固定节拍控制环的周期抖动与 CPU 占用                                            |
| o3  | [`o3_audio_encoder`](o3_audio_encoder/README.md)             | 音频特征提取模型（如 Whisper encoder）在 HTP 上的部署与测量                                                    | o1、o2            | 未开始                                                                                           | 全图运行于 HTP，每 30 s 音频的编码时间与 CPU 占用，量化后特征与浮点的一致性                          |
| o4  | [`o4_integer_replica_qat`](o4_integer_replica_qat/README.md) | 以 PyTorch 或 ONNX 重建片上执行的模型（语言模型与音频编码器），使用与片上相同的 scale、offset 与位宽，再在其上做 QAT；o1 遗留的量化输出失真在此解决 | o1、o2、o3         | 未开始                                                                                           | 复刻模型与 x86 HTP 模拟器及板端输出的 top-1 一致率；QAT 后相对 float32 的困惑度                 |
| o5  | [`o5_pretrain`](o5_pretrain/README.md)                       | 在 o4 的结构上重新预训练三个语言模型                                                                        | o3、o4            | 未开始                                                                                           | 定点模型的困惑度达到或优于 QAT 结果                                                   |
| o6  | [`o6_dual_model`](o6_dual_model/README.md)                   | 两个约 200M 的模型同时驻留 HTP，承担不同任务                                                                 | o1、o2；输出可用性依赖 o4 | 未开始                                                                                           | 两模型并发时各自的 TTFT、decode 速率与内存，相对单模型的退化量                                  |

