# p：fastvit_sa12 整数模型复刻

**摘要** 本组件在 NVIDIA GPU 上复刻 `fastvit_sa12` 在 Hailo-8 上执行的量化整数模型，结构与片上模型逐层相同；随后在该结构上训练自有参数，并把训练所得的整数参数送回 Hailo-8。编译产物来自组件 f。本文目前只记录参数上片路径的调研结果，实现尚未开始。

## 1. 自训练整数参数上片的路径

Hailo Dataflow Compiler（DFC）的常规流程接收浮点 ONNX 与校准集，自行确定各层的 scale、zero point，并做 bias 校正与微调，最后生成 HEF。Hailo 员工在社区论坛表示外部量化不受支持，预量化模型会被重新量化 [1, 2]。绕开这一步有三条路径：

| 路径 | 做法 | 可行性 | 主要障碍 |
| --- | --- | --- | --- |
| A. 直接改 HEF | 解析 protobuf，改写 CCW 数据块，重算校验值 | 容器层面可行：schema 公开，校验只有 MD5、CRC32 或 XXH3，无签名无加密 | 权重字节与层的对应关系没有任何公开资料，需用两组已知权重编译后做差分逆向；数据块里还混有非权重配置 |
| B. HAR 写回再编译 | 用 DFC 私有接口把整数 kernel 与 bias 写入量化后的 HAR（`ParamsKinds.TRANSLATED`），再 `compile()` | 有先例：`Kostovite/hailo8-toolkit` 自述 167 层写回一致，芯片与其执行器 916 页中 908 页逐位相同 | 私有 API，官方不背书；DFC 导出时会重算部分 bias，需迭代补偿；16-bit 的偏置与 kernel 钉不住 |
| C. 官方 QAT | 用 `runner.get_keras_model()` 取出 Keras 量化模型训练，再 `set_keras_model()` | 官方教程存在，标注为 preview，只支持 Keras | 训练的是浮点权重加伪量化，导出时重新编码；训练值能否逐位保留就不知道了 |

各路径的证据来源：

- 路径 A 依据 HailoRT v4.23.0 源码 [3]：`hef_internal.hpp` 的头部结构、`hef.cpp` 的校验逻辑与 `CcwHeader { words_count; address }`、`hef.proto` 的 `ProtoHEFActionWriteDataCcwPtr`。固件闭源，固件侧是否另有校验就不知道了。
- 路径 B 依据第三方项目 `Kostovite/hailo8-toolkit` [4]（DFC 3.33、HailoRT 4.23，建于 2026-11）的代码与自述。其自述没有经过独立复核。
- 路径 C 依据 Hailo 员工的论坛答复 [5, 6]。DFC 文档站须登录，QAT 教程原文没有读到。

## 参考

1. [Deploying an externally QAT-trained ONNX Q/DQ model on Hailo-8](https://community.hailo.ai/t/deploying-an-externally-qat-trained-onnx-q-dq-model-on-hailo-8/19782)，Hailo Community。
2. [QAT model to HEF](https://community.hailo.ai/t/qat-model-to-hef/13276)，Hailo Community。
3. [hailo-ai/hailort](https://github.com/hailo-ai/hailort)，`hailort/libhailort/hef.proto`、`hailort/libhailort/src/hef/`。
4. [Kostovite/hailo8-toolkit](https://github.com/Kostovite/hailo8-toolkit)，`hailo8-exact-qat/hailoqat/writeback.py`。
5. [Accuracy degradation after quantization for Hailo HW](https://community.hailo.ai/t/accuracy-degradation-after-quantization-for-hailo-hw/50)，Hailo Community。
6. [Can DFC compile ONNX model trained with QAT from PyTorch](https://community.hailo.ai/t/can-dfc-oompile-onnx-model-trained-with-qat-from-pytorch/2971)，Hailo Community。
