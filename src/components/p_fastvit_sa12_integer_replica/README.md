# p：fastvit_sa12 整数模型复刻

**摘要** 本组件在 NVIDIA GPU 上复刻 `fastvit_sa12` 在 Hailo-8 上执行的量化整数模型，结构与片上模型逐层相同；随后在该结构上训练自有参数，并把训练所得的整数参数送回 Hailo-8。编译产物来自组件 f。§1 为参数上片路径的调研；§2–§4 为已实现的 P1–P3：自 DFC 位精确仿真器截取整数参数与中间张量，以 PyTorch 逐位复刻，并把整数参数写回 HAR。训练（P4）与上片验证（P5）尚未开始。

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

本组件采用路径 B，参照对象为 DFC 3.34 自带的位精确仿真器（acceleras 的 `InferenceContext.SDK_BIT_EXACT`，以下记作 HSim）。[4] 仅作阅读参考，未复制其代码（该仓库无许可证）。

## 2. 参照仿真器：HSim 的执行条件

HSim 的结果依赖执行设备与执行模式。以组件 f 的量化 HAR 与同一组 Imagenette 验证图像测得：

| 设备与模式 | batch 1 | batch 2 | batch 8 |
| --- | --- | --- | --- |
| GPU，graph 模式 | 错误 | 错误 | 错误 |
| GPU，eager 模式 | 正确 | 正确 | 部分图像结果损坏 |
| CPU（`CUDA_VISIBLE_DEVICES=-1`），eager 模式 | 正确 | 正确 | 正确 |

此处「正确」指与 CPU batch 1 逐位相同；CPU 上多次运行结果确定。GPU 上的错误随 batch 增大而出现，形态与默认 CUDA stream 上的竞争一致，但具体成因就不知道了。另外，`SDK_QUANTIZED`（浮点模拟量化）与 HSim 的逐层相关系数自 0.998 逐层衰减至约 0.88；DFC 的 AdaRound 优化的是前者。因此本组件以 CPU eager 模式下的 HSim 为唯一整数参照，[capture.py](capture.py) 在检测到可见 GPU 时拒绝运行。

## 3. 整数复刻（P1、P2）

### 3.1 截取

[capture.py](capture.py) 在 HSim 上运行量化 HAR，挂钩 `BaseHailoLayer.call` 与各原子算子的 `_bit_exact_run`，记录：

- 图结构：95 层的类型、输入输出连接及每层的原子算子序列；
- 参数：1337 个数组，含整数 kernel、bias、移位量、APU 分段线性激活表、饱和位宽及 f 前缀的浮点编码（scale、zero point）；
- 张量：各层（可选各算子）的整数输入与输出，以及输出层反量化后的 logits。

95 层全部为 `a8_w8_a8`，共涉及 16 类原子算子：ConvStripped、AddBias、Activation、Passthru、ElementwiseAdd、ElementwiseAddDirect、ElementwiseSubDirect、Matmul、ReduceMax、ReduceSum、MockConv、ElementwiseMult、AvgPool、Flatten、ResizeNearestNeighbor、SpatialReshape。

### 3.2 算子语义

[intops.py](intops.py) 以 PyTorch 实现上述算子，[replica.py](replica.py) 按拓扑序组装为整网。与位精确相关的语义要点如下：

| 环节 | HSim 行为 | 复刻方式 |
| --- | --- | --- |
| 卷积乘积 | 每个乘积先按 `pre_acc_shift`（1–3 位）做半偶舍入，再求和 | 记 $p$ 为乘积，$s$ 为移位量，舍入误差 $d$ 只依赖 $p \bmod 2^{s+1}$；以 float64 计算 $(\sum p - \sum d)/2^s$，其中 $\sum d$ 由余数指示卷积得到 |
| 累加器 | 求和结果按 16 位有符号数回绕 | `wrap` 到 $[-2^{15}, 2^{15})$ |
| 分组卷积 | conv7、13、27、37 为 64–512 组的分组卷积 | `groups` 参数 |
| 移位舍入 | 只对被舍弃的高 $N$ 位做半偶舍入：默认 $N=3$，APU 第一级 $N=6$，APU 末级 $N$ 等于 final shift | `bankers_shift(value, shift, rounding_bits)` |
| 饱和 | 可选回绕后截断，下界 $-2^{b-1}$（对称时 $+1$） | `saturate` |
| ReduceSum | kernel（$-8$）经张量的 `__rmul__` 实际作用于输入 | 显式乘 kernel |
| Matmul | 转置路径带 zero point 补偿，非转置路径（matmul2、matmul4）不带 | 一般化的转置与补偿开关 |
| ElementwiseMult | 浮点路径 | float32 计算后 `quantize` |

### 3.3 验证

[verify.py](verify.py) 在 GPU 上运行复刻（关闭 TF32），与 HSim 截取逐位比较，任一差异即以状态 1 退出：

| 检查 | 内容 |
| --- | --- |
| ops | 每个原子算子在 HSim 输入下的输出 |
| T1 | 每层在 HSim 输入下的输出 |
| T2 | 自 uint8 图像起整网串联的各层输出与 logits |
| T3 | batch 1 逐张运行与整批运行的结果 |

三组截取全部通过：Imagenette 验证图像 2 张（含算子张量）、64 张（seed 7，仅层张量）、均匀噪声图像 4 张。64 张图像的 T2 在 GPU 上耗时 10.1 s，HSim 在 CPU 上截取同一批需 110 s。

## 4. 整数参数写回（P3）

### 4.1 写回路径

[writeback.py](writeback.py) 沿用 `set_keras_model` 的内部路径：

1. 以 `SDK_QUANTIZED` 构建 acceleras 模型，令浮点 kernel $=(q-z)\cdot s_k$，其中 $q$ 为目标整数、$z$ 与 $s_k$ 为 kernel 的 zero point 与 scale；
2. 重新执行 `enforce_internal_encoding`，因为下游 zero point 由未取整的浮点 kernel 与 scale 传播得到；
3. 令浮点 bias $=(b + z_{in} - z_{out})\cdot s_{out}$；
4. `export_acceleras()` 写回 `HAILO_OPTIMIZED`，`export_hw_params()` 写回 `TRANSLATED`，保存 HAR。

可写回的层限于含 `conv_op` 的 71 层（kernel 与 bias 共 142 个数组）。avgpool 层的 bias 须为标量，不在可写范围内。

HSim 读取的是 `TRANSLATED` 的 `<layer>/bias:0`。对 71 层中的 59 层，导出值直接等于目标；其余 12 个 conv&add 层（conv10、12、16、18、20、22、24、26 等）在第一次 `export_hw_params()` 时整体偏移一个层内常数（如 conv26 为 $-47$），第二次导出偏移反号，第三次归零。writeback.py 因此以导出的 `bias:0` 与目标之差迭代补偿，至多 4 轮。以 `SDK_QUANTIZED` 重建模型回读 bias 会掩盖这一偏移，不能作为判据。

### 4.2 结果

写回后以 HSim 重新截取，与目标逐位比较。比较范围为全部整数参数及输出层的浮点编码；中间层累加器的 zero point 随 kernel 变化，并已由 bias 补偿，不作比较。

| 试验 | 改动 | 参数比较 | HSim logits | 复刻 T1–T3 |
| --- | --- | --- | --- | --- |
| 原样写回 | 无 | 1337 个数组逐位相同 | 不变 | 通过 |
| 扰动写回（seed 5） | 2% 的 kernel 与 bias 整数移动 $\pm1$（kernel 以 $2^{wps}$ 为单位且不出 int8），共 231241 个 | 142 个目标数组逐位等于目标，其余不变 | 最大变化 13.82 | 通过 |

扰动试验说明写回路径能精确落下任意整数参数，且复刻在参数改变后仍与 HSim 逐位一致。


## 参考

1. [Deploying an externally QAT-trained ONNX Q/DQ model on Hailo-8](https://community.hailo.ai/t/deploying-an-externally-qat-trained-onnx-q-dq-model-on-hailo-8/19782)，Hailo Community。
2. [QAT model to HEF](https://community.hailo.ai/t/qat-model-to-hef/13276)，Hailo Community。
3. [hailo-ai/hailort](https://github.com/hailo-ai/hailort)，`hailort/libhailort/hef.proto`、`hailort/libhailort/src/hef/`。
4. [Kostovite/hailo8-toolkit](https://github.com/Kostovite/hailo8-toolkit)，`hailo8-exact-qat/hailoqat/writeback.py`。
5. [Accuracy degradation after quantization for Hailo HW](https://community.hailo.ai/t/accuracy-degradation-after-quantization-for-hailo-hw/50)，Hailo Community。
6. [Can DFC compile ONNX model trained with QAT from PyTorch](https://community.hailo.ai/t/can-dfc-oompile-onnx-model-trained-with-qat-from-pytorch/2971)，Hailo Community。
