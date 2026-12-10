# p：regnetx_1.6gf 整数模型复刻

**摘要** 本组件的对象是图像 embedding 骨干在 Hailo-8 上执行的量化整数模型：在 NVIDIA GPU 上以 PyTorch 逐位复刻，结构与片上模型逐层相同，并给出把整数参数送回 Hailo-8 的写回路径。骨干为魔改的 `regnetx_1.6gf`，其选型与在 Hailo-8 上的实测见 §5。§1 至 §4 的方法在此前的骨干 `fastvit_sa12` 上建立并验证，编译产物来自组件 f：§1 说明参数上片的方法；§2 说明整数参照的执行条件；§3 自 DFC 位精确仿真器截取整数参数与中间张量，以 PyTorch 逐位复刻，并写成显式的 `nn.Module`；§4 把整数参数写回 HAR 并编译为 HEF。同一方法在 `regnetx_1.6gf` 上的截取、复刻与验证尚未进行，列于 §5。参数的训练不在本组件范围内。

## 1. 自训练整数参数上片的方法

Hailo Dataflow Compiler（DFC）的常规流程接收浮点 ONNX 与校准集，自行确定各层的 scale、zero point，并做 bias 校正与微调，最后生成 HEF。Hailo 员工在社区论坛表示外部量化不受支持，预量化模型会被重新量化 [1, 2]。

本组件绕开重新量化的方法是 HAR 写回再编译：用 DFC 私有接口把整数 kernel 与 bias 写入量化后的 HAR（`ParamsKinds.TRANSLATED`），再 `compile()`。写回沿用 DFC 3.34 自带的 acceleras 源码中 `set_keras_model` 的内部路径。HAR 一级的可行性由 §4.2 证实：原样写回后全部参数逐位相同，扰动写回后目标参数逐位等于目标；原样写回的 HAR 编译出的 HEF，权重数据块与原 HEF 逐字节相同（§4.3）。该接口是私有 API，官方不背书；DFC 导出时会偏移部分 bias，需迭代补偿（§4.1）。

整数参照为 DFC 3.34 自带的位精确仿真器（acceleras 的 `InferenceContext.SDK_BIT_EXACT`，以下记作 HSim）。

## 2. 参照仿真器：HSim 的执行条件

HSim 的结果依赖执行设备与执行模式。以组件 f 的量化 HAR 与同一组 Imagenette 验证图像测得：

| 设备与模式 | batch 1 | batch 2 | batch 8 |
| --- | --- | --- | --- |
| GPU，graph 模式 | 错误 | 错误 | 错误 |
| GPU，eager 模式 | 正确 | 正确 | 部分图像结果损坏 |
| CPU（`CUDA_VISIBLE_DEVICES=-1`），eager 模式 | 正确 | 正确 | 正确 |

此处「正确」指与 CPU batch 1 逐位相同；CPU 上多次运行结果确定。GPU 上的错误随 batch 增大而出现，形态与默认 CUDA stream 上的竞争一致，但具体成因就不知道了。另外，`SDK_QUANTIZED`（浮点模拟量化）与 HSim 的逐层相关系数自 0.998 逐层衰减至约 0.88；DFC 的 AdaRound 优化的是前者。因此本组件以 CPU eager 模式下的 HSim 为唯一整数参照，[capture.py](capture.py) 在检测到可见 GPU 时拒绝运行。

## 3. `fastvit_sa12` 的整数复刻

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

### 3.4 模块形式

replica.py 是图解释器：读入截取的图，按拓扑序执行。[model.py](model.py) 把同一网络写成显式的 PyTorch 模块 `IntFastViT`，分三级：

| 级别 | 类 | 内容 |
| --- | --- | --- |
| 原子算子 | `IntOp` | intops.py 的一个整数算子，附其配置与整数数组 |
| 层 | `IntConv`、`IntDepthwise`、`IntConvAdd`、`IntDense`、`IntMatmul` 等 17 个 | HN 的一层，即固定次序的若干原子算子 |
| 网络 | `IntFastViT` | 95 层按 stem、四个 stage、head 组织，`forward` 为显式代码 |

95 层的组织如下。DFC 在解析时已把重参数化分支、批归一化与片上归一化各自合并为一层，因此各 block 对应的是片上结构。

| 部分 | 层 | 结构 |
| --- | --- | --- |
| 输入 | input_layer1、normalization1 | 片上归一化为 1×1 深度卷积 |
| stem | conv1、dw1、conv2 | 3×3 步长 2，深度 3×3 步长 2，1×1；输出 56×56×64 |
| stage 1 | dw2–dw5、conv3–conv6 | 2 个 RepMixer block，64 通道 |
| stage 2 | conv7、conv8；dw6–dw9、conv9–conv12 | 下采样（分组 7×7 步长 2，1×1）；2 个 RepMixer block，28×28×128 |
| stage 3 | conv13、conv14；dw10–dw21、conv15–conv26 | 下采样；6 个 RepMixer block，14×14×256 |
| stage 4 | conv27、conv28；dw22；其余 34 层 | 下采样；7×7 深度卷积位置编码；2 个注意力 block，7×7×512 |
| head | conv37、avgpool1、fc1、fc2、resize1、ew_mult1、avgpool2、fc3 | 分组 3×3 扩展至 1024 通道，squeeze-excite，全局平均池化，分类器 |
| 输出 | output_layer1 | 反量化参数的载体 |

各 block 的层构成：

- RepMixer block（4 层）：深度 3×3（重参数化后的 token mixer），随后是 ConvFFN，即深度 7×7、1×1 扩展（GELU）、1×1 投影；投影层为 conv&add，其第二输入是 token mixer 的输出。
- 注意力 block（17 层）：批归一化；特征图与 token 序列之间的两次重排；qkv 投影被 DFC 拆为三个卷积；两次矩阵乘；softmax 展开为 reduce max、带指数表的逐元素减、带倒数表的 reduce sum、逐元素乘四层；1×1 投影；与 block 输入的逐元素加；最后是 ConvFFN。

kernel 与 bias 注册为不求梯度的整数参数，其余数组注册为 buffer，共 1337 个数组，全部进入 `state_dict`。`writeback_targets()` 给出 writeback.py `--targets` 所需的 142 个 kernel 与 bias。

模块以 `load_capture()` 自截取装入。装入时逐层核对：截取的 95 层须各由恰好一个层模块认领，层的 acceleras 类与原子算子序列须与模块声明的一致，否则报错。[verify_model.py](verify_model.py) 另做五项检查：

| 检查 | 内容 |
| --- | --- |
| wiring | 追踪一次前向：每层恰好运行一次，其输入来自 HN 所列的层且次序相同 |
| M1 | 每个层模块在 HSim 输入下的输出 |
| M2 | 自 uint8 图像起整网的各层输出与 logits |
| replica | 与 replica.py 在同一批图像上的输出 |
| state | 经 `load_state_dict` 装入的第二个模块输出相同；`writeback_targets()` 等于截取中的 kernel 与 bias |

三组截取（验证图像 2 张、64 张，噪声图像 4 张）五项全部通过；以扰动写回后的参数装入、在 64 张验证图像上与 replica.py 比较，同样通过。把某个 block 的跳连接错、把模型中的层改名、或把层的类写错，三种情形分别在 wiring 检查与装入时报错。

模块中可改且能上片的是 kernel 与 bias 的整数值。结构的改动无法经 writeback.py 上片，因为 HEF 的结构由 DFC 自 ONNX 编译得到。

## 4. `fastvit_sa12` 的整数参数写回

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

### 4.3 编译后的 HEF

原样写回所得的 HAR 以组件 f 的 `trial_compile.py --from-stage compile --performance` 编译（1949 s），所得 HEF 由 [compare_hef.py](compare_hef.py) 与未经写回的 HAR 编译出的 HEF 比较。HEF 由 44 字节头、protobuf 与其后的数据块组成，权重位于数据块。对照组为同一份未写回 HAR 的第二次编译。

| 部分 | 原样写回 对 未写回 | 对照：未写回的两次编译 |
| --- | --- | --- |
| 数据块（9331640 字节） | 逐字节相同 | 逐字节相同 |
| protobuf `network_groups` 等字段 | 相同 | 相同 |
| protobuf `header` | 仅时间戳不同 | 仅时间戳不同 |
| protobuf `mapping`，各层记录的 49 号字段 | 取值不同 | 取值不同 |
| protobuf `mapping`，若干重复字段 | 取值相同，次序不同 | 取值相同，次序不同 |
| protobuf `mapping`，一个 fixed32 值 | 不同 | 不同 |

`mapping` 中出现差异的字段路径在两列完全一致，即这些差异在未写回 HAR 的两次编译之间同样出现，属于编译过程的逐次变化；原样写回没有引入对照组之外的差异。49 号字段的取值形如内存地址，其含义就不知道了。

复现（在 Fedora 上，于本目录执行，`A=../../../artifacts`；`$A/f/` 下的 HAR 与两份 HEF 为组件 f 的产物）：

```bash
PY=../f_inference_engine_trial_compile/.venv/bin/python
$PY capture.py --har $A/f/fastvit_sa12_official/fastvit_sa12.quantized.har --images-dir $A/imagenette2-320/val --count 2 --batch 2 --out $A/p/capture_val2
$PY verify.py --capture $A/p/capture_val2
$PY writeback.py --har $A/f/fastvit_sa12_official/fastvit_sa12.quantized.har --source-capture $A/p/capture_val2 --targets $A/p/capture_val2/params.npz --out-har $A/p/identity/fastvit_sa12.quantized.har
$PY writeback.py --har $A/f/fastvit_sa12_official/fastvit_sa12.quantized.har --source-capture $A/p/capture_val2 --perturb 0.02 --seed 5 --out-har $A/p/perturb002/fastvit_sa12.quantized.har
$PY verify.py --capture $A/p/perturb002/capture --checks T1 T2 T3
$PY ../f_inference_engine_trial_compile/trial_compile.py --onnx $A/f/fastvit_sa12.onnx --alls ../../../reference/hailo_model_zoo/hailo_model_zoo/cfg/alls/generic/fastvit_sa12.alls --calib-dir $A/imagenette2-320 --out-dir $A/p/identity --from-stage compile --performance
$PY compare_hef.py $A/f/fastvit_sa12_perf_check/fastvit_sa12.hef $A/p/identity/fastvit_sa12.hef --control $A/f/fastvit_sa12_performance/fastvit_sa12.hef
```

## 5. 骨干改为 `regnetx_1.6gf`：选型与 TODO

图像 embedding 的骨干已由 `fastvit_sa12` 改为魔改的 `regnetx_1.6gf`：去掉分类头，输入改为 384×384×6（当前帧与 1 帧历史按通道拼接），stage 4 的步长改为 1，输出 24×24 的 token 网格，dim 为 912，整个骨干留在两块 Hailo-8 上。选型的依据见第 1 项，另一个候选 `fastvit_s12` 已排除。结构见下图，由 `draw_network.py` 自 `float_regnet.py` 的前向形状生成。以下事项按顺序排列。

![regnetx_1.6gf encoder](../../../docs/p_regnetx_encoder.png)

1. **评估魔改骨干在 Hailo-8 上的性能与 context 数。** 候选为 `regnetx_1.6gf` 与 `fastvit_s12`，后者的 dim 为 512。判据为每拍 16.7 ms 内两块卡各完成 2 幅，即每卡每秒 120 幅。

   | 步骤 | 内容 | 产出 |
   | --- | --- | --- |
   | 1 | 在 PyTorch 中魔改两个模型：去分类头，输入 6 通道，stage 4 步长改为 1，导出 384×384 的 ONNX | 两个 ONNX |
   | 2 | 用组件 f 的脚本经 DFC 编译 | context 数、HEF 中的估计 FPS |
   | 3 | 在两块 Hailo-8 上实测 | 每卡每拍 2 幅时的吞吐与单帧时延，含 PCIe 往返 |
   | 4 | 量化质量 | 片上 token 相对浮点 token 的余弦相似度或信噪比 |

   去掉分类头之后没有 top-1 可算，量化质量直接在 token 上比较；校准集应换成接近机体相机画面的图像，Imagenette 只作临时替代。时延比吞吐更关键：编译结果若为多 context，每次推理都要切换 context，吞吐再高也不满足单拍的时延判据。

   步骤 1 至 3 的结果如下，编译均带 `--performance`：

   | 模型 | 输入 | 输出 | 权重 | context 数 | 编译耗时 | FPS（hw_only） | FPS（streaming） | 硬件时延 | 功耗 |
   | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
   | 原 `fastvit_sa12`（参照） | 224×224×3 | 1000 类 | Model Zoo | 1 | — | 1113.4 | — | 8.04 ms | 2.81 W |
   | 魔改 `fastvit_s12` | 384×384×3 | 24×24×512 | 随机 | 4 | 26977 s（7 h 30 min） | 117.1 | 117.0 | 7.61 ms | 1.79 W |
   | 魔改 `regnetx_1.6gf` | 384×384×3 | 24×24×912 | 随机 | 1 | 9228 s（2 h 34 min） | 1013.6 | 1013.6 | 3.34 ms | 5.12 W |
   | 魔改 `regnetx_1.6gf` | 384×384×6 | 24×24×912 | Model Zoo | 1 | 460 s | 1087.2 | 949.8 | 3.21 ms | 4.76 W |

   两个魔改模型的参数量均为 8.26 M；量化取优化等级 0，校准集为 64 幅 Imagenette 图像。FPS、硬件时延与功耗由 `hailortcli benchmark` 在单块 Hailo-8 上以 batch 1 测 15 秒得到；hw_only 不含主机一侧的数据传输，streaming 含之。`regnetx_1.6gf` 为单 context，吞吐为判据的 8.4 倍；`fastvit_s12` 为 4 个 context，吞吐低于判据。二者的差别来自层的形态：`fastvit_s12` 的 ConvFFN 含 4 倍扩展，stage 4 不下采样之后在 24×24 的分辨率上出现 2048 通道的特征图；`regnetx_1.6gf` 的瓶颈比为 1，最宽处即输出的 912 通道。据此选定 `regnetx_1.6gf`。

   最后一行为设计规格下的输入：当前帧与前一帧沿通道拼接，当前帧在前。6 通道的第一层等同于时间深度为 2 的 3D 卷积作用于两帧。权重取自 Hailo Model Zoo v2.20.0 的 `regnetx_1.6gf`（pycls，ImageNet），batch norm 折叠进卷积；第一层的核复制到两帧并各除以 2，使两帧相同时的输出等于 3 通道网络。`export_onnx.py` 在导出前做两项检查：主干恢复 stage 4 的步长 2 并接上分类头，在 224×224 上与 Model Zoo 的 ONNX 比较 logits，最大差 4.5×10⁻⁶；两帧相同时与 3 通道网络比较输出，最大差 3.6×10⁻¹⁴。Imagenette 为静态图像，每个校准样本的两帧相同。该 HEF 在第二块 Hailo-8 上的结果为 1087.2、959.6 FPS，3.20 ms，4.79 W。6 通道下 streaming 低于 hw_only 约 12%，3 通道下二者相等；每帧输入的数据量由 442 KB 增至 885 KB，但是差距来自主机 CPU 还是 PCIe 就不知道了。装入 Model Zoo 权重后编译耗时由 9228 s 降至 460 s，其间没有布局超时，原因未查明。

   余下的事项：含 PCIe 往返的单拍时延、以真实相邻帧校准，以及步骤 4。复现命令如下，在 DFC 主机上运行，产物位于 `artifacts/p/encoder_<label>/`：

   ```bash
   ./download.sh --with-hailo-regnetx-1.6gf --with-imagenette
   src/components/p_regnetx_integer_replica/trial_encoder.sh regnet_zoo_6ch --model regnetx_1.6gf --in-channels 6 \n       --pretrained artifacts/p/regnetx_1.6gf.onnx
   src/components/p_regnetx_integer_replica/trial_encoder.sh regnet --model regnetx_1.6gf
   src/components/p_regnetx_integer_replica/trial_encoder.sh s12 --model fastvit_s12
   hailortcli benchmark artifacts/p/encoder_regnet_zoo_6ch/encoder.hef -t 15 --batch-size 1
   ```

2. **图像 token 的消费者。** 每拍 4 路 × 576 个 token 由哪个模型读取尚未定义。语言模型每块 128 token 的 prefill 为 64–101 ms（组件 o1），接不住 60 fps 的全部 token，需要一个融合或压缩环节，或者这些 token 直接进入策略一侧。

3. **本组件转向 `regnetx_1.6gf`。** 其算子只有分组卷积、1×1 卷积、逐元素相加与 ReLU，整数参数与中间张量的截取、逐位复刻与验证从头进行。

4. **组件 o1 的余项。** Qwen2.5-0.5B 的自建路径，三个语言模型的自建 decode 图与端到端运行。它与第 1 项互不依赖，可以并行。

## 参考

1. [Deploying an externally QAT-trained ONNX Q/DQ model on Hailo-8](https://community.hailo.ai/t/deploying-an-externally-qat-trained-onnx-q-dq-model-on-hailo-8/19782)，Hailo Community。
2. [QAT model to HEF](https://community.hailo.ai/t/qat-model-to-hef/13276)，Hailo Community。
