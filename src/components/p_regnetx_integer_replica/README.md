# p：regnetx_1.6gf 整数模型复刻

**摘要** 本组件的对象是图像 embedding 骨干在 Hailo-8 上执行的量化整数模型：在 NVIDIA GPU 上以 PyTorch 逐位复刻，结构与片上模型逐层相同，并给出把整数参数送回 Hailo-8 的写回路径。骨干为魔改的 `regnetx_1.6gf`，其选型与在 Hailo-8 上的实测见 §5。§1 至 §4 的方法在此前的骨干 `fastvit_sa12` 上建立并验证，编译产物来自组件 f：§1 说明参数上片的方法；§2 说明整数参照的执行条件；§3 自 DFC 位精确仿真器截取整数参数与中间张量，以 PyTorch 逐位复刻；§4 把整数参数写回 HAR 并编译为 HEF。同一方法在 `regnetx_1.6gf` 上的截取、复刻与验证尚未进行，列于 §5。参数的训练不在本组件范围内。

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

图像 embedding 的骨干为魔改的 `regnetx_1.6gf`：去掉分类头，输入改为 384×384×6（当前帧与 1 帧历史按通道拼接），stage 4 的步长改为 1，输出 24×24 的 token 网格，dim 为 912，整个骨干留在两块 Hailo-8 上。选型的依据见第 1 项。结构见下图，由 `draw_network.py --input-side 768 --project 640` 自 `float_regnet.py` 的前向形状生成；图中画的是第 1 项试过的上界配置，即 768×768×6 输入并在 stage 4 之后加 912→640 的投影，输出 48×48 的网格。以下事项按顺序排列。

![regnetx_1.6gf encoder](../../../docs/p_regnetx_encoder.png)

1. **评估魔改骨干在 Hailo-8 上的性能与 context 数。** 判据为每拍 16.7 ms 内两块卡各完成 2 幅，即每卡每秒 120 幅。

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
   | 魔改 `regnetx_1.6gf` | 384×384×3 | 24×24×912 | 随机 | 1 | 9228 s（2 h 34 min） | 1013.6 | 1013.6 | 3.34 ms | 5.12 W |
   | 魔改 `regnetx_1.6gf` | 384×384×6 | 24×24×912 | Model Zoo | 1 | 460 s | 1087.2 | 949.8 | 3.21 ms | 4.76 W |
   | 魔改 `regnetx_1.6gf` | 512×512×6 | 32×32×912 | Model Zoo | 1 | 10638 s（2 h 57 min） | 538.2 | 528.5 | 5.03 ms | 4.72 W |
   | 魔改 `regnetx_1.6gf` | 768×768×6 | 48×48×912 | Model Zoo | 1 | 10656 s（2 h 58 min） | 235.5 | 234.3 | 9.06 ms | 4.57 W |
   | 魔改 `regnetx_1.6gf`，加 912→640 投影 | 768×768×6 | 48×48×640 | Model Zoo，投影随机 | 1 | 12401 s（3 h 27 min） | 209.5 | 208.5 | 10.06 ms | 4.39 W |
   | 魔改 `regnetx_1.6gf`，加 912→1280 的头 | 768×768×6 | 48×48×1280 | Model Zoo，头随机 | 1 | 13703 s（3 h 48 min） | 209.5 | 208.6 | 10.14 ms | 4.42 W |

   模型的参数量为 8.26 M，加 640 的投影后为 8.84 M，头为 1280 时为 9.42 M；量化取优化等级 0，校准集为 64 幅 Imagenette 图像。FPS、硬件时延与功耗由 `hailortcli benchmark` 在单块 Hailo-8 上以 batch 1 测 15 秒得到；hw_only 不含主机一侧的数据传输，streaming 含之。各行均为单 context，context 数由 `hailortcli parse-hef` 读出；384×384 的两行吞吐为判据的 8 倍以上。此前评估过的另一候选 `fastvit_s12` 在同一输入规格下编译为 4 个 context，117.1 FPS，不满足判据，已排除。

   第二行为设计规格下的输入：当前帧与前一帧沿通道拼接，当前帧在前。6 通道的第一层等同于时间深度为 2 的 3D 卷积作用于两帧。权重取自 Hailo Model Zoo v2.20.0 的 `regnetx_1.6gf`（pycls，ImageNet），batch norm 折叠进卷积；第一层的核复制到两帧并各除以 2，使两帧相同时的输出等于 3 通道网络。`export_onnx.py` 在导出前做两项检查：主干恢复 stage 4 的步长 2 并接上分类头，在 224×224 上与 Model Zoo 的 ONNX 比较 logits，最大差 4.5×10⁻⁶；两帧相同时与 3 通道网络比较输出，最大差 3.6×10⁻¹⁴。Imagenette 为静态图像，每个校准样本的两帧相同。该 HEF 在第二块 Hailo-8 上的结果为 1087.2、959.6 FPS，3.20 ms，4.79 W。6 通道下 streaming 低于 hw_only 约 12%，3 通道下二者相等；每帧输入的数据量由 442 KB 增至 885 KB，但是差距来自主机 CPU 还是 PCIe 就不知道了。装入 Model Zoo 权重后编译耗时由 9228 s 降至 460 s，其间没有布局超时，原因未查明。

   第三、四行把输入边长提高到 512 与 768，其余设定不变。768×768 仍为单 context，是本组件试过的分辨率上界；吞吐随像素数下降，384 至 768 像素数为 4 倍，吞吐为 1/4.6，235.5 FPS 约为判据的 2 倍。两个分辨率的编译各做了 19 次单 context 尝试，其中 14 次布局超时，耗时近 3 小时，384×384 则一次通过；二者并行编译，耗时相近是否出于互相拖慢就不知道了。

   第五行在 stage 4 之后加一个 1×1 卷积，不带激活，即把每个 token 由 912 维映到 640 维的投影矩阵；640 为 Gemma 3 270M 的 `hidden_size`。投影没有预训练权重，取随机初始化。加投影后仍为单 context，吞吐降 11%，硬件时延增加 1.0 ms；编译为 19 次尝试、15 次超时。输出的数据量由每帧 2.10 MB 降至 1.47 MB，但是 768×768 下 streaming 与 hw_only 本已相等，吞吐没有因此提高。片上输出为 uint8，主机一侧还需按其 scale 与 zero point 换算到语言模型的数值域。768×768 下每拍每卡 2 幅的硬件时延合计约 20 ms（带投影）与 18 ms（不带），超过 16.7 ms 的一拍；吞吐口径下两幅为 9.5 ms 与 8.5 ms。二者的差别来自流水：时延是单幅自进入至输出的时间，吞吐是相邻两幅输出的间隔。单拍判据取哪一个口径，要由含 PCIe 往返的实测确定。

   最后一行把该卷积的输出加宽到 1280，对应 6.2 的方案 C：前 640 维为增量 g，后 640 维为门的 logit a，递推在主机上做，芯片仍为单输入。结果仍为单 context；相对 640 的投影，吞吐不变，硬件时延增加 0.08 ms，功耗增加 0.03 W，编译同为 19 次尝试、15 次超时。输出的数据量增至每帧 2.95 MB，streaming 与 hw_only 仍相等。

   余下的事项：含 PCIe 往返的单拍时延、以真实相邻帧校准，以及步骤 4。复现命令如下，在 DFC 主机上运行，产物位于 `artifacts/p/encoder_<label>/`：

   ```bash
   ./download.sh --with-hailo-regnetx-1.6gf --with-imagenette
   src/components/p_regnetx_integer_replica/trial_encoder.sh regnet_zoo_6ch --in-channels 6 \
       --pretrained artifacts/p/regnetx_1.6gf.onnx
   src/components/p_regnetx_integer_replica/trial_encoder.sh regnet
   src/components/p_regnetx_integer_replica/trial_encoder.sh regnet_zoo_6ch_512 --input-side 512 --in-channels 6 \
       --pretrained artifacts/p/regnetx_1.6gf.onnx
   src/components/p_regnetx_integer_replica/trial_encoder.sh regnet_zoo_6ch_768 --input-side 768 --in-channels 6 \
       --pretrained artifacts/p/regnetx_1.6gf.onnx
   src/components/p_regnetx_integer_replica/trial_encoder.sh regnet_zoo_6ch_768_proj640 --input-side 768 --in-channels 6 \
       --project 640 --pretrained artifacts/p/regnetx_1.6gf.onnx
   src/components/p_regnetx_integer_replica/trial_encoder.sh regnet_zoo_6ch_768_proj1280 --input-side 768 --in-channels 6 \
       --project 1280 --pretrained artifacts/p/regnetx_1.6gf.onnx
   hailortcli benchmark artifacts/p/encoder_regnet_zoo_6ch/encoder.hef -t 15 --batch-size 1
   ```

2. **图像 token 的消费者。** 每拍 4 路 × 576 个 token 由哪个模型读取尚未定义。语言模型每块 128 token 的 prefill 为 64–101 ms（组件 o1），接不住 60 fps 的全部 token，需要一个融合或压缩环节，或者这些 token 直接进入策略一侧。

3. **本组件转向 `regnetx_1.6gf`。** 其算子只有分组卷积、1×1 卷积、逐元素相加与 ReLU，整数参数与中间张量的截取、逐位复刻与验证从头进行。

4. **组件 o1 的余项。** Qwen2.5-0.5B 的自建路径，三个语言模型的自建 decode 图与端到端运行。它与第 1 项互不依赖，可以并行。

## 6. 浮点骨干的预训练方案：视频上的 Slow SVReg

状态：设计讨论的记录，未实现，未做任何实验。本节讨论浮点骨干的参数从哪里来；定点训练在其后进行，不在本节范围内。

### 6.1 方法来源

方法取自 Ren 等的 Slow SVReg [3]。它是一个不带 stop-gradient 的 JEPA，由三部分组成：

| 组成 | 定义 |
| --- | --- |
| SVReg | 潜变量在随机方向上的投影，其标准差低于 1 时施加平方铰链惩罚；只设下限，不约束分布形状 |
| 慢通道 | 潜变量的最后 1/8 维，施加以方差归一化的慢度损失，即相邻帧之差的平方除以两倍的方差 |
| 门控残差预测器 | 预测值等于当前潜变量加上门控后的增量，门的初值为 0.1 |

论文的视觉前端是各任务从头训练的 5 个块的 ResNet，每帧输出一个 128 或 384 维的向量，预测器以动作为条件，评测为仿真控制任务上的规划成功率。论文没有涉及语言、稠密特征与 ImageNet。

### 6.2 方案

| 项目 | 内容 |
| --- | --- |
| 交付物 | 魔改的 `regnetx_1.6gf`，前馈，不读状态；输入为 768×768×6，在 48×48 的网格上输出增量 g 与门的 logit a，各 640 维。潜变量 z 由主机按下面的递推得到 |
| 数据 | 原生 60 fps 的连续视频，只用图像；不用静态图像合成的伪视频，见 6.7 |
| 初始化 | 全部参数从头训练。第一层是时间深度为 2 的卷积，ImageNet 的权重在这一层没有对应；把二维权重复制到两帧上只给出对时间对称的那一半，时间差分的那一半仍须从头学。训练时保留 BatchNorm，训练后折入卷积 |
| 状态 | 潜变量 z 本身即状态，保存在主机上；每帧按 z(t) = γ(t) ⊙ z(t−1) + g(t) 更新，γ(t) = γ_max·σ(a(t))，逐位置、逐维。骨干不读状态，回路上没有可学习的权重；接法的比较见本节末 |
| 预测器 | 单层 MLP，取门控残差的形式；训练后丢弃 |
| 损失 | Slow SVReg，见下 |
| 梯度 | z(t+1) 一侧不截断；沿时间反向传播穿过上述递推，展开若干步 |

预测器与损失：

```text
γ(t)   = γ_max · σ(a(t))              g(t)、a(t) 为骨干对第 t 个输入的两组输出
z(t)   = γ(t) ⊙ z(t−1) + g(t)         片段开头的状态为零
ẑ(t+1) = z(t) + c ⊙ MLP(z(t))
总损失 = ‖ ẑ(t+1) − z(t+1) ‖² + λ·SVReg(z) + β·慢度项(b)
```

| 组成 | 形式 |
| --- | --- |
| 门控残差 | 上式；c 为逐维学习的门，初值 0.1 |
| SVReg | z 在随机方向上的投影，标准差低于 1 时施加平方铰链惩罚，按位置跨片段估计 |
| 慢通道 b | z 的最后 1/8 个通道 |
| 慢度项 | 相邻帧 b 之差的平方，除以两倍的方差；论文取 β = 1/λ |

预测器夹在 z(t) 与 z(t+1) 之间是必要的：直接取两者的误差时目标退化为纯慢度。只有预测损失一项时骨干输出常数即可使其为零，SVReg 使常数解不可行。论文的消融显示，只加门控残差而不加慢通道时，Cube 任务在 16 个随机种子里失败 4 个，两者一起加则无一失败，这两个组成不拆开用。

与论文的差别及其理由：

1. **带状态，状态在骨干之外。** 状态是对历史的积分，60 fps 下的一步预测即滤波器的预测步，不需要对预测跨度采样。状态只承担短时的滤波，时间常数在 10 帧以内；更长的记忆由其后的 VLM 安排，不由视觉前端承担。状态取带门控的漏积分器的形式，理由见本节末「状态的接法」。
2. **预测器极弱。** 预测的工作只能由骨干完成，预测能力因此留在骨干里。预测器丢弃后，由潜变量外推的功能由小脑的 MLP 在自己的训练中重新学出；潜变量被训练成近似线性演化，很小的网络即可外推。
3. **不以动作为条件。** 自身运动有惯性，状态可从图像流中推出它。不给动作时，自身运动只能由图像特征经状态估计，骨干因此被迫编码这些线索。公开视频与机体自采数据用同一套配方。
4. **损失落在网格上。** 论文只约束每帧一个全局向量；这里的预测目标就是交付的网格本身。

关于 60 fps：目标是帧间变化相对于总方差的比值，不随帧率缩放。逐帧独立的传感器噪声与压缩噪声无法预测，被目标压掉；小幅的运动可以预测，被保留，并由 SVReg 的下限放大到单位尺度。16.7 ms 内的位移为 1 至几个像素，3×3 的 stem 在第一层即可直接比较。

此前讨论过的另一形态是骨干保持前馈、状态放在一个训练后丢弃的循环 Transformer 里。它的预测器很强，骨干只需提供观测，6.3 所述的问题在该形态下没有约束，故改为本节的形态。

**状态的接法。** 讨论过三种，取 C。以下 D 为潜变量的宽度。

| 接法 | 状态更新 | 回路上可学习的权重 | 记忆长度 | 状态是否参与 stage 4 的计算 |
| --- | --- | --- | --- | --- |
| A | z(t) = f(图像, z(t−1))：z(t−1) 回送进芯片，在 stage 4 的入口与 stage 3 的输出按通道拼接 | 有，stage 4 及其后的卷积 | 由训练决定，无上限 | 是 |
| B | z(t) = γ·z(t−1) + g(图像)，γ 为固定常数 | 无 | 固定，约 1/(1−γ) 帧 | 否 |
| C | z(t) = γ(t) ⊙ z(t−1) + g(图像)，γ(t) = γ_max·σ(a(t))，a 由骨干自图像算出 | 无 | 上限约 1/(1−γ_max) 帧，其内由训练决定 | 否 |

A 的问题在于目标。不带 stop-gradient 的 JEPA 中，预测者与被预测者出自同一个编码器；编码器带记忆之后，存在一个总损失为零而表征与当前图像无关的解：骨干在片段开头把首帧的内容写进状态，此后忽略图像、原样回送。片段内 z 不变，预测损失与慢度项为零；SVReg 的标准差按位置跨片段估计，各片段的首帧不同，下限由片段之间的差异满足。论文的编码器逐帧前馈，输入里没有首帧，这个解不存在。连续的形式是 z(t) = α·z(t−1) + (1−α)·enc(图像)，α 越接近 1 损失越小，三项损失里没有哪一项给时间常数设上限。此解在目标的全局最优集合之内；优化是否到达它没有做过实验，就不知道了。在回送的状态上乘一个固定系数不起作用，其后的卷积可把它放大回来。

B 把递推移到网络之外：回路上只有常数乘法与加法，首帧在 z(t) 中的份额为 γ^t，与权重无关。代价是遗忘速率固定，不随内容变化。

C 以 FiLM [9] 形式的逐维调制作遗忘门，并给它设上限 γ_max < 1。首帧的份额至多为 γ_max^t，记忆的上限成为结构上的保证；上限之内记多久、哪些维记得久由训练决定。三点规定：

1. **门只由当前图像决定。** 门若读状态，z(t−1) 经由 γ 影响 z(t) 的那条路径没有增益上限，上述保证不再严格。
2. **递推在主机上做，z 以浮点保存。** g 与 a 都只依赖图像，芯片不需要状态输入，仍为单输入；主机每帧每路做一次逐元素乘加，48×48×640 时约 147 万次。8-bit 的状态表示不了接近 1 的 γ：γ = 0.999 时每步衰减千分之一，小于 8-bit 的一级，舍入后即不衰减；γ_max 取 0.9 时这一条不再紧。状态在主机上，量化误差也不进入循环。
3. **芯片输出 logit，sigmoid 在主机上算。** 8-bit 的 σ 在接近 1 处相邻两级对应的时间常数相差数倍；输出 logit 时，以量化步长 1/16 计，每一级使遗忘率 1−σ 变化约 6%，在对数尺度上均匀。

g 与 a 均为 stage 4 之后不带激活的 1×1 卷积，可合为一个 912 → 2D 的卷积，单输出，在主机上对半切开。门取逐位置的形式，遮挡与运动是局部现象。

相对 A 放弃的是：状态不参与 stage 4 的计算，循环扩大感受野的作用没有了，骨干对每个输入独立处理；依赖内容的记忆只剩门控一种形式。

γ_max 决定记忆的上限：

| γ_max | 上限 | 60 fps 下的时长 |
| --- | --- | --- |
| 0.9 | 约 10 帧 | 0.17 秒 |
| 0.99 | 约 100 帧 | 1.7 秒 |
| 0.999 | 约 1000 帧 | 17 秒 |
| 0.9999 | 约 10000 帧 | 2.8 分钟 |

γ_max 至多取 0.9。视觉前端的衰减应当快；需要记住的内容由其后的 VLM 安排记忆。

沿时间反向传播的展开长度若远短于 1/(1−γ_max)，训练中见不到这样长的依赖，上限放得再高也学不出来；γ_max = 0.9 时展开二三十步即覆盖全部记忆，片段取一两秒即可。C 的回路上只有逐元素的乘法，z(t) 对 z(t−k) 的梯度恰为其间各步 γ 的乘积，不经过权重矩阵，不会爆炸，其衰减与记忆的衰减是同一个量。

硬件一侧：768×768×6 下 A 的双输入编译开始后取消，没有结果；C 对应的网络（单输入，stage 4 之后接 912 → 1280 的 1×1 卷积）编译为单 context，209.5 FPS，硬件时延 10.14 ms，吞吐与 640 的投影相同，见第 5 节第 1 项的表。

### 6.3 选择压力：弱预测器

论文的潜变量为每帧 128 维，相对 224×224×3 的输入压缩约一千倍，编码器被迫挑选保留什么；内容与几何的取舍、慢通道的必要性都是容量受限时的现象。这里每个格子对应两帧各 16×16×3 的像素，去掉帧间冗余约 768 个独立的数，输出若为 912 维则没有压缩。预测器足够强时存在一个代价很低的解：每个格子把自己的像素内容去噪后近似原样编码，由预测器负责平移。

预测器只有一层时这个解失效。下一时刻的潜变量须是当前潜变量的近似线性函数；图像块平移一个像素后的内容是位移与梯度的乘积，不是原内容的线性函数，预测不出的方差被目标压掉。能留下的是两类特征：

1. 变化缓慢的量 a，恒等映射即可预测；
2. 它的时间变化率 ȧ，使得 a(t+1) = a(t) + ȧ(t)，ȧ(t+1) ≈ ȧ(t)。

第二类即光流的内容。小脑一路要求的表征是糙的、快的、接近光流的，这一结构在目标层面即如此要求。它会不会形成物体与类别层面的抽象，目标里没有哪一项在要求，结果就不知道了。

需要防的退化有两种：

| 退化 | 机制 | 措施 |
| --- | --- | --- |
| 绝对位置 | 骨干借卷积的零填充编码位置，它在位置之间有方差、在时间上恒定 | SVReg 的标准差按位置单独、跨片段估计 |
| 片段内恒定的内容 | 色调、水印、镜头暗角在批次内有方差、在时间上不变 | 批次取自尽量多的片段；裁掉水印与字幕区域 |

### 6.4 未定事项

以下事项讨论过，尚未定下：

| 事项 | 内容 |
| --- | --- |
| 潜变量的宽度 | 在骨干末端加 1×1 卷积作为窄头，例如 24×24×128，损失加在窄头上。瓶颈须落在交付的张量上；只用于损失而训练后丢弃的投影不构成瓶颈。宽度在 256、128、64 三档上消融 |
| 双输出 | 窄头供小脑；窄头之前的 24×24×912 供 VLM，其信息量不少于窄头，预训练阶段只受间接约束。双输出对 context 数的影响未测；与 VLM 联合训练时须同时保留 Slow SVReg 的损失 |
| 小脑一路上的损失与权重 | 6.9 的投影与全连接的权重由哪一阶段训练、其输出上是否另加 Slow SVReg，未定 |
| 像素解码的对照 | 把单层 MLP 改为解码下一帧的像素，每格 C 维解出 768 个数。它不会坍缩也不会锁死，几乎没有超参数；代价是潜变量被迫携带外观，内容接近模糊的下一帧。可作对照 |
| 开环滚动 | 若干步内不读新观测，由预测器连续外推，损失加在每一步上，使预测更难 |
| 损失作用的对象 | SVReg 加在 z 上：只约束 g 时，模型同时利用历史观测与当前观测预测未来的能力不受目标约束。慢度项加在 z 上还是 g 上、g 与 a 的尺度是否另加约束，留给消融；只约束 z 时 g 与 a 的尺度不受直接约束，对其后的 8-bit 量化不利 |
| 预测的目标 | z(t+1) 或 g(t+1)，留给消融。目标取 z(t+1) 时误差带有因子 1−γ，门有趋向 γ_max 饱和的压力 |
| 递推的形式 | 现为 z(t) = γ⊙z(t−1) + g(t)。另一形式为凸组合 z(t) = γ⊙z(t−1) + (1−γ)⊙g(t)，z 的尺度不随 γ 变化；留给消融 |
| 帧间隔作为条件 | 30 fps 的数据帧间隔为 33.3 ms。把间隔交给主机上的积分器，衰减取 γ 的 Δt/16.7 ms 次方，芯片上的骨干不变；运行时丢帧可按同一规则处理。骨干的 6 通道输入仍看到翻倍的位移，自己分不出帧间隔，这一点的影响留给消融 |
| 展开长度 | 训练时沿时间展开多少步、768×768 下显存是否容许，见 6.2 末 |

### 6.5 次序

在 60 fps 视频上按 6.2 从头训练。骨干带 BatchNorm 训练，其后折入卷积；论文报告 BatchNorm 使 SVReg 在 PushT 上变差，训练时须留意。

归一化的候选：

| 配置 | 说明 |
| --- | --- |
| BatchNorm | 现状 |
| DyT，每层卷积一个 | 原论文的做法 |
| DyT，每个残差块一个 | 按作者的推测改的放置 |
| NF-RegNet 的权重标准化 | 芯片上的网络不变 |

其后与语言模型联合训练，骨干不冻结，语言对齐由该阶段承担。此预训练给出的起点是否优于蒸馏给出的起点，没有文献可依。

### 6.6 卷积之后是否在 HTP 上加 attention

骨干按 6.2 训练，其表征有两个去处：送给小脑的一路要糙、要快、接近光流；送给 VLM 的一路只能用同一份表征。问题是在骨干与语言模型之间是否加几个 attention 块。

**算力。** 这些块只可能按语言模型的节拍运行，接在压缩后的 token 上；按 60 fps 作用于整个网格超出 HTP 预算 4 至 8 倍。按语言模型的节拍，代价很小：Gemma 3 270M 有 18 层，在图像 token 上加 2 个同维度的块，这部分 token 的 prefill 增加约九分之一。v68 上 16×16 的 MatMul 不可用，视觉块的注意力与语言模型受同一约束，量化后的质量需在 RUBIK Pi 3 上实测。

**专设的视觉块与语言模型自身的层的差别。**

| 项目 | 专设的视觉块 | 语言模型自身的层 |
| --- | --- | --- |
| 注意力方向 | 双向，每个图像 token 能看到全部图像 token | 因果，排在前面的图像 token 看不到后面的 |
| 作用范围 | 只算图像 token | 图像与文字 token 一起算 |
| 可否在压缩之前运行 | 可以，例如在 12×12 上混合后再压到 6×6 | 只能读压缩之后的 token |

卷积骨干的有效感受野小于全图，缺的是全局上下文；因果掩码下，这个缺口对排在序列前部的图像 token 补不上。纯卷积特征直接进语言模型有先例（Frozen、ConvLLaVA；Fuyu 不设视觉编码器），但是这些先例的语言模型都在 7B 上下，270M 的模型能分出多少容量做视觉处理就不知道了。

**信息与计算。** attention 恢复不了骨干已经丢掉的信息，数据处理不等式保证了这一点。它的作用是计算：把存在但形式粗糙的信息变成下游可读的形式。于是有两种情形：

| regnet 输出的状态 | 2、4 个块的意义 | 语言模型自身能否弥补 |
| --- | --- | --- |
| 信息基本保留，但形式粗糙，接近去噪的像素与光流 | 大。抽象必须在某处算出来，骨干没做，就得由后面的层做 | 能，但是要占用它本来就不多的层数 |
| 信息确实被丢掉了 | 无 | 也不能；问题在上游，加多少层都无济于事 |

骨干落在哪一行目前是假设。按 6.3，弱预测器只留下缓变量及其变化率，静止的纹理、文字与物体外观属于缓变量，目标既不要求丢掉也不要求保留；潜变量取窄头时容量还会进一步限制它。实际留下多少就不知道了。

**消融。** 联合训练时比较 0、2、4 个双向视觉块三种配置，语言模型保持不变，使比较的是视觉块本身的贡献。

### 6.7 数据集

**训练方案对数据的要求。**

| 要求 | 来由 |
| --- | --- |
| 原生 60 fps，非插帧 | 一步预测按原生帧率进行。30 fps 的视频不当作 2 倍速的 60 fps 使用；它按 33.3 ms 的帧间隔使用，见 6.4「帧间隔作为条件」 |
| 不含镜头切换的连续片段，一两秒即可 | 状态沿时间传递，镜头切换会打断状态；记忆不超过约 10 帧，片段不必长 |
| 只用真实视频 | 由静态图像经仿射变换合成的伪视频带有重采样的痕迹，运动也只有平面一种，不用 |
| 片段数量多、场景多样 | SVReg 的标准差按位置跨片段估计 |
| 相机自身在运动 | 自身运动要由图像推出，静止机位学不到 |

每帧像素位移的分布不必与部署一致。卷积骨干对位移大小没有硬性的工作点，小位移在第一层比较，大位移在感受野更大的深层比较；训练数据的位移范围盖住部署时的范围即可，随机缩放裁剪本身就把这个分布拉得很宽。

**公开候选。** 以下均为原生 60 fps 或接近 60 fps，数字读自原文或数据集页面。

| 数据集 | 规模 | 帧率与分辨率 | 视角与内容 | 获取与许可 |
| --- | --- | --- | --- | --- |
| Walking Tours [4] | 10 段，每段 59 分钟至 2 小时 55 分，合计约 16 小时 | 60 fps，3840×2160 | 手持步行，城市街道，另有一段野生动物园 | YouTube 链接加下载脚本，CC-BY 4.0 |
| WT++ [5] | 58 段，94.5 小时，含 Walking Tours 的 10 段 | 60 fps | 城市步行 | [视频编号清单加下载脚本](https://huggingface.co/datasets/FunAILab/WalkingToursPP)，CC-BY 4.0 |
| EPIC-KITCHENS-55 [6] | 55 小时 | 59.94 fps，1920×1080 | 头戴 GoPro，厨房内近距离操作 | 直接下载，CC BY-NC 4.0 |
| EgoLive [7] | 1680 小时，65866 段，每段 1 至 3 分钟 | 60 fps，双目各 2160×2160，另有 200 Hz 的 IMU | 头戴设备，家务、零售等操作任务 | 经京东云的数据市场获取；论文自称开源，数据集的许可条款没有写明 |
| DL3DV-10K [8] | 10510 个场景 | 4K，60 fps 或 30 fps 两种 | 绕静态场景拍摄 | 需申请，自有的使用条款 |

查过而不满足帧率的有 Ego4D、Sekai 的发布版与 EgoPet 的发布版，均为 30 fps。后两者的原始视频来自 YouTube 与 TikTok，Sekai 的原片为 30 至 60 fps，重新下载并按帧率筛选是一条扩充途径。GrandTour 是四足机器人数据，只有 5 小时出头，相机为 10 至 30 fps。Ego-Exo4D 外部 GoPro 的帧率未查到。EPIC-KITCHENS-100 新增的 45 小时为 50 fps。低机位的足式平台与动物视角的数据集（GrandTour、SCAND、EgoPet、DECADE、Wild-Places）查到的均在 30 fps 以下，这一视角的原生 60 fps 数据只能自采。

**取舍与下载状态（2026-12-11）。** 数据存放于 `D:\datasets`，下载合计限速 4 MB/s。

| 数据集 | 取舍 | 帧率 | 体积 | 状态 | 卡点 |
| --- | --- | --- | --- | --- | --- |
| EPIC-KITCHENS-100 | 要 | 59.94 fps 423 段（52.5 h），50 fps 268 段（45.7 h），另有 9 段为 29.97、47.95、90 fps | 约 1.24 TB | 子集下载中：170 段，5.6 h，约 67 GB | 无 |
| Walking Tours 与 WT++ | 要 | 60 fps | 58 段，约 95 h，1080p60 约 240 GB | 子集下载中：每段取连续的 5 分钟，合计 4.8 h，约 12 GB | 无 |
| DL3DV-10K | 要 | 60 与 30 fps 混合 | 视频版 6.9 TB，960P 版 5.7 TB | 排在 Egocentric-10K 之后：视频版 10203 个场景中随机取 345 GB | 960P 版每个场景只有约 330 幅稀疏抽取的图像，不能用；视频版 `DL3DV/DL3DV-ALL-video` 的条款须单独同意。抽查 6 段均为 3840×2160，其中 4 段 60 fps、2 段 30 fps，时长 1 至 2 分钟 |
| Egocentric-10K | 要 | 30 fps | 16.4 TB，2144 名工人 | 排在 GrandTour 之后：700 GB，按工人均匀取 | 无 |
| Egocentric-100K | 要 | 30 fps | 25.5 TB，456×256 | 排在 LAVIB 之后：120 GB，按工人均匀取 | 分辨率低于 768 的输入 |
| EgoLive | 不要 | 60 fps | 1680 h，体积未知 | 不下 | 未找到可下载的数据集 |
| GrandTour | 要 | HDR 相机标称 30 fps，发布的话题另有 10 Hz 的记载，两者未核对 | 2.68 TB | 排在 EPIC-KITCHENS 之后：全部任务的三路 HDR 相机图像，约 160 GB | 无 |
| DECADE | 不要 | 发布为 5 fps | 380 段 | 不下 | 未找到可下载的数据集 |
| X4K1000FPS | 不要 | 1000 fps | 4408 段，每段 65 帧，合计不到 5 分钟 | 不下 | 未找到可下载的数据集 |
| LAVIB | 要 | 60 fps | 222 GB，一个 gzip 压缩的 tar 分成 11 卷 | 排在 Walking Tours 之后：第一卷，20 GB，约 9% | 无 |

帧率低于 60 fps 不构成卡点，这类数据按各自的帧间隔使用，见 6.4「帧间隔作为条件」。

下载脚本在本目录，各自一条命令，可断点续跑，逐个文件校验：

```powershell
powershell -NoProfile -File download_epic_kitchens.ps1
powershell -NoProfile -File download_walking_tours.ps1
powershell -NoProfile -File download_grand_tour.ps1
powershell -NoProfile -File download_lavib.ps1
powershell -NoProfile -File download_dl3dv.ps1
powershell -NoProfile -File download_egocentric.ps1 -Repo builddotai/Egocentric-10K  -Root D:\datasets\egocentric_10k  -BudgetGB 700
powershell -NoProfile -File download_egocentric.ps1 -Repo builddotai/Egocentric-100K -Root D:\datasets\egocentric_100k -BudgetGB 120
```

各数据集按同一比例取样，约为各自体积的 5%；Egocentric-10K 与 Egocentric-100K 合用 820 GB。两家均需先在数据集页面同意条款，并设置 `HF_TOKEN`。EPIC-KITCHENS 的子集按参与者取：每位参与者从最短的录像取起，59.94 fps 部分取够 230 秒，50 fps 部分取够 280 秒。按体积等比例时，30 fps 的 Egocentric-10K 占合计的 66%。

**规模的参照。** V-JEPA 2 [12] 的预训练数据 VideoMix22M 未作为数据集发布，论文只列出来源（其表 1）：

| 来源 | 样本数 | 时长 | 采样权重 | 获取 | 帧率 |
| --- | --- | --- | --- | --- | --- |
| Something-Something v2 | 16.8 万 | 168 小时 | 0.056 | 直接下载 | 12 fps |
| Kinetics | 73.3 万 | 614 小时 | 0.188 | 官方镜像直接下载 | 上传者的原始帧率，不统一 |
| HowTo100M | 110 万 | 13.4 万小时 | 0.318 | 视频编号，自行抓取 | 未说明 |
| YT-Temporal-1B | 1900 万 | 160 万小时 | 0.188 | 视频编号，自行抓取 | 未说明 |
| ImageNet | 100 万幅 | — | 0.250 | 直接下载 | — |

它按 4 fps 采样，对源的帧率没有要求；我们要相邻 16.7 ms 的两帧，这套数据不能直接使用。它的筛选办法可以借用：对视频编号清单切分镜头，取中间帧的图像特征聚类，再按与目标数据的相似度检索；YouTube 的下载可指定 60 fps 的流，Walking Tours、WT++ 与 Sekai 的原片即如此得到。

**公开数据与机体的差距。**

| 项目 | 公开数据 | 机体 |
| --- | --- | --- |
| 相机高度 | 约 1.6 m | 约 0.2 m |
| 运动形态 | 人的步态，或手持稳定器 | 四足步态，俯仰与滚转的频率高 |
| 传感器 | 手机或 GoPro，经机内处理与强压缩 | IMX577，卷帘快门，自己的 ISP |

**分阶段的用法。**

| 阶段 | 数据 | 用途 |
| --- | --- | --- |
| 方法调通 | Walking Tours 与 WT++，补 EPIC-KITCHENS 的室内近景 | 原生 60 fps，自身运动持续，无镜头切换 |
| 扩大规模 | EgoLive，若许可允许 | 规模最大，且自带双目与 IMU |
| 最终训练 | 自采：在机体高度上拍摄 | 视角、传感器与部署一致 |

自采不必等机体造好，把相机固定在约 0.2 m 高的载体上即可；组件 k 在定制板到货前使用的 USB 3 Bayer 相机也可先用。论文最大的任务只用了 47 万帧，即 60 fps 下约 2 小时。

**抖动由增强合成。** 素材是否带防抖不构成约束，训练时对画面施加随机 affine 变换即可。增强的时间结构决定骨干学到什么：

| 增强的时间结构 | 对目标而言 | 骨干学到的 |
| --- | --- | --- |
| 逐帧独立的随机 affine | 无法由状态预测，与噪声同等对待 | 对这种抖动不敏感，相当于学出防抖 |
| 时间上平滑的随机 affine 轨迹，带惯性 | 可由状态预测 | 把它当作自身运动编码进去 |

两者可以叠加。同一个输入里的两帧要取轨迹上相邻的两个采样，各自施加自己的变换，不能共用一个；否则 6 通道输入内部看不到这次抖动。

### 6.8 相关工作：第一层跨帧的视觉编码器

本骨干的第一层沿用 Qwen VL 的做法，以时间深度为 2 的卷积读入两帧。第一层同样跨帧的编码器及其训练方式如下，条目读自各自的论文：

| 模型 | 第一层 | 训练目标 | 训练数据 | 初始化 |
| --- | --- | --- | --- | --- |
| VideoMAE [10] | 2×16×16 | 遮掉 90% 至 95% 的 tubelet，重建像素 | 只用视频 | 从头 |
| V-JEPA [11] | 2×16×16 | 遮挡后在潜空间预测，目标一侧为 EMA 编码器并截断梯度 | 约 200 万段视频 | 从头 |
| V-JEPA 2 [12] | 2×16×16 | 同上 | VideoMix22M，见 6.7；其后以 8850 万图文对与语言模型对齐 | 从头 |
| Qwen2-VL、Qwen2.5-VL、Qwen3-VL | 时间深度 2 的卷积 | 语言监督 | 图文与视频文本 | — |

三点与本方案有关：

1. 只用视频、从头训练出第一层跨帧的编码器有两族先例，即像素重建与潜空间预测；防坍缩分别靠重建目标与 EMA 加梯度截断，与 Slow SVReg 的方差下限不同。
2. 这些模型同一个 tubelet 内的两帧相隔 67 至 250 ms，我们为 16.7 ms，没有先例。
3. Qwen 三代第一层的两个时间切片的余弦相似度实测为 0.983、0.999、0.996，近于对两帧取平均，对运动不敏感。语言监督下训出的第一层不提供运动特征，其训练方式因此不构成本方案可行性的证据。

### 6.9 小脑一路

送给小脑的视觉信息取自 384×384 的 view。它与 768×768 一路用同一套权重，只是输入分辨率不同：网格为 24×24，每路 576 个 token，每个 640 维，共 368640 个数。

| 环节 | 位置 | 内容 | 每路每帧的乘加次数 |
| --- | --- | --- | --- |
| 骨干与 912 → 1280 的头 | Hailo-8 | 输出 g 与 a，各 24×24×640 | — |
| 门控递推 | 主机 | a 为 8-bit，查 256 项的表得 γ；z(t) = γ ⊙ z(t−1) + g，浮点保存 | 约 37 万 |
| 逐 token 的投影 | 主机 | 640 → 8，各 token 共享权重 | 约 295 万 |
| 全连接 | 主机 | 4608 → 128 | 约 59 万 |
| 小脑 MLP | 主机 | 读入这个 128 维向量 | — |

投影取这一形式的理由：把 368640 个数直接全连接到 128 维需约 4720 万次乘加、4720 万个参数（fp32 为 189 MB），参数量为骨干的近 6 倍，且每帧须把全部权重读一遍，瓶颈在内存带宽。先逐 token 降到 8 维再展平，保留完整的 24×24 空间布局，压缩只发生在通道上，参数约 60 万。

门控递推留在主机上，768×768 一路同此。搬到芯片上时，z 的幅度可达 g 的 10 倍，8-bit 的量程按 z 而定，g 加入时只剩约 4.7 位；整数复刻与定点训练也须覆盖循环。

**开销。** 每路每帧合计约 391 万次乘加，两个相机每帧约 782 万次，60 fps 下每秒约 4.7 亿次。小脑 MLP 一次前向约 4 万次，接入 128 维的视觉向量后第一层多读 128 个输入，增至约 5.6 万次。视觉一路与小脑自身的每秒乘加之比随小脑的控制频率而定：

| 小脑的控制频率 | 小脑自身每秒的乘加 | 视觉一路是它的多少倍 |
| --- | --- | --- |
| 60 Hz | 240 万 | 约 195 倍 |
| 500 Hz | 2000 万 | 约 23 倍 |
| 1000 Hz | 4000 万 | 约 12 倍 |

**时延的估算。** 单路、单帧，自画面到达主机至 128 维向量就绪；只有第一行所依据的 3.21 ms 为实测，其余为估算：

| 环节 | 估计耗时 | 依据 |
| --- | --- | --- |
| 骨干加 1280 的头 | 约 3.6 ms | 384 下实测硬件时延 3.21 ms；768 下加头使时延增加约 12%，按同比例外推 |
| PCIe 往返 | 约 1 ms | 输入 885 KB，输出 737 KB；由 streaming 与 hw_only 的吞吐差反推 |
| 反量化、查表与门控递推 | 约 0.4 ms | 37 万个元素，每个约 1 ns |
| 逐 token 的投影 | 约 0.4 至 0.8 ms | NEON fp32 按每秒 40 至 80 亿次乘加计 |
| 全连接 | 约 0.1 至 0.2 ms | 权重 2.4 MB |
| 合计 | 约 5.5 至 6 ms | |

不含相机一侧的曝光、读出、CSI-2 传输与软件 ISP，这一段的耗时没有数据。

**核的分配。** 视觉后处理单占一个 Cortex-A78 核，按 60 Hz 运行，两个相机串行时每帧约 2 至 3 ms。小脑 MLP 留在 Cortex-X1 核上，以几百至一千 Hz 运行，每个周期读当前的视觉向量。这个向量是慢变的：它出自时间常数至多约 10 帧的漏积分器，慢度项又压低帧间变化，滞后一拍多带来的偏差为变化率乘以滞后时间，是小量；两个环之间不需要同步。需要毫秒级响应的量，即 IMU 与关节状态，由小脑以控制频率直接读入。

### 6.10 训练的安排

本小节的吞吐、显存与时间均为估算，没有实测。

**数据的规模。** 按 6.7 的下载子集换算：

| 数据集 | 时长 | 帧率 | 帧数 |
| --- | --- | --- | --- |
| EPIC-KITCHENS-100 | 5.6 h | 59.94 与 50 fps | 约 110 万 |
| Walking Tours 与 WT++ | 4.8 h | 60 fps | 约 104 万 |
| LAVIB | 约 7 h | 60 fps | 约 150 万 |
| GrandTour，三路相机 | 约 15 相机小时 | 10 或 30 fps，未核对 | 约 54 万至 162 万 |
| DL3DV-10K | 约 13 h | 60 与 30 fps | 约 260 万 |
| Egocentric-10K | 约 427 h | 30 fps | 约 4600 万 |
| Egocentric-100K | 约 475 h | 30 fps | 约 5100 万 |
| 合计 | 约 950 h | | 约 1.04 亿 |

一个 epoch 的网格 token 数：除 Egocentric-100K 外按 768×768 每帧 2304 个，约 122 B；Egocentric-100K 按原生的 456×256 每帧约 448 个，约 23 B；合计约 145 B。全部按 384×384 时，前者为约 31 B。原生 50 至 60 fps 的数据约 27 小时、约 550 万帧，占帧数的 5%；两个 Egocentric 数据集占 93%。

**机器。** 训练在 llm-server（Linux）上进行，一张 RTX 4090（24 GB）与两张 RTX 5070 Ti（各 16 GB）。数据下载在另一台工作站的 `D:\datasets`，下完后拷到 llm-server 的本地盘；最先下完的 Walking Tours 与 EPIC-KITCHENS 两个子集先拷，用于调通数据管线。

**解码。** 用 NVDEC，经 NVIDIA DALI 的视频读取器，解码、缩放与裁剪都在 GPU 上，每张卡各开一条管线。解码只能从关键帧开始，每次定位后顺序读出一长段，切成多个连续的窗口使用。GrandTour 为图像序列，不走 NVDEC。

**吞吐与显存。**

| 项目 | 384×384 | 768×768 |
| --- | --- | --- |
| 每帧相对 224×224 的开销 | 约 5 倍 | 约 19 倍 |
| 4090 的训练吞吐 | 约 400 帧/秒 | 约 100 帧/秒 |
| 4090 上每批可放的帧数 | 约 80 | 约 20 |
| 5070 Ti 上每批可放的帧数 | 约 53 | 约 13 |
| 4090 跑一个 epoch | 约 2 天 | 约 7 天 |

768×768 下单卡每批只有约 20 帧，展开 10 步时只剩 2 个片段，SVReg 按位置跨片段估计的标准差与 BatchNorm 的统计量都不成立。消融与预训练因此在 384×384 上做；骨干是全卷积的，权重直接用于 768×768 的 view。

**消融的跑法。** 三张卡各跑一个配置。

| 规定 | 内容 |
| --- | --- |
| 批次 | 三张卡用同样的批次，均按 16 GB 的预算设置，使配置之间的比较不混入批次的差别 |
| 训练量 | 每个配置跑固定的帧数，取 1000 万帧，约十分之一个 epoch；4090 约 5 小时，5070 Ti 约 7 小时 |
| 片段数 | 384×384、展开 10 步时单卡每批约 5 个片段。展开步数减到 6 约为 9 个；输入再降到 288×288 约为 16 个 |

归一化一项对批次最敏感：每批 5 个片段时 BatchNorm 的批统计量很差，在此条件下它若落后，说明不了大批次下也会落后。这一项按上表把片段数提到 16 左右再比，或三卡合用来跑。三卡合用时每批约 186 帧，展开 10 步约 18 个片段，一个 epoch 约 20 小时；此时须用跨卡同步的 BatchNorm，SVReg 的标准差由各卡的投影汇总后计算，各卡的批次按显存约 3 : 2 : 2 分配。

## 参考

1. [Deploying an externally QAT-trained ONNX Q/DQ model on Hailo-8](https://community.hailo.ai/t/deploying-an-externally-qat-trained-onnx-q-dq-model-on-hailo-8/19782)，Hailo Community。
2. [QAT model to HEF](https://community.hailo.ai/t/qat-model-to-hef/13276)，Hailo Community。
3. Ren, Wang, Hoang, Kuang, LeCun. [The Content–Geometry Tradeoff in World Models: When JEPA Learns Latent Maps](https://arxiv.org/abs/2611.35007)，arXiv 2611.35007，2026。
4. Venkataramanan 等. [Is ImageNet worth 1 video? Learning strong image encoders from 1 long unlabelled video](https://arxiv.org/abs/2310.08584)，ICLR 2024；[Walking Tours 数据集](https://huggingface.co/datasets/shawshankvkt/Walking_Tours)。
5. [I Have a Stream: Making Self-Supervised Learning Work on Continuous Video](https://arxiv.org/abs/2609.40333)，arXiv 2609.40333，2026。
6. Damen 等. [Scaling Egocentric Vision: The EPIC-KITCHENS Dataset](https://arxiv.org/abs/1804.02748)，ECCV 2018。
7. [EgoLive](https://arxiv.org/abs/2604.23570)，arXiv 2604.23570，2026。
8. Ling 等. [DL3DV-10K: A Large-Scale Scene Dataset for Deep Learning-based 3D Vision](https://arxiv.org/abs/2312.16256)，CVPR 2024。
9. Perez, Strub, de Vries, Dumoulin, Courville. [FiLM: Visual Reasoning with a General Conditioning Layer](https://arxiv.org/abs/1709.07871)，AAAI 2018。
10. Tong, Song, Wang, Wang. [VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training](https://arxiv.org/abs/2203.12602)，NeurIPS 2022。
11. Bardes 等. [Revisiting Feature Prediction for Learning Visual Representations from Video](https://arxiv.org/abs/2404.08471)，arXiv 2404.08471，2024。
12. Assran 等. [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985)，arXiv 2506.09985，2025。
