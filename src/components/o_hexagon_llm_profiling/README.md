# o：Hexagon v68 NPU 上的语言模型部署与测量

**摘要** 本组件在 Thundercomm RUBIK Pi 3（Qualcomm QCS6490，Hexagon v68 HTP）上，以四种经由 QNN 的前端部署 SmolLM2-135M-Instruct，并在同一测量协议下比较首 token 时延、prefill 与 decode 速率、CPU 占用与困惑度。三条路径在禁止 CPU 回落的条件下全图运行于 HTP：ExecuTorch QNN（路径 5）、QAIRT 加 Genie（路径 6）与 ONNX Runtime QNN EP（路径 7）；LiteRT 加 QNN TFLite delegate（路径 8b）不满足单分区判据。decode 速率依次约为 52、58（关闭轮询时 54）与 22 tok/s；339 个 token 的 TTFT 依次为 6.30、0.34 与 0.60 s；WikiText-2 上的困惑度依次为 19.37、19.35 与 20.23（float32 参考 18.28）。HTP 性能模式的设置在本板上未生效，全部数字均为默认时钟下的结果。

## 1. 范围与定位

顶层 README 的组件 o：经 QNN 在 Hexagon v68 NPU 上运行 SmolLM2-135M，测量 tokens/s、首 token 时延与内存。本组件不报告内存，只报告速度、CPU 占用与困惑度。视觉推理由 Hailo-8 承担（组件 f），本组件只涉及语言模型。

| 路径 | 前端 | 主机侧产物 | 板端运行时 |
| --- | --- | --- | --- |
| 5 | ExecuTorch Qualcomm backend | `.pte`（kv 模式，AR-1 单图） | `qnn_llama_runner`，板上原生构建 |
| 6 | QAIRT converter + quantizer，Genie | 含 AR-128 与 AR-1 两图的 context binary | `genie-t2t-run` |
| 7 | ONNX Runtime QNN EP | QDQ ONNX（AR-128、AR-1） | onnxruntime 1.26 + onnxruntime-qnn 2.5.0 |
| 8b | LiteRT + QNN TFLite delegate | 全整型 `.tflite`（AR-1） | ai-edge-litert 2.1.2 + `libQnnTFLiteDelegate.so` |

LiteRT-LM 的 NPU 路线（路径 8a）未实施：其 Qualcomm 支持限于 SM8450 以上的 Android 设备。

## 2. 平台

| 项目 | 取值 |
| --- | --- |
| 板卡 | Thundercomm RUBIK Pi 3，QCS6490（`soc_id` 498），8 核，7.1 GiB |
| 系统 | Ubuntu 24.04.5，内核 6.8.0-1084-qcom |
| QNN 运行时 | QAIRT 2.49.0.260730，自 `ubuntu-qcom-iot` PPA 下载后以 `dpkg-deb -x` 解包至私有目录，未经 dpkg 安装 |
| FastRPC | `qcom-fastrpc1` 1.0.15，同样私有解包（沿用 2026-10 的实验） |
| 主机 | llm-server（Fedora 44，x86-64）上的 Ubuntu 24.04 容器（`host/Containerfile`），QAIRT 2.49.0.260730 x86 SDK |

板上访问 HTP 需要 root 与一个影子 `/usr/lib` 的 mount namespace：FastRPC 用户库在 `/usr/lib/dsp` 下寻找 `fastrpc_shell_unsigned_3`，而镜像中该目录不存在。`board/npu-run.sh` 封装了这一环境；直接运行时 `qnn-platform-validator` 报 Unit Test Failed，经此封装后通过。

QAIRT 2.49 的 Python 工具链要求 NumPy 1.26.4 与 onnx 1.16.1，与导出工具链不能共存，故置于容器内单独的虚拟环境，由 SDK 自带的 `check-python-dependency` 安装。导出、量化与 TFLite 工具链的依赖由 `pyproject.toml` 的 `hexagon-host` 与 `hexagon-tflite` 两个 dependency group 管理（二者声明为冲突，各自解析；主依赖的解析结果不变）。ExecuTorch 取 `e47f9ac3` 提交，对 SmolLM2 量化配方的唯一改动见 `host/executorch-v68-smollm2.patch`。

## 3. v68 对模型的约束与静态化

### 3.1 约束

| 约束 | 后果 | 依据 |
| --- | --- | --- |
| HTP 无 FP16 | 全图须整型量化 | Qualcomm TFLite delegate 文档；QCS6490 精度表 |
| 无 16×16 MatMul | KV cache 取 8-bit，注意力两个 MatMul 为 16×8 | ExecuTorch README；issue 15410、18280 |
| 无 prefill/decode 权重共享 | AR-128 与 AR-1 两图各存一份权重 | QNN HTP 文档（权重共享要求 v73 以上） |
| 无 LPBQ | 权重为 8-bit 逐通道 | ExecuTorch README |

### 3.2 静态图（路径 6、7、8b 共用）

`host/static_smollm2.py` 以与 Genie 一致的 I/O 约定重写 SmolLM2：输入为 `input_ids`、加性 `attention_mask`（屏蔽值 −50）、`position_ids_cos/sin`（D/2 维）与各层 `past_key_{l}_in`（转置存放，`[H_kv,1,D,CL−N]`）、`past_value_{l}_in`；输出为 logits 与新 token 的 K/V。缓存由调用方持有。该约定取自一个可运行的 v68 Genie context binary 的元数据。

对 transformers 参考实现的校验：先以 AR-128 图 prefill、再以 AR-1 图逐 token 续写，logits 的最大相对误差为 5.2×10⁻⁴。全部偏差来自 `LpNormalization` 不含 ε（该提示上进入 norm 的最小均方为 9×10⁻³，ε = 10⁻⁵）；Hadamard 旋转的贡献在数值上不可见。

为量化所作的三处改写：

1. **RMSNorm 改为单个 `LpNormalization`。** 分解形式（`x·x` → 均值 → 开方 → 除法）在按张量 16-bit 量化时失效：残差流含 massive activations，`x·x` 的取值范围是其平方，普通 token 的平方被舍入为零。分解形式的 QDQ 模型在 CPU 上即输出乱码；改为 L2 归一化并把 √C·γ 折入后续投影后，输出恢复通顺。
2. **Hadamard 旋转。** R2 离线折入 W_v 与 W_o；R3 在 RoPE 之后在线作用于 q、k，以分摊 8-bit KV 的逐通道离群值。R3 以块对角 1×1 卷积实现：以常量为左操作数的 MatMul 在 HTP 验证中被拒（QNN 错误 3110）。
3. **全部投影为 1×1 卷积**（通道优先布局），使权重取逐输出通道量化。TFLite 路径例外，见 4.4 节。

量化配方：激活 uint16、按张量 MinMax；权重 int8 对称、逐通道；KV cache 及其拼接链为 uint8。标定样本取 WikiText-2 训练集的 24 段，半数套入聊天模板，缓存填充长度随机（`host/calibration.py`），四条路径共用。

## 4. 各路径的实现

### 4.1 路径 5：ExecuTorch QNN

主机上 `llama.py --decoder_model smollm2_135m --soc_model QCM6490 --model_mode kv --max_seq_len 1024 --compile_only`；配方追加 `annotate_kv_8bit`。分区器对全部节点（含 `rms_norm` 与 R3 的 `hadamard_transform`）给出 True，无 CPU 回落。ExecuTorch 只提供 Android 与 OE 交叉编译的构建脚本；板端 runtime 与 `qnn_llama_runner` 以 `board/build_et_runner.sh` 原生构建，codegen 需要 CPU 版 torch 提供的 `torchgen`。kv 模式下 prompt 逐 token 处理。

### 4.2 路径 7：ONNX Runtime QNN EP

`host/quantize_qdq.py` 以 `get_qnn_qdq_config` 生成 QDQ 图，KV 张量经 tensor override 取 uint8，类型交界由 ORT 自动插入转换。板上以 `session.disable_cpu_ep_fallback=1` 建立会话，首次运行在板上编译 HTP context（约 130 s）并缓存为 `*_ctx.onnx`，此后初始化约 1 s。onnxruntime-qnn 的 wheel 自带 QNN 2.49.40 的 stub/skel：其 skel 目录须同时置于 `ADSP_LIBRARY_PATH` 与 `DSP_LIBRARY_PATH` 之首，否则 DSP 载入 2.49.0 的 skel，设备创建报 `QNN_DEVICE_ERROR_INVALID_CONFIG`。

### 4.3 路径 6：QAIRT 与 Genie

直接导入路径 7 的 QDQ 图时 `qairt-converter` 停滞（约 50 CPU 分钟无进展，浮点图仅需约 2 分钟），故改为转换浮点图、以 `qairt-quantizer` 标定（`host/build_genie_bundle.sh`）。Genie 对模型的要求经实测确认如下：

| 要求 | 违反时的现象 | 处理 |
| --- | --- | --- |
| 两图的 graph 名互异，且为 `ar{N}_cl{CL}_1_of_1` | context 生成报重名（转换器以输出文件名命名） | 浮点 DLC 即以最终图名命名 |
| 同一层 K（或 V）在两图的输入、输出上编码完全一致 | Genie 原样拷贝 8-bit 缓存字节，编码不一致时静默错算 | 取路径 7 两图对应张量 uint8 范围的并集，经 overrides 固定 |
| 两图共享的输入编码一致 | 加载时报 `Non-identical quantization parameters`（cos/sin） | RoPE 表固定为 [−1, 1]，mask 固定为 [−50, 0]，均 16-bit |

另有两处标定缺陷导致 Genie 输出乱码，均已排除：`qairt-quantizer` 将所有原始输入按 float32 读取，而 `input_ids` 曾以 int32 写出，标定因此在错误的 token 上进行；8 个标定样本不足以覆盖短上下文时 RoPE 乘积等张量的取值范围，增至与路径 7 相同的 24 个后输出恢复正常。softmax 输出另固定为 [0, 1]。定位过程借助 Genie 的 `dialog.debug.dump-tensors`：以 `qnn-net-run` 回放 Genie 写入的原始字节可逐位复现 Genie 得到的 logits，再在 x86 HTP 模拟器上与浮点图逐张量比较 SQNR（`host/check_dlc.sh`、`host/compare_intermediates.py`）。

### 4.4 路径 8b：LiteRT 与 QNN TFLite delegate（失败）

onnx2tf 将常量权重的 MatMul 与 Gemm 均转为 `BATCH_MATMUL`；LiteRT 在交给委托前要在 CPU 上 prepare 全部算子，而其 `BATCH_MATMUL` 没有 int16×int8 kernel，图无法加载。为此以 TensorFlow 重写同一模型（`host/tf_smollm2.py`），使投影成为 `FULLY_CONNECTED`、归一化成为 `L2_NORMALIZATION`；与 ONNX 浮点图的 logits 误差为 1.3×10⁻⁶。随后以 ai-edge-quantizer 量化，三种配方的结果如下：

| 配方 | 结果 |
| --- | --- |
| int16 激活、int8 attention | 无法加载：LiteRT 没有 int8→int16 的 `QUANTIZE` kernel |
| 全部 int16 激活 | 委托切成 273 个分区 |
| 全部 int8 激活 | 委托切成 213 个分区 |

两种统一精度的变体中，ai-edge-quantizer 将 61 个 `L2_NORMALIZATION` 保留为浮点（两侧插入 DEQUANTIZE/QUANTIZE），v68 无浮点通路，每层都在 norm 处被切开；int16 变体另含 v68 不支持的 16×16 注意力 MatMul。依据设计中的判据（委托单分区全量接管），路径 8b 判为失败，未进入测量。

## 5. 测量协议

`board/bench.py`：一条固定提示词（模板后 339 个 token；Genie 计入其自动添加的 BOS，为 340 个；Qwen 分词器下为 341 个），全部路径使用 ExecuTorch runner 对 smollm2_135m 施加的同一聊天模板；贪心解码，最多生成 128 个 token；每项预热 1 次后测 5 次，报告中位数与极差，两次运行间冷却 15 s。每次运行为独立进程，初始化时间包含模型加载。CPU 占用取自 `/proc/stat`，为运行期间整机各核利用率之和（100 % 为一核满载）及最忙核；它包含系统背景负载与模型加载阶段，是 runner 自身占用的上限。

困惑度：WikiText-2（raw）测试集开头的 4 个 1024-token 窗口，每个窗口从空缓存开始，对第 2 至 1024 个 token 计算负对数似然（共 4092 个）。路径 5 以 runner 的 `--tokenized_prompt` 与 `--dump_logits_path` 取得 uint16 logits，按导出程序中的反量化参数换算（`host/et_logits_qparams.py`）；路径 7 由 runner 的 AR-128 图直接给出；Genie 不暴露 logits，路径 6 以 `qnn-net-run` 逐块执行同一 AR-128 图（`board/ppl_qnn_netrun.py`），缓存编码在输入与输出间一致，故图所见字节与 Genie 拷贝的字节相同。

## 6. 结果

### 6.1 速度与 CPU

中位数 [最小–最大]，每格 5 次运行。

| 路径 | prompt tokens | TTFT s | prefill tok/s | decode tok/s | 初始化 s | CPU 合计 % | 最忙核 % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 ExecuTorch | 339 | 6.300 [6.235–6.383] | 53.8 [53.1–54.4] | 52.2 [51.0–52.5] | 0.48 | 110 [91–127] | 32 [30–34] |
| 6 Genie | 340 | 0.342 [0.341–0.352] | 994.0 [967.1–999.0] | 58.3 [57.7–58.6] | 0.51 | 286 [279–321] | 78 [76–80] |
| 6 Genie，`poll: false` | 340 | 0.342 [0.341–0.353] | 993.0 [962.5–998.0] | 54.1 [53.7–54.3] | 0.51 | 84 [82–90] | 25 [23–29] |
| 7 ORT QNN EP | 339 | 0.600 [0.596–0.618] | 564.8 [548.2–568.6] | 22.1 [21.6–22.2] | 0.96 | 166 [138–222] | 36 [34–51] |
| 对照 Qwen2.5-0.5B（Genie） | 341 | 0.304 [0.300–0.306] | 1121.1 [1116.1–1137.7] | 20.2 [19.9–20.2] | 0.54 | 331 [300–349] | 87 [86–88] |

对照为 Radxa 发布的 Qwen2.5-0.5B v68 Genie 包（以 QAIRT 2.40.1 构建），由本板的 QAIRT 2.49 Genie 加载，只用于校准测量方法。

### 6.2 困惑度

| 模型 | 困惑度 | 相对 float32 |
| --- | --- | --- |
| float32 参考（transformers） | 18.28 | — |
| 5 ExecuTorch QNN | 19.37 | +6.0 % |
| 6 QAIRT + Genie（同一 AR-128 图，经 qnn-net-run） | 19.35 | +5.8 % |
| 7 ORT QNN EP | 20.23 | +10.6 % |

### 6.3 单块 prefill 的 HTP 执行时间

自建的 AR-128、CL = 1024 prefill 图（`host/prefill_bundle.py`），在板上以 `qnn-net-run` 执行 20 次（`board/time_prefill.py`），取 qnn-profile-viewer 报告的 accelerator execute 时间的平均值；prefill 速率为 128 除以该时间。Qwen2.5-0.5B 的值由 6.1 节的 TTFT 折算（341 个 token 分 3 块，0.304 s ÷ 3）。

| 模型 | 来源 | 每块 128 token 的 HTP 时间 | prefill tok/s | 备注 |
| --- | --- | --- | --- | --- |
| Gemma 3 270M | 自建 | 64.0 ms | 约 2000 | 量化后在模拟器上 top-1 一致率只有 26 % |
| LFM2.5-230M | 自建 | 88.7 ms | 约 1443 | 量化后在模拟器上 top-1 一致率只有 55 % |
| Granite 4.0 Nano 350M | 自建 | 227.8 ms | 约 562 | 稠密版 `granite-4.0-350m`；量化后在模拟器上 top-1 一致率只有 0.8 % |
| Qwen2.5-0.5B（对照） | Radxa 现成包 | 约 101 ms（由 TTFT 折算） | 约 1121 | 此前已测 |

HTP 执行时间只取决于算子图与位宽，与量化后的数值是否正确无关；Gemma 3、LFM2.5 与 Granite 的量化配方未针对其架构调整，表中速度可用，但是这三个图的输出还不能直接使用。Gemma 3 的滑动窗口层在图中按全局注意力处理，对 512 个 token 以内的上下文是精确的（`host/static_gemma3.py`）。

## 7. 讨论

- **decode。** 路径 6 最快（58 tok/s），路径 5 次之（52 tok/s）。路径 7 的 decode 只有 22 tok/s，瓶颈在宿主侧：ORT 的图 I/O 为浮点，每步约 47 MB 的 KV 张量在 CPU 上量化后送入、再把输出反量化。
- **prefill 与 TTFT。** 路径 6 与 7 以 AR-128 图处理 prompt，339 个 token 的 TTFT 分别为 0.34 与 0.60 s；路径 5 为 kv 单图模式，prompt 逐 token 处理，同一 prompt 的 TTFT 为 6.3 s。
- **CPU 占用。** 路径 6 在 `poll: true` 下 CPU 合计约 286 %，来自三个线程忙等 HTP 完成；改为 `poll: false` 后降至约 84 %，最忙核由约 78 % 降至约 25 %，代价是 decode 由 58 降至 54 tok/s（−7 %），TTFT 与 prefill 不变。路径 5 约 110 %，路径 7 约 166 %。机体上运动控制器需要固定节拍的 CPU 时间，就此而言 `poll: false` 的路径 6 在速度与 CPU 占用两方面均不劣于其余路径。
- **精度。** 路径 5 与 6 的困惑度几乎相同；路径 7 略高，原因未单独分解，但是三者共用标定样本，差别应来自各自量化器对其余张量的处理。

## 8. 局限

1. **性能模式未生效。** ORT 与 ExecuTorch 均报 HTP power configuration 设置失败（ExecuTorch：`Failed to set powerConfig with error 0x32cc`，RPC polling 返回 13004）。路径 7 在 burst 与 default 下的各项指标在噪声范围内相同，故全部结果均应视为默认时钟下的值。原因尚未定位；板上的 FastRPC 用户库与 PPA 版本相同（1.0.15）。
2. **初始化时间不含首次编译。** 路径 7 首次运行需在板上编译 HTP context（约 130 s），表中为读取缓存后的值。
3. **单一上下文长度。** 全部结果为 CL = 1024；设计中的 CL = 512 未测。
4. **路径 5 的 prefill。** kv 单图模式下的 prompt 处理慢；ExecuTorch 的 hybrid 模式需要 v68 不具备的权重共享，本组件未尝试其他替代。
5. **路径 7 的 I/O。** 剥离图 I/O 的量化节点、使 KV 以 uint8 直接进出，可望显著提高 decode 速率，未实施。

## 9. 复现

主机（llm-server，`/mnt/s8t/inference-engine/qualcomm-qnn`，容器经 `host/in-container.sh` 进入）：

1. `export_onnx.py OUT --cl 1024 --ar 128`：导出并校验静态图（行主序 TFLite 用 `--layout matmul`）。
2. `dump_calibration.py`：写出共用标定样本。
3. 路径 7：`quantize_qdq.py ONNX_DIR OUT --cl 1024 --samples 24`。
4. 路径 6：`build_genie_bundle.sh ONNX_DIR QDQ_DIR CALIB_DIR OUT 1024 35`，再以 `check_dlc.sh` 在模拟器上核对。
5. 路径 5：对 ExecuTorch 应用 `executorch-v68-smollm2.patch`，`llama.py ... --compile_only`；`et_logits_qparams.py` 取 logits 反量化参数。
6. 路径 8b：`dump_weights.py`、`tf_smollm2.py`、`quantize_tflite.py`。
7. 困惑度参考：`ppl_reference.py`。

板端（`~/component-o`，全部经 `board/npu-run.sh` 运行）：`build_et_runner.sh` 构建路径 5 的 runner；`bench.py bench_config.json OUT.jsonl [路径...]` 执行测量协议，`summarize.py` 汇总；`ppl_executorch.py`、`ort_llm_runner.py --ppl` 与 `ppl_qnn_netrun.py` 计算困惑度。原始记录见 `results/`。
