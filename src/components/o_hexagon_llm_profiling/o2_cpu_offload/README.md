# o2：CPU 负载向 Adreno GPU 的转移

组件 o 的第二个子组件，总览见[上级 README](../README.md)。状态：未开始。

## 1. 范围

语言模型在 HTP 上运行时占用的 CPU 时间须让给小脑 MLP，后者以固定节拍运行于 CPU。本组件把这部分负载移出 CPU，试验 NPU 与 Adreno GPU 分层执行，并在新的配置下重新 profile。

依赖：o1（自建模型的端到端运行）。

## 2. 步骤

1. **按线程归因 CPU 时间。** o1 测得 Qwen2.5-0.5B 经 Genie 运行时 CPU 合计 331 %、最忙核 87 %。已知的来源在宿主侧：Genie 轮询 HTP 完成的忙等线程、采样、KV 缓存拷贝与 FastRPC 调用。各项各占多少须先测明。
2. **宿主侧措施。** 关闭轮询等不改变图划分的手段，测其对 CPU 占用与 decode 速率的影响。
3. **NPU 与 GPU 分层。** 把若干层交给 QNN GPU 后端，其余留在 HTP，测量速度与 CPU 占用。Adreno 支持 FP16，量化后失真严重的层可在 GPU 上以浮点执行。GPU 后端自身需要 CPU 线程驱动 OpenCL 队列，这一开销计入结果。

## 3. 待查

RUBIK Pi 3 的 Ubuntu 镜像是否提供 QNN GPU 后端所需的 Adreno Vulkan Compute 驱动，开始时须先查明。

## 4. 完成判据

语言模型运行期间，固定节拍控制环的周期抖动与整机 CPU 占用，相对 o1 配置的变化。

## 5. QNN GPU 后端的初步实测（2026-12-08）

### 5.1 驱动

第 3 节的待查项需改述：QNN GPU 后端（QAIRT 2.49 的 `libQnnGpu.so`、`libQairtGpu.so`）在运行时加载 `libOpenCL.so` 或 `libOpenCL_Adreno.so`，不引用 Vulkan。镜像本身不含任何 OpenCL 实现：内核以主线 `msm` DRM 驱动 GPU（无 `kgsl`），用户态为 Mesa 25.2.8（freedreno/turnip）。

| 项目 | 结果 |
| --- | --- |
| 软件包 | Qualcomm PPA 的 `qcom-adreno-cl1`、`qcom-adreno-common1` 1.855.6 及其依赖、ocl-icd、clinfo；以 `dpkg-deb -x` 解包至 `~/component-o/adreno-1.855`，未经 dpkg 安装 |
| 设备节点 | `libgsl` 同时含 kgsl 与 msm DRM 两套后端，本板上经 `/dev/dri/renderD128`，不需要 `kgsl` |
| clinfo | Adreno 635，OpenCL 3.0，`cl_khr_fp16`；单次分配上限 911 MiB，2D image 上限 16384×16384 |
| QNN 验证器 | `qnn-platform-validator --backend gpu`：Unit Test Passed；前提是在私有目录中补一个 `libOpenCL.so` 符号链接 |

运行时环境：`LD_LIBRARY_PATH` 以 `adreno-1.855/usr/lib/aarch64-linux-gnu` 为首，`OCL_ICD_VENDORS` 指向 `adreno-1.855/etc/OpenCL/vendors`；无需 root，也无需 o1 为 HTP 设置的 mount namespace。内核日志中反复出现 GMU 的 `HFI_H2F_MSG_GX_BW_PERF_VOTE ... timed out`，其对 GPU 计算的影响尚不清楚。

### 5.2 Gemma 3 270M 的 AR-128 prefill 图

以 o1 的静态图（AR 128，CL 1024）转换出不含量化覆盖的 FP32 DLC，经 `qnn-net-run` 在 GPU 后端执行。o1 的 `*_float.dlc` 不可直接使用：其中已写入固定编码（输入为 uFxp_16，图中含 117 个 Convert）。

**障碍一：卷积之后的 `LpNormalization`。** 凡 `LpNormalization` 紧接 1×1 卷积，graph finalize 即失败（错误码 6020，`QNN_GRAPH_ERROR_CREATE_FAILED`，后端不给出原因）；同一算子单独使用或接在 embedding 之后均正常。该组合以逐级截断的单层图定位。改用分解形式 x / √(mean(x²) + ε) 后可以通过，FP32 下误差为 1.4×10⁻⁶。由此 GPU 图与 HTP 图的归一化写法不能共用：HTP 需要单个 `LpNormalization`（16-bit 量化下分解形式失效），GPU 需要分解形式。

**障碍二：262144 宽的 logits 输出。** 层的计算正确，输出层的结果不正确：

| 图 | GPU 执行时间（每块 128 token） | logits 相对浮点 | 第 17 层 KV 相对浮点 |
| --- | --- | --- | --- |
| 18 层，词表截短为 16384 | 657 ms | 相对误差 1.5×10⁻³，top-1 一致率 99.2 % | 相对误差 1.2×10⁻³ |
| 18 层，完整词表 262144 | 716 ms | 仅 0.8 % 的值非零，top-1 一致率 0 % | 相对误差 7.9×10⁻³ |

推测原因是 image 尺寸上限：每像素 4 通道，262144 ÷ 4 = 65536，大于 16384；但是这一点未经直接验证。可行的改法为将输出层拆成多个不超过 16384 宽的输出，或使 prefill 只输出最后一个位置的 logits。

### 5.3 对第 2 节步骤 3 的含义

- **速度。** GPU 执行 18 层约 657 ms，HTP 执行整个模型 64 ms（o1 第 6.3 节），前者约为后者的 10 倍。此为 FP32 结果；FP16 未测，预计至多快约 2 倍，仍远慢于 HTP。以速度为目的的分层不成立。
- **精度。** 把量化失真严重的少数层放到 GPU 上以浮点执行，在技术上可行，代价是每块增加数十毫秒的 GPU 时间。
- **CPU 占用。** `qnn-net-run` 进程的 CPU 占用为 70–80 %，含模型加载；GPU 执行期间的 CPU 占用尚未单独测量。

板上的产物：`~/component-o/debs/adreno/`（6 个 deb）、`~/component-o/adreno-1.855/`（解包的驱动）、`~/component-o/gpu-probe/`（各探针图）；llm-server 上为 `out/gpu-probe/`。生成探针图的脚本尚未纳入仓库。
