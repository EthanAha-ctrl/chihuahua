# f：Hailo-8 试编译与上板实测

**摘要** 本组件用 Hailo Dataflow Compiler（DFC）3.34.0 把 `fastvit_sa12` 的 ONNX 模型编译为 Hailo-8 的 HEF，并在两块 Hailo-8 上用 HailoRT 4.24.0 实测吞吐、延迟与功耗。按 Hailo Model Zoo v2.20.0 的官方模型脚本，并追加 `compiler_optimization_level=max` 编译后，所得 HEF 为单 context，单卡实测 1113.4 FPS，双卡 2226.1 FPS，硬件延迟 8.03 ms，与官方 HEF 在 0.1% 以内一致。默认编译级别下吞吐只有 273.3 FPS。量化后的分类准确率尚未测量。

## 1. 环境

| 用途 | 主机 | 软件 |
| --- | --- | --- |
| 编译 | `fedora`：Fedora 44，RTX 6000 Ada 48 GB，内存 15.9 GB | DFC 3.34.0，TensorFlow 2.18.0（GPU），本目录的独立 uv 项目 |
| 上板 | `llm-server`：Fedora 44，内核 7.1.12，两块 Hailo-8 M.2 模组（PCIe `02:00.0`、`04:00.0`） | `hailo_pci` 4.24.0（DKMS），固件 4.24.0，HailoRT 4.24.0（由 `reference/hailort` 源码编译） |

DFC 固定了 numpy 1.26.4 与 scipy 1.12.0，与仓库顶层环境冲突，因此本目录是独立的 uv 项目（[pyproject.toml](pyproject.toml)）。DFC wheel 须从 Hailo Developer Zone 登录下载，放到 `artifacts/` 下，不随仓库分发。

上板环境的搭建要点：

- 驱动仓库 `hailort-drivers` v4.24.0 的 `make install_dkms` 按 hailort 主仓库的目录布局引用 `common/include`，在独立驱动仓库中须以 `COMMON_INCLUDE_DIRECTORY=<repo>/reference/hailort/common/include` 覆盖。
- 驱动按 `hailo/hailo8_fw.bin` 加载固件。固件须在模块加载之前就位，否则 probe 以 `-2` 失败，须卸载后重新加载模块。
- 在 Fedora 的 CMake 4 上编译 HailoRT 须加 `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` 与 `-DCMAKE_INSTALL_LIBDIR=lib`；其自带 protobuf 装入 `lib64`，须在 `external/protobuf-install` 下建 `lib -> lib64` 链接。

## 2. 编译流程

[trial_compile.py](trial_compile.py) 分三个阶段，每个阶段把产物写入输出目录，后一阶段可用 `--from-stage` 从前一阶段的产物重跑：

1. **parse**：`translate_onnx_model` 把 ONNX 转为 HAR。`fastvit_sa12` 的起止节点为 `input.1` 与 `Gemm_314`，耗时 3 s。
2. **optimize**：加载 Model Zoo 的 `fastvit_sa12.alls`（`optimization_level=4`，即 AdaRound；片上归一化；卷积激活按 99.99 百分位截断），用 1024 张校准图量化。
3. **compile**：生成 HEF 与编译后的 HAR。`--performance` 追加 `performance_param(compiler_optimization_level=max)`，与 `hailomz compile --performance` 对只有 generic 模型脚本的网络所做的处理相同。

校准集取自 Imagenette（ImageNet 的 10 类子集），预处理沿用 Model Zoo：短边双三次缩放到 ⌊224/0.9⌋，中心裁剪 224。编译主机上没有 ImageNet，因此我们的量化参数与官方 HEF 不同。

优化阶段的资源开销：

- AdaRound 共 71 块，每块 104 至 150 s，总计 5913 s。
- 进程峰值内存 12.1 GB。以 9 GB 内存加 2 GB swap 为上限的首次运行在第 8 块被 OOM 终止。
- `compiler_optimization_level=max` 的编译耗时约 1950 s，默认级别为 77 s。max 级别下日志会出现两次 `Mapping Failed (Timeout)`，那是 parallel splits 搜索超时，编译器随后完成单 context 映射。

## 3. 结果

下表中，编译器估计值读自 HEF 的 `bottleneck_fps` 字段；实测用 `hailortcli benchmark`，batch 1，每种模式 15 s，FPS 取 streaming 模式。

| HEF | 编译设置 | context 数 | 估计 FPS | 单卡实测 FPS | 双卡实测 FPS | 硬件延迟 | 每卡平均功耗 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Model Zoo v2.20.0 官方 | `--performance`，ImageNet 校准 | 1 | 1114.5 | 1113.4 | 2226.0 | 8.04 ms | 2.81 W |
| 本组件，默认级别 | 默认，Imagenette 校准 | 1 | 273.6 | 273.3 | 546.3 | 12.70 ms | 1.37 W |
| 本组件，max 级别 | `--performance`，Imagenette 校准 | 1 | 1114.5 | 1113.4 | 2226.2 | 8.03 ms | 2.85 W |

观察：

- 四份 HEF（含两次 max 级别编译）的实测吞吐都在编译器估计值的 0.15% 以内，`bottleneck_fps` 可以作为单卡吞吐的可靠估计。
- 双卡吞吐为单卡的 2.00 倍；双卡时主机到卡的输入流量约 2.7 Gbit/s。
- batch 8 的吞吐与 batch 1 相同，硬件延迟增加约 0.6 ms。单 context 模型没有 context 切换开销可供 batch 摊薄。
- 同一量化 HAR 两次以 max 级别编译所得的 HEF，权重数据块逐字节相同，差异只在时间戳与 `mapping` 字段；两者实测吞吐与延迟相同。
- 量化后输出层 SNR 为 18.83 dB。`matmul2`（由 `Reshape_226` 转译，位于第 4 阶段的 attention）在优化阶段报告输入形状不符合预期，对精度的影响就不知道了。
- 功耗为 HailoRT 读取的片上传感器值，整块 M.2 模组的功耗会更高，高多少就不知道了。

## 4. 局限

- 量化后的分类准确率尚未测量。官方报告量化后 top-1 为 76.7%（浮点 79.8%）；我们的 HEF 用 Imagenette 校准，只能在其 10 类上评估，无法与官方数字直接对照。
- `hailortcli benchmark` 输入随机数据，测得的吞吐与延迟不含主机端预处理。
- 产物位于两台主机的 `artifacts/f/` 下（已被 gitignore），不在仓库中。

## 参考

1. [hailo-ai/hailo_model_zoo](https://github.com/hailo-ai/hailo_model_zoo) v2.20.0，`hailo_model_zoo/cfg/alls/generic/fastvit_sa12.alls`、`hailo_model_zoo/core/main_utils.py`（`compile_model`）。
2. [hailo-ai/hailort](https://github.com/hailo-ai/hailort) v4.24.0。
3. [hailo-ai/hailort-drivers](https://github.com/hailo-ai/hailort-drivers) v4.24.0，`linux/pcie/Makefile`、`common/pcie_common.c`。
4. P. K. A. Vasu, J. Gabriel, J. Zhu, O. Tuzel, A. Ranjan. FastViT: A Fast Hybrid Vision Transformer using Structural Reparameterization. ICCV 2023. arXiv:2303.14189.
