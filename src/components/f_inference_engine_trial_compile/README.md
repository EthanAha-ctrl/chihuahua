# f：Hailo-8 试编译与上板实测

**摘要** 本组件用 Hailo Dataflow Compiler（DFC）3.34.0 把 `fastvit_sa12` 的 ONNX 模型编译为 Hailo-8 的 HEF，并在两块 Hailo-8 上用 HailoRT 4.24.0 实测吞吐、延迟与功耗。按 Hailo Model Zoo v2.20.0 的官方模型脚本，并追加 `compiler_optimization_level=max` 编译后，所得 HEF 为单 context，单卡实测 1113.4 FPS，双卡 2226.1 FPS，硬件延迟 8.03 ms，与官方 HEF 在 0.1% 以内一致。默认编译级别下吞吐只有 273.3 FPS。量化后的分类准确率尚未测量。

## 1. 环境

| 用途 | 主机 | 软件 |
| --- | --- | --- |
| 编译 | `fedora`：Fedora 44，RTX 6000 Ada 48 GB，内存 15.9 GB | DFC 3.34.0，TensorFlow 2.18.0（GPU），本目录的独立 uv 项目 |
| 上板 | `llm-server`：Fedora 44，内核 7.1.12，两块 Hailo-8 M.2 模组（PCIe `02:00.0`、`04:00.0`） | `hailo_pci` 4.24.0（DKMS），固件 4.24.0，HailoRT 4.24.0（由 `reference/hailort` 源码编译） |

DFC 固定了 numpy 1.26.4 与 scipy 1.12.0，与仓库顶层环境冲突，因此本目录是独立的 uv 项目（[pyproject.toml](pyproject.toml)）。DFC wheel 须从 Hailo Developer Zone 登录下载，放到 `artifacts/` 下，不随仓库分发。

上板环境由 [setup_board.sh](setup_board.sh) 搭建（见第 4 节），它处理了以下要点：

- 驱动仓库 `hailort-drivers` v4.24.0 的 `make install_dkms` 按 hailort 主仓库的目录布局引用 `common/include`，在独立驱动仓库中须以 `COMMON_INCLUDE_DIRECTORY=<repo>/reference/hailort/common/include` 覆盖。
- 驱动按 `hailo/hailo8_fw.bin` 加载固件。固件须在模块加载之前就位，否则 probe 以 `-2` 失败，须卸载后重新加载模块。
- 在 Fedora 的 CMake 4 上编译 HailoRT 须加 `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` 与 `-DCMAKE_INSTALL_LIBDIR=lib`；其自带 protobuf 装入 `lib64`，须在 `hailort/external/protobuf-install` 下建 `lib -> lib64` 链接。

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

## 4. 复现

以下命令均从仓库根目录执行。产物写入 `artifacts/`（已被 gitignore）。

### 4.1 外部依赖

| 依赖 | 版本 | 获取方式 | 用于 |
| --- | --- | --- | --- |
| Hailo Model Zoo | v2.20.0 | submodule `reference/hailo_model_zoo` | 模型脚本 `fastvit_sa12.alls` |
| HailoRT | 4.24.0 | submodule `reference/hailort` | `hailortcli`、`libhailort` |
| hailort-drivers | 4.24.0 | submodule `reference/hailort-drivers` | `hailo_pci` 驱动与 udev 规则 |
| `fastvit_sa12` ONNX 与官方 HEF | Model Zoo v2.20.0 | `download.sh --with-hailo-fastvit-sa12`，ONNX 解压到 `artifacts/f/fastvit_sa12.onnx` | 编译输入；对照 |
| Imagenette2-320 | fast.ai | `download.sh --with-imagenette`，解压到 `artifacts/imagenette2-320/` | 校准集 |
| Hailo-8 固件 | 4.24.0 | `download.sh --with-hailo8-firmware`，校验 MD5 | 驱动加载 |
| Dataflow Compiler wheel | 3.34.0 | 须登录 Hailo Developer Zone 手动下载，放到 `artifacts/` 下（见 [pyproject.toml](pyproject.toml)） | 编译 |

`download.sh` 是 bash 脚本，在 macOS 与 Linux 上均可执行，两者命令不同之处按 `uname -s` 分支。它默认还会下载组件 d 的动捕数据（33.4 MB），并初始化 `reference/ai4animationpy` 后为其打补丁。

### 4.2 编译主机

要求：Linux x86-64，NVIDIA GPU（AdaRound 在 GPU 上运行），可用内存不少于 13 GB。

```bash
git submodule update --init reference/hailo_model_zoo
./download.sh --with-hailo-fastvit-sa12 --with-imagenette
cd src/components/f_inference_engine_trial_compile
uv sync && source .venv/bin/activate

# max 级别：约 2.2 h（AdaRound 约 99 min，编译约 33 min）。memlog.sh 记录进程会话的内存占用。
setsid python trial_compile.py \
    --onnx ../../../artifacts/f/fastvit_sa12.onnx \
    --alls ../../../reference/hailo_model_zoo/hailo_model_zoo/cfg/alls/generic/fastvit_sa12.alls \
    --calib-dir ../../../artifacts/imagenette2-320/train \
    --out-dir ../../../artifacts/f/fastvit_sa12_max \
    --performance > ../../../artifacts/f/fastvit_sa12_max.log 2>&1 &
./memlog.sh $! > ../../../artifacts/f/fastvit_sa12_max.rss.log &
wait

# 默认级别：复用同一量化 HAR，只重跑编译阶段（约 80 s）。
mkdir -p ../../../artifacts/f/fastvit_sa12_default
ln -s ../fastvit_sa12_max/fastvit_sa12.quantized.har ../../../artifacts/f/fastvit_sa12_default/
python trial_compile.py \
    --onnx ../../../artifacts/f/fastvit_sa12.onnx \
    --alls ../../../reference/hailo_model_zoo/hailo_model_zoo/cfg/alls/generic/fastvit_sa12.alls \
    --calib-dir ../../../artifacts/imagenette2-320/train \
    --out-dir ../../../artifacts/f/fastvit_sa12_default \
    --from-stage compile

# 第 3 节的估计 FPS、context 数，以及权重数据块的比对。
python inspect_hef.py info ../../../artifacts/f/fastvit_sa12_max/fastvit_sa12.hef
python inspect_hef.py info ../../../artifacts/HAILO-fastvit_sa12-hailo8-v2.20.0.hef
python inspect_hef.py compare <同一量化 HAR 两次 max 级别编译所得的两份 HEF>
```

### 4.3 上板主机

要求：Linux x86-64，Hailo-8 PCIe 模组，以及 `sudo dnf install dkms kernel-devel-$(uname -r) cmake gcc-c++ make git curl unzip`（Fedora 包名）。

```bash
git submodule update --init reference/hailort reference/hailort-drivers
./download.sh --with-hailo-fastvit-sa12 --with-hailo8-firmware
src/components/f_inference_engine_trial_compile/setup_board.sh
```

[setup_board.sh](setup_board.sh) 依次执行三步，每一步也可单独执行（`hailort`、`driver`、`verify`）：

1. `hailort`：把 HailoRT 编译并安装到 `artifacts/f/hailort-4.24.0/`，不需要 root。
2. `driver`：**以 sudo 执行**，会询问密码。依次完成以下操作：
   - 以 DKMS 安装 `hailo_pci`（源码复制到 `/usr/src/hailo_pci-4.24.0/`）；
   - 把固件安装为 `/lib/firmware/hailo/hailo8_fw.bin`；
   - 安装 `/etc/udev/rules.d/51-hailo-udev.rules`（设备节点权限 0666）并重新加载 udev 规则；
   - 卸载并重新加载 `hailo_pci`。
3. `verify`：`hailortcli scan` 与 `fw-control identify`。

把编译主机上的 HEF 复制到上板主机的同一相对路径后，执行 benchmark：

```bash
src/components/f_inference_engine_trial_compile/bench.sh \
    artifacts/HAILO-fastvit_sa12-hailo8-v2.20.0.hef \
    artifacts/f/fastvit_sa12_default/fastvit_sa12.hef \
    artifacts/f/fastvit_sa12_max/fastvit_sa12.hef
```

[bench.sh](bench.sh) 对每块卡单独测一次，再以全部卡组成的 VDevice 测一次，每种模式 15 s，batch 1。结果写入 `artifacts/f/bench/`：每块卡生成 csv 与 log，全部卡只生成 log，原因是 `hailortcli` 在多设备时不支持 `--csv`。

## 5. 局限

- 量化后的分类准确率尚未测量。官方报告量化后 top-1 为 76.7%（浮点 79.8%）；我们的 HEF 用 Imagenette 校准，只能在其 10 类上评估，无法与官方数字直接对照。
- `hailortcli benchmark` 输入随机数据，测得的吞吐与延迟不含主机端预处理。
- AdaRound 在 GPU 上是否逐位确定，我们没有测过；重新编译所得的量化参数与本文的 HEF 是否完全一致就不知道了。

## 参考

1. [hailo-ai/hailo_model_zoo](https://github.com/hailo-ai/hailo_model_zoo) v2.20.0，`hailo_model_zoo/cfg/alls/generic/fastvit_sa12.alls`、`hailo_model_zoo/core/main_utils.py`（`compile_model`）。
2. [hailo-ai/hailort](https://github.com/hailo-ai/hailort) v4.24.0。
3. [hailo-ai/hailort-drivers](https://github.com/hailo-ai/hailort-drivers) v4.24.0，`linux/pcie/Makefile`、`common/pcie_common.c`。
4. P. K. A. Vasu, J. Gabriel, J. Zhu, O. Tuzel, A. Ranjan. FastViT: A Fast Hybrid Vision Transformer using Structural Reparameterization. ICCV 2023. arXiv:2303.14189.
