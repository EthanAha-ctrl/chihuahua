# o1：三个语言模型在 Hexagon v68 NPU 上的自建路径与速度测量

本组件在 Thundercomm RUBIK Pi 3（Qualcomm QCS6490，Hexagon v68 HTP）上经 QNN 为三个小型语言模型建立自建部署路径并测量其速度：Gemma 3 270M、LFM2.5-230M 与 Qwen2.5-0.5B。本组件尚在进行中：Gemma 3 与 LFM2.5 的自建 prefill 图已测，Qwen2.5-0.5B 的自建路径未打通，其数字来自 Radxa 的现成包；三个模型的自建 decode 图与端到端运行均未做。每块 128 个 token 的 HTP 执行时间依次为 64.0、88.7 与约 101 ms，对应 prefill 速率约 2000、1443 与 1121 tok/s。Qwen2.5-0.5B 另有经 Genie 的端到端结果：341 个 token 的 TTFT 为 0.304 s，decode 为 20.2 tok/s。Gemma 3 与 LFM2.5 的量化输出目前不可用，二者的 decode 速率与端到端 TTFT 未测。HTP 性能模式的设置在本板上未生效，全部数字均为默认时钟下的结果。

## 1. 范围与定位

组件 o 的第一个子组件，总览见[上级 README](../README.md)。范围是三个模型各自的自建路径：AR-128 的 prefill 图、AR-1 的 decode 图，以及经 Genie 的端到端运行；测量单块 prefill 时间、端到端 TTFT、decode 速率与 CPU 占用。本组件只对速度负责，量化输出的正确性由 o4 解决。视觉推理由 Hailo-8 承担（组件 f），本组件只涉及语言模型。

完成判据：三个模型均有自建 context binary，并在板上实测上述四项。当前状态如下。

| 模型 | 自建 prefill 图 | 自建 decode 图 | 端到端运行 |
| --- | --- | --- | --- |
| Gemma 3 270M | 已测 | 未做 | 未做 |
| LFM2.5-230M | 已测 | 未做 | 未做 |
| Qwen2.5-0.5B | 未做 | 未做 | 仅 Radxa 现成包 |

现有产物如下。

| 模型 | 来源 | 主机侧产物 | 板端运行时 |
| --- | --- | --- | --- |
| Gemma 3 270M | 自建 | AR-128、CL = 1024 的 prefill context binary | `qnn-net-run` |
| LFM2.5-230M | 自建 | AR-128、CL = 1024 的 prefill context binary | `qnn-net-run` |
| Qwen2.5-0.5B | Radxa 发布的 v68 Genie 包（以 QAIRT 2.40.1 构建） | — | `genie-t2t-run`（QAIRT 2.49） |

## 2. 平台

| 项目 | 取值 |
| --- | --- |
| 板卡 | Thundercomm RUBIK Pi 3，QCS6490（`soc_id` 498），8 核，7.1 GiB |
| 系统 | Ubuntu 24.04.5，内核 6.8.0-1084-qcom |
| QNN 运行时 | QAIRT 2.49.0.260730，自 `ubuntu-qcom-iot` PPA 下载后以 `dpkg-deb -x` 解包至私有目录，未经 dpkg 安装 |
| FastRPC | `qcom-fastrpc1` 1.0.15，同样私有解包（沿用 2026-10 的实验） |
| 主机 | llm-server（Fedora 44，x86-64）上的 Ubuntu 24.04 容器（`host/Containerfile`），QAIRT 2.49.0.260730 x86 SDK |

板上访问 HTP 需要 root 与一个影子 `/usr/lib` 的 mount namespace：FastRPC 用户库在 `/usr/lib/dsp` 下寻找 `fastrpc_shell_unsigned_3`，而镜像中该目录不存在。`board/npu-run.sh` 封装了这一环境；直接运行时 `qnn-platform-validator` 报 Unit Test Failed，经此封装后通过。

QAIRT 2.49 的 Python 工具链要求 NumPy 1.26.4 与 onnx 1.16.1，与导出工具链不能共存，故置于容器内单独的虚拟环境，由 SDK 自带的 `check-python-dependency` 安装。导出与量化工具链的依赖由 `pyproject.toml` 的 `hexagon-host` 与 `hexagon-tflite` 两个 dependency group 管理（二者声明为冲突，各自解析；主依赖的解析结果不变）。

## 3. v68 对模型的约束

| 约束                    | 后果                                   | 依据                                      |
| --------------------- | ------------------------------------ | --------------------------------------- |
| HTP 无 FP16            | 全图须整型量化                              | Qualcomm TFLite delegate 文档；QCS6490 精度表 |
| 无 16×16 MatMul        | KV cache 取 8-bit，注意力两个 MatMul 为 16×8 | ExecuTorch README；issue 15410、18280     |
| 无 prefill/decode 权重共享 | AR-128 与 AR-1 两图各存一份权重               | QNN HTP 文档（权重共享要求 v73 以上）               |
| 无 LPBQ                | 权重为 8-bit 逐通道                        | ExecuTorch README                       |

## 4. 测量协议

### 4.1 单块 prefill 的 HTP 执行时间

`host/prefill_bundle.py` 为每个自建模型生成 AR-128、CL = 1024 的 prefill 图：静态图先对 transformers 参考实现校验，再导出 ONNX，以 WikiText-2 训练集的 24 段标定，经 `qairt-converter`、`qairt-quantizer`（激活 16-bit，权重 8-bit 逐通道，KV cache 8-bit）与 `qnn-context-binary-generator` 生成 v68 的 context binary，最后在 x86 HTP 模拟器上以一个标定样本计算与浮点图的 top-1 一致率。

`board/time_prefill.py` 在板上以 `qnn-net-run` 执行该 context binary 20 次，取 qnn-profile-viewer 报告的 accelerator execute 时间的平均值；prefill 速率为 128 除以该时间。

### 4.2 端到端测量（Qwen2.5-0.5B）

`board/bench.py`：一条固定提示词，套入 ChatML 模板后在 Qwen 分词器下为 341 个 token；贪心解码，最多生成 128 个 token；预热 1 次后测 5 次，报告中位数与极差，两次运行间冷却 15 s。每次运行为独立进程，初始化时间包含模型加载。CPU 占用取自 `/proc/stat`，为运行期间整机各核利用率之和（100 % 为一核满载）及最忙核；它包含系统背景负载与模型加载阶段，是 runner 自身占用的上限。

## 5. 结果

### 5.1 单块 prefill 的 HTP 执行时间

Qwen2.5-0.5B 的值由 5.2 节的 TTFT 折算（341 个 token 分 3 块，0.304 s ÷ 3）。

| 模型           | 来源        | 每块 128 token 的 HTP 时间 | prefill tok/s | 备注                        |
| ------------ | --------- | --------------------- | ------------- | ------------------------- |
| Gemma 3 270M | 自建        | 64.0 ms               | 约 2000        | 量化后在模拟器上 top-1 一致率只有 26 % |
| LFM2.5-230M  | 自建        | 88.7 ms               | 约 1443        | 量化后在模拟器上 top-1 一致率只有 55 % |
| Qwen2.5-0.5B | Radxa 现成包 | 约 101 ms（由 TTFT 折算）   | 约 1121        | 端到端结果见 5.2 节              |

HTP 执行时间只取决于算子图与位宽，与量化后的数值是否正确无关；Gemma 3 与 LFM2.5 的量化配方未针对其架构调整，表中速度可用，但是这两个图的输出还不能直接使用。Gemma 3 的滑动窗口层在图中按全局注意力处理，对 512 个 token 以内的上下文是精确的（`host/static_gemma3.py`）。

### 5.2 Qwen2.5-0.5B 的端到端结果

中位数 [最小–最大]，5 次运行。

| 模型 | prompt tokens | TTFT s | prefill tok/s | decode tok/s | 初始化 s | CPU 合计 % | 最忙核 % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B（Genie） | 341 | 0.304 [0.300–0.306] | 1121.1 [1116.1–1137.7] | 20.2 [19.9–20.2] | 0.54 | 331 [300–349] | 87 [86–88] |

## 6. 局限

1. **两个自建模型的输出不可用。** Gemma 3 270M 与 LFM2.5-230M 量化后的 top-1 一致率分别为 26 % 与 55 %，量化配方尚未针对其架构调整。
2. **两个自建模型只有 prefill。** 二者的 decode 速率、端到端 TTFT 与 CPU 占用未测。
3. **性能模式未生效。** ExecuTorch 与 ONNX Runtime 的 QNN 运行时在本板上均报 HTP power configuration 设置失败（ExecuTorch：`Failed to set powerConfig with error 0x32cc`，RPC polling 返回 13004），故全部结果均应视为默认时钟下的值。原因尚未定位；板上的 FastRPC 用户库与 PPA 版本相同（1.0.15）。
4. **单一上下文长度。** 全部结果为 CL = 1024。
5. **Qwen2.5-0.5B 未测困惑度**，其 Genie 包以 QAIRT 2.40.1 构建，由本板的 QAIRT 2.49 Genie 加载。

## 7. 复现

主机（llm-server，`/mnt/s8t/inference-engine/qualcomm-qnn`，容器经 `host/in-container.sh` 进入）：`prefill_bundle.py REPO OUT_DIR --samples 24` 生成并核对一个模型的 prefill context binary。

板端（`~/component-o`，全部经 `board/npu-run.sh` 运行）：`time_prefill.py CONTEXT_BIN INPUT_LIST OUT.json --ar 128 --runs 20` 测量单块 prefill；`bench.py bench_config.json OUT.jsonl` 执行端到端测量，`summarize.py` 汇总。原始记录见 `results/`。
