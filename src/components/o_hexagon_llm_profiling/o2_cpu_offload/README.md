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
