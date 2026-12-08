# o3：Moonshine Streaming Tiny 音频编码器在 Hexagon v68 HTP 上的部署设计

## 摘要

本文给出在 Thundercomm RUBIK Pi 3（Qualcomm QCS6490，Hexagon v68 HTP）上部署 `moonshine-ai/moonshine-streaming-tiny` 的顶层设计。该模型以 16 kHz 原始波形为输入，前端与编码器共 9.46M 参数，输出 50 Hz、320 维的特征。设计的硬约束为全图运行于 HTP：自 int16 PCM 起的分帧、逐帧 CMVN、asinh 压缩、因果卷积与六层滑动窗口注意力均不得落到 CPU。v68 对该模型施加两项主要限制：QNN 无 Asinh 算子，须作代数分解；无 16×16 MatMul，注意力的 K 与 V 须取 8-bit。编码器建立两种静态图：固定时长的 E-fix 与每步 320 ms、带状态的 E-stream。测量对象为每步的 HTP 执行时间、实时率、CPU 占用，以及量化特征与浮点特征的一致性。本组件处于设计阶段，尚无实测结果；第 8 节所列事项待定。Whisper 已不在考虑之列。

## 1. 范围与定位

组件 o 的第三个子组件，总览见[上级 README](../README.md)。范围是音频特征提取模型在 v68 HTP 上的自建部署路径及其速度与精度的测量。主机工具链、板端运行环境与 v68 的约束沿用 [o1](../o1_profiling/README.md)。

状态：设计阶段，未开始实现。

## 2. 对象模型

事实取自模型卡、`config.json`、transformers 主干的 `modeling_moonshine_streaming.py`，以及 `model.safetensors` 头部的逐张量统计。

| 项目 | 取值 | 来源 |
| --- | --- | --- |
| 参数总量 | 44 054 721（模型卡写 34M，二者相差一个词表矩阵的大小） | safetensors 头部 |
| 前端 + 编码器 | 9 461 121（前端 2.07M，6 层 7.39M） | safetensors 头部 |
| 解码器侧 | 34 593 600（词嵌入 10.49M，6 层 12.31M，位置表 1.31M，输出头 10.49M，未绑定） | safetensors 头部 |
| 输入 | 16 kHz 原始波形，无 log-mel | 源码、`preprocessor_config.json` |
| 前端 | 每 80 样本一帧，不重叠；逐帧 CMVN（ε = 1e-6）；asinh(k·x)，k 为可学习标量；Linear 80→320；SiLU；因果 Conv1d 320→640（k = 5，s = 2）；SiLU；因果 Conv1d 640→320（k = 5，s = 2） | 源码 |
| 编码器输出 | 50 Hz，320 维 | 源码 |
| 编码器层 | 6 层，8 头，FFN 1280，GELU，pre-norm；LayerNorm 无偏置，增益为 γ + 1 | 源码、配置 |
| 编码器注意力 | 无位置编码；滑动窗口依次为 (16,4)、(16,4)、(16,0)、(16,0)、(16,4)、(16,4)，即向左 16 帧（含自身）、向右 4 帧 | 源码、配置 |
| 累计前瞻 | 4 层 × 4 帧 = 16 帧 = 320 ms（模型卡的 80 ms 为单层值） | 由窗口推得 |
| 适配器 | 在编码器输出上加可学习绝对位置表（4096 项，约 81.9 s 上限）；两侧维度相同，投影为恒等 | 源码 |
| 解码器 | 6 层，8 头，SwiGLU 式 FFN，自注意力用 RoPE（40 维中旋转 32 维），交叉注意力的 K/V 可缓存 | 源码 |
| 词表、语言、许可 | 32768；英语；MIT | 配置、模型卡 |
| 官方 WER | LibriSpeech test-clean 4.49 %，test-other 12.09 % | 模型卡 |

源码中窗口掩码只在传入 `attention_mask` 时构造，缺省时各层为全局双向注意力。该行为读自源码的前 81 %，须在已安装的 transformers 上实测确认后，再据此建立浮点参考。

## 3. 全图运行于 HTP 的后果

| 环节 | v68 上的情况 | 设计处理 |
| --- | --- | --- |
| 输入 | 原始 int16 PCM 与 16-bit 量化张量同构（scale = 1/32768） | 图的输入直接取 PCM，宿主侧不做浮点转换，输入量化无损 |
| 分帧 | Reshape | 图内 |
| 逐帧 CMVN | ReduceMean、Sub、Mul、Rsqrt 均有；帧方差跨越约十个数量级，16-bit 均匀量化下安静帧会塌缩 | 图内；对比原式与等价改写（先除以帧内最大绝对值，方差落入 [1/80, 1]，仅在方差接近 ε 的静音帧上与原式不同） |
| asinh | QAIRT 2.49 的 `QnnOpDef.h` 有 Asin，无 Asinh | 分解为 sign(x)·log(\|x\| + sqrt(x² + 1))，k 折入常数 |
| 因果卷积 | Conv2d 加显式左填充 | 图内；流式形态下左侧 4 帧作为状态 |
| 注意力 MatMul | v68 无 16×16 MatMul（o1 第 3 节） | K、V 取 8-bit，Q 与注意力权重 16-bit；精度的主要风险点 |
| 窗口掩码 | 静态形状下为常数加性掩码 | 图内常数 |

Moonshine 官方的 ORT 量化把前端单独成文件，其余部分才用整型激活，可见前端对量化敏感。

## 4. 图的形态

静态形状下编码器建立两种图。

| 图 | 输入 | 状态 | 用途 |
| --- | --- | --- | --- |
| E-fix | 固定 T 秒的 PCM（T 待定，拟取 10 s，500 帧） | 无 | 与 transformers 整段前向逐项对照；吞吐上限 |
| E-stream | 每步 320 ms 的 PCM（5120 样本，16 帧） | 两个卷积的左侧尾部；各层过去 15 帧的 K/V（8-bit）；四个前瞻层各 4 帧待定输入 | 部署形态；输出相对输入滞后 320 ms |

E-stream 的正确性依据：编码器无位置编码且窗口局部，过去帧的 K/V 一经算出即固定。E-stream 的浮点输出须与 E-fix 逐帧一致，然后才进入量化。

## 5. 流程

流程沿用 o1 的 `host/prefill_bundle.py`，每步失败即停止：

1. 静态图对 transformers 参考实现校验。
2. 导出 ONNX。
3. 以 LibriSpeech dev-clean 的片段标定。
4. `qairt-converter`、`qairt-quantizer`（激活 16-bit，权重 8-bit 逐通道，K/V 8-bit）、`qnn-context-binary-generator` 生成 v68 的 context binary。
5. 在 x86 HTP 模拟器上核对量化输出。
6. 在板上以 `qnn-net-run` 计时。

评测取 LibriSpeech test-clean。

## 6. 测量协议

| 测量 | 方法 |
| --- | --- |
| 全图在 HTP | context binary 生成日志与 `qairt-dlc-info` 中无 CPU 回退节点 |
| 编码时间 | qnn-profile-viewer 的 accelerator execute 时间；E-stream 报每步时间与实时率（处理时间 ÷ 音频时长），E-fix 报每 T 秒 |
| CPU 占用 | o1 第 4.2 节的 `/proc/stat` 协议，在连续多步的单进程运行期间采样 |
| 特征一致性 | 量化与浮点编码器输出的余弦相似度与相对误差，按层给出，用以定位失真来源 |
| 任务级一致性 | 量化特征经浮点解码器的 WER，对比全浮点的 WER |
| 板端与模拟器 | 模拟器逐步产生的输入与状态经 `qnn-net-run` 在板上重放，逐步比对输出 |

## 7. 计划的文件与依赖

| 路径 | 内容 |
| --- | --- |
| `host/static_moonshine.py` | E-fix 与 E-stream 的静态图，含 asinh 分解与 CMVN 两种写法 |
| `host/audio_bundle.py` | 校验、导出、标定、量化、context binary、模拟器核对，一条命令 |
| `host/calibration_audio.py` | LibriSpeech 片段的读取 |
| `host/consistency.py` | 特征一致性与 WER |
| `board/time_encoder.py` | 板上计时与 CPU 占用 |
| `results/` | 原始记录 |

`pyproject.toml` 的 `hexagon-host` 组须新增 `soundfile`（FLAC 解码）与 `jiwer`（WER）。llm-server 的 `venv-host` 中 transformers 已含 `moonshine_streaming`。

## 8. 待定事项

1. **解码器的归属。** 编码器特征目前只有 Moonshine 自身的解码器能消费。若纳入本组件，须增加 AR-1 的解码图，自注意力与交叉注意力的 K/V 均取 8-bit，适配器的位置表并入图内；o1 尚未做过自建 decode 图，这是新路径。若只做编码器，WER 由主机上的浮点解码器给出。
2. **对 o2 的依赖。** 原设计中 o3 依赖 o2，理由是 log-mel 计算的放置沿用 o2 的结论。Moonshine 无 log-mel，前端在图内，该理由不再成立；拟改为只依赖 o1。
3. **完成判据的口径。** “每 30 s 音频的编码时间”是 Whisper 的口径，拟改为每步 320 ms 的 HTP 时间与实时率。上级 README 中 o3 一行随之更新。
4. **E-fix 的时长 T。** 拟取 10 s。

## 9. 局限

1. **尚无实测。** 本文全部内容为设计；速度、CPU 占用与一致性的数字均未取得。
2. **性能模式未生效。** o1 第 6 节的该项局限同样适用于本组件，结果将是默认时钟下的值。
3. **论文未读。** 模型卡所引论文的 PDF 未能读取，结构事实由源码取得；论文报告的延迟数字与对 Whisper tiny 的对比就不知道了。
4. **仅英语。** 本检查点只支持英语。
