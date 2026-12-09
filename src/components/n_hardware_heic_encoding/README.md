# n：硬件 HEIC 编码

本组件研究以 SoC 内的硬件视频编码器，把视频流的每一帧编码为 HEIC 图像，即恒定质量的全帧内（intra-only）HEVC 帧。
目标平台为 Radxa Dragon Q8B（Snapdragon 8cx Gen 3，SC8280XP）。
Q8B 到货前，实验在 Thundercomm RUBIK Pi 3（QCS6490）上进行。

- 全帧内可行。 QCS6490 板上的 downstream msm_vidc 驱动以 `Video GOP Size` = 0 使每帧均为 IDR；`Prepend SPS and PPS to IDR` = 1 时每帧前带 VPS、SPS、PPS，每帧可独立解码（`results/stream_probe/summary.md`）。
- 恒定质量可设。 恒定质量（CQ）码率模式与取值 [1, 100] 的 `Constant Quality` 控件被固件接受。1536×1536 的全帧内帧在 `Constant Quality` = 1 时为 9.4 至 19.0 KB（平涂插画素材）。码率预算取 10 Mbps：双目 30 fps 下每帧可用 20 833 B，上述帧大小为其 0.45 至 0.91 倍；双目 60 fps 下为 0.91 至 1.82 倍（第 3.2、4.1 节）。
- 左眼 I 帧、右眼 P 帧的备选结构。 把一对双目帧编为一个 I 帧与一个 P 帧，在 30 对/s、均匀视差不超过 128 px 时每对比全帧内少 30% 至 31%；右眼帧不再是独立的 HEIC 图像（第 3.5 节）。
- 吞吐: 宏块率相同的两路 1536×1536@60 并发会话以每路 55 至 58 fps 运行，CPU 负载约为 0.4 核（第 3.4 节）。
- 目标平台的驱动未定。 mainline 内核中，SC8280XP 的节点经回退兼容串 `qcom,sm8250-venus` 匹配：启用 `CONFIG_VIDEO_QCOM_IRIS` 时由 iris 接管，其编码器能力表把码率模式限定为 VBR 与 CBR；未启用时由 Venus 接管，Venus 实现了 CQ（第 3.6 节）。

本文档的状态：第 3.2 至 3.5 节为实验平台上的实测，其输入均为 1536×1536 的 NV12，经 GStreamer 的 `v4l2h265enc` 送入编码器，档次为驱动默认值。逐帧时延、`LOWLATENCY_MODE`、Main Still Picture 档次与相机画面尚未测，见第 5 节。

## 1. 范围与定位

本组件对应顶层 README 的组件 n：

> Encode every frame of the video stream as a HEIC image, that is an intra-only HEVC frame at constant quality, with the hardware video encoder of the Snapdragon 8cx Gen 3 on the Q8B.

在视频数据流（`vendor/components/video_transmission/dataflow.canvas`）中，本组件位于高分辨率全视场 RGB8 缓冲与 CPU 端 RFC 7798 RTP 封装之间。数据流给出的输入为双目 1520×1520@60 的 RGB8，输出为每帧一个 IDR 的 HEVC 码流。编码器实际接受的输入为 NV12，1520×1520 的帧被编码为 1536×1536，且 SPS 不带 conformance window（第 3.1 节）。RGB8 至 NV12 的色彩转换、1520 至 1536 的补边以及解码端的裁剪由哪个组件承担尚未确定，三者均未进入第 3 节的实测。

不在本组件范围内的内容：

- ==`.heic` 容器封装。链路上传输的是 RFC 7798 的 HEVC NAL 单元，不需要容器。==

## 2. 平台

| 项目    | 实验平台                                                                                                | 目标平台                                                                                                      |
| ----- | --------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| 板卡    | Thundercomm RUBIK Pi 3                                                                              | Radxa Dragon Q8B                                                                                          |
| SoC   | QCS6490（设备树 `qcom,sc7280`）                                                                          | SC8280XP                                                                                                  |
| 视频 IP | VPU20，单 pipe（固件 `vpu20_p1`）                                                                         | VPU20，4 pipe（mainline 固件名 `vpu20_p4`）                                                                     |
| 系统    | Ubuntu 24.04.5，内核 6.8.0-1084-qcom                                                                   | 未定                                                                                                        |
| 视频驱动  | downstream msm_vidc，模块 `iris_vpu`，由 `linux-modules-6.8.0-1084-qcom` 提供（`kernel/ubuntu/qcom/video/`） | 若用 mainline 内核则为 iris 或 Venus，见 3.6 节                                                                     |
| 视频节点  | 设备树 `video-codec@aa00000`，`qcom,qcm6490-iris-vpu`                                                   | `sc8280xp.dtsi` 中 `video-codec@aa00000`，`"qcom,sc8280xp-iris", "qcom,sm8250-venus"`，`status = "disabled"` |
| 固件    | video-firmware 2.4.2（构建于 2024-11-12）                                                                | —                                                                                                         |
| 访问    | `ssh ubuntu@q6490`                                                                                  | —                                                                                                         |

## 3. 驱动能力查证

### 3.1 实验平台：downstream msm_vidc

在 `/dev/video33`（`msm_vidc_encoder`）上以 `VIDIOC_QUERY_EXT_CTRL` 与 `VIDIOC_QUERYMENU` 枚举控件，以 `VIDIOC_ENUM_FMT` 与 `VIDIOC_ENUM_FRAMESIZES` 枚举格式。msm_vidc 的控件集合依赖当前的 CAPTURE 格式：默认格式为 H.264 时，码率模式菜单只有 VBR、CBR、MBR；把 CAPTURE 设为 HEVC 后，菜单增加 CQ，并出现 HEVC 专属控件。下表为 CAPTURE 设为 HEVC、OUTPUT 设为 NV12 1520×1520 时的结果。

| 控件或格式                      | 取值                                                         | 与本组件的关系                         |
| -------------------------- | ---------------------------------------------------------- | ------------------------------- |
| OUTPUT 格式                  | NV12、NV21、Q08C（Qualcomm nv12 UBWC）                         | 输入取 NV12                        |
| CAPTURE 格式                 | H.264、HEVC；                                                | HEIC 格式只在解码器 `/dev/video32` 上出现 |
| 分辨率                        | 128 至 4096；1520×1520 的 NV12 被对齐为 1536×1536                 | 实测均以 1536×1536 送入；对齐粒度未测        |
| Video Bitrate Mode         | {0: VBR, 1: CBR, 2: Constant Quality, 3: MBR}，默认 VBR       | CQ 可选                           |
| Constant Quality           | [1, 100]，步长 1，默认 90                                        | CQ 下的质量参数                       |
| PROFILE（HEVC）              | {Main, Main Still Picture, Main 10, Main 10 Still Picture} | 未设置过，实测均为驱动默认档次                 |
| Prepend SPS and PPS to IDR | [0, 1]，默认 0                                                | 使每帧可独立解码                        |
| LOWLATENCY_MODE            | [0, 1]，默认 0                                                | 未设置过，S3 的自变量                    |

控件存在只说明接口层面可设。经码流验证的控件为 `Video Bitrate Mode`、`Constant Quality` 与 `Prepend SPS and PPS to IDR`，以及本表未列的 `Video GOP Size`（`results/stream_probe/summary.md` 与第 3.2 节）。码流的 CTB 为 32×32，1520×1520 的帧被编码为 1536×1536，SPS 不带 conformance window；1536 宽的帧被固件分为 2 个 tile 列，每帧因此含 2 个相互独立的 VCL NAL。

### 3.2 恒定质量下的帧大小

GOP Size = 0，`Prepend SPS and PPS to IDR` = 1，`Constant Quality` 取控件的最小值 1。帧大小为三帧平均，含参数集。三种 1536×1536 的画面为：居中原生裁剪；同图居中裁出 2656×2656 后缩至 1536×1536；SMPTE 测试图。

| Constant Quality | 原生裁剪（B/帧） | 缩放（B/帧） | SMPTE（B/帧） | 双目 60 fps 码率（按缩放素材，Mbps） |
| ---------------- | --------- | ------- | ---------- | --------------------- |
| 1                | 9 447     | 18 966  | 38 965     | 18.2                  |

### 3.3 规格上限

| 帧尺寸与声明帧率            | 宏块率（MB/s，16×16） | 结果                   |
| ------------------- | --------------- | -------------------- |
| 2 路 1536×1536@60 并发 | 1 105 920（合计）   | 完成（每路 600 帧，第 3.4 节） |

两路 1536×1536@60 的并发会话合计同为 1 105 920 MB/s。驱动的准入上限由其报错读出：全部会话的宏块数之和不超过 77 522 MB（`msm_vidc_check_core_mbpf`），4K 会话不超过 2 路（`msm_vidc_check_max_sessions`）。

### 3.4 CPU 负载

“核数”指 CPU 时间除以墙钟时间，板上共 8 核。

| 量                              | 第一轮               | 第二轮               |
| ------------------------------ | ----------------- | ----------------- |
| 空闲基线，全系统忙碌核数                   | 0.80              | 0.76              |
| 2 路帧源（无编码器），GStreamer 核数       | 未留存               | 0.03              |
| 2 路帧源（无编码器），全系统忙碌核数            | 0.95              | 0.97              |
| 2 路编码，GStreamer 核数（user / sys） | 0.39（0.24 / 0.15） | 0.43（0.20 / 0.24） |
| 2 路编码，全系统忙碌核数                  | 1.34              | 2.12              |
| 每帧字节数                          | 19 K              | 19 K              |

两路合计的 CPU 时间按线程分解如下。线程名取自 `/proc/[pid]/task/*/stat`，内核将其截断为 15 个字符。

| 线程 | 承担的工作 | 第一轮（核） | 第二轮（核） |
| --- | --- | --- | --- |
| `imagefreeze0:sr` | 将原始帧送入编码器，含原始帧至 V4L2 输入缓冲的拷贝 | 0.263 | 0.264 |
| `v4l2h265enc0:sr` | 取出码流缓冲并写文件 | 0.102 | 0.132 |
| `gst-launch-1.0` | 主线程 | 0.013 | 0.027 |
| `filesrc0:src` | 读源图 | 0.009 | 0.012 |
| `irq/209-msm-vidc`（内核线程） | 编码器的中断处理 | 0.025 | 0.022 |

1. CPU 侧的开销约为 0.4 核。 两路 GStreamer 进程合计 0.39 至 0.43 核，约为 8 核的 5%；帧源本身为 0.03 核。0.4 核不足以完成每秒 120 帧的 1536×1536 HEVC 编码，编码运算位于 CPU 之外。
2. 最大的一项为原始帧的拷贝。 送帧线程约占三分之二。每帧 NV12 为 3.54 MB，两路共 120 帧/s，即约 425 MB/s 的内存拷贝。以 dmabuf 零拷贝输入应可去除这一项，但是这块板的 msm_vidc 是否支持就不知道了。
3. 帧率接近实时。 每路 55.1 至 57.9 fps，由帧数除以墙钟时间得到，含管线启动时间，所以略低于 60。但是逐帧的出帧间隔是否稳定就不知道了，本次未记录逐帧时间戳。
4. 全系统计数受后台作业影响。 第二轮的 2.12 核中，`qnn-net-run` 占 0.818 核，`kswapd0` 占 0.327 核，均与编码无关。
5. 固件未拒绝。 两路的宏块率合计 1 105 920 MB/s，与第 3.3 节中被拒绝的单路 3072×1536@60 相同。

由此得到计算负载的划分：

| 位置 | 工作 |
| --- | --- |
| VPU 硬件与固件（CPU 之外） | 帧内预测、变换与量化、CABAC 熵编码、环路滤波、码率控制、VPS/SPS/PPS 的生成 |
| CPU 内核态 | 驱动与固件之间的 HFI 消息收发、中断处理 |
| CPU 用户态 | 缓冲入队与出队的 ioctl、原始帧拷贝、码流读出，以及其后的 RTP 分包 |

第一行依据的是硬件编码器的一般架构，实测支持的只是 CPU 侧开销的量级。素材为重复的平涂插画帧，相机画面的帧更大，码流读出的开销随之上升。CPU 时间随 DVFS 的工作频率变化。

### 3.5 双目帧对的 I/P 编码

作为降低码率的备选，把一对双目帧编为一个 I 帧（左眼）与一个 P 帧（右眼），以视间预测代替右眼的帧内编码。

**方法。** 单路会话，1536×1536、声明帧率 60 fps，按左、右、左、右的顺序送帧，每秒 30 对；`Video GOP Size` = 1，`Constant Quality` = 1，`Prepend SPS and PPS to IDR` = 1。msm_vidc 中 `Video GOP Size` 为相邻两个 I 帧之间的 P 帧数，取 1 时 I 帧与 P 帧交替（`results/stream_probe/summary.md`），帧型序列因此为 I P I P，右眼的 P 帧参考同一对中左眼的 I 帧，帧对之间没有依赖。左眼帧为第 3.2 节的壁纸缩放至高 1728 后的一个 1536×1536 窗口，右眼帧为同一窗口水平平移一个均匀视差；相邻帧对的窗口横移 8 px、纵移 2 px。每种视差编 30 对，帧大小含参数集；对照为同一组帧的全帧内编码（GOP Size = 0）。测量由 `board/stereo_probe.py` 实现，于 2026-12-08 进行，其时板上内核已更新为 6.8.0-1089-qcom，下表即其生成的 `summary.md`。

| 帧型（左眼 / 右眼） | 视差（px） | 左眼帧均值（B） | 右眼帧均值（B） | 右眼 / 左眼 | 每对（B） | 双目码率（Mbps） | 墙钟时间（s） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| I / P | 0 | 21 192 | 4 285 | 0.20 | 25 478 | 6.11 | 1.28 |
| I / P | 8 | 21 192 | 4 489 | 0.21 | 25 681 | 6.16 | 1.35 |
| I / P | 32 | 21 192 | 4 562 | 0.22 | 25 754 | 6.18 | 1.27 |
| I / P | 64 | 21 192 | 4 628 | 0.22 | 25 820 | 6.20 | 1.34 |
| I / P | 128 | 21 192 | 4 959 | 0.23 | 26 151 | 6.28 | 1.29 |
| I / P | 256 | 21 192 | 14 460 | 0.68 | 35 652 | 8.56 | 1.27 |
| I / I | 8 | 18 563 | 18 616 | 1.00 | 37 179 | 8.92 | 1.33 |

双目码率按每秒 30 对计。墙钟时间为 60 帧的用时，含管线启动。

1. **该结构可行。** 7 种情形均完成，固件未拒绝，帧型序列与预期一致。60 帧用时 1.27 至 1.35 s，标称为 1.00 s。
2. **视差不超过 128 px 时，右眼帧为左眼帧的 0.20 至 0.23 倍。** 每对 25 478 至 26 151 B，比全帧内的 37 179 B 少 30% 至 31%；双目码率由 8.92 Mbps 降至 6.11 至 6.28 Mbps。
3. **运动搜索的水平范围位于 128 与 256 px 之间。** 视差为 256 px 时右眼帧增至 14 460 B，为左眼帧的 0.68 倍，每对只比全帧内少 4%。
4. **P 帧存在约 4.3 KB 的下限。** 视差为 0、左右两帧完全相同时，P 帧仍为 4 285 B。该结构的收益因此以约 31% 为限。
5. **I 帧比全帧内时大 14%。** 同一组左眼帧在 I/P 结构下为 21 192 B，在全帧内时为 18 563 B；固件在有 P 帧时为何给 I 帧更多比特，就不知道了。

该结构下每一对可以独立解码，丢失 I 帧只影响当前一对，时间方向上没有依赖，并且只占用一路会话。右眼的 P 帧不能独立解码，也不能封装为独立的 HEIC 图像；采用该结构即改变第 1 节所引的定义，即每一帧均为全帧内的 HEVC 帧。均匀视差是最有利的情形：真实双目的视差随深度变化，有遮挡，两个传感器的噪声与曝光彼此独立，真实画面下的 P 帧大小就不知道了。右眼帧的 PSNR 未测。

### 3.6 目标平台：mainline 内核

查证对象为 torvalds/linux master，于 2026-12-07 读取；`venus/core.c` 与 `iris_probe.c` 的设备匹配表于 2026-12-08 重新读取。

| 驱动 | 事实 | 出处 |
| --- | --- | --- |
| Venus | `venc.c` 将 `V4L2_MPEG_VIDEO_BITRATE_MODE_CQ` 映射为 `HFI_RATE_CONTROL_CQ`；CQ 且 `const_quality` 非零时设置 `HFI_PROPERTY_CONFIG_HEIC_FRAME_QUALITY` | `venc.c`，`venc_set_properties()` |
| Venus | 该属性只在 `pkt_session_set_property_6xx()` 中有处理分支，HFI 4xx 无 | `hfi_cmds.c` |
| Venus | 菜单允许 VBR、CBR、CQ；`CONSTANT_QUALITY` 取 [0, 100]，默认 0；HEVC 档次含 Main Still Picture | `venc_ctrls.c`，`venc_ctrl_init()` |
| Venus | `venus_dt_match[]` 无 SC8280XP 专属条目，也无 `sc8280xp_res`；含 `qcom,sm8250-venus` → `sm8250_res`（`HFI_VERSION_6XX`，`num_vpp_pipes = 4`），该条目与 `sm8250_res` 位于 `#if (!IS_ENABLED(CONFIG_VIDEO_QCOM_IRIS))` 之内 | `core.c` |
| iris | `iris_dt_match[]` 不含 `qcom,sc8280xp-iris`；含 `qcom,sm8250-venus` → `sm8250_data`，无预处理条件 | `iris_probe.c` |
| 设备树 | SC8280XP 的节点为 `"qcom,sc8280xp-iris", "qcom,sm8250-venus"`，`status = "disabled"`，两个驱动都只能经回退兼容串 `qcom,sm8250-venus` 匹配 | `sc8280xp.dtsi` |
| iris | `iris_set_bitrate_mode_gen1()` 与 `_gen2()` 都含 CQ 分支 | `iris_ctrls.c` |
| iris | gen1（`inst_fw_cap_sm8250_enc`、`inst_fw_cap_gen1_ar50lt_enc`）与 gen2（sm8550、milos、ar50lt）的全部 `BITRATE_MODE` 条目均为 `.max = V4L2_MPEG_VIDEO_BITRATE_MODE_CBR`，掩码只含 VBR 与 CBR | `iris_hfi_gen1.c`，`iris_hfi_gen2.c` |
| iris | 全部能力表中无 `CONSTANT_QUALITY` 条目 | 同上 |

由此，mainline 内核下 SC8280XP 由哪个驱动接管取决于内核配置：

| `CONFIG_VIDEO_QCOM_IRIS` | 接管的驱动 | CQ |
| --- | --- | --- |
| 启用 | iris（`sm8250_data`，HFI gen1） | 不开放：能力表只含 VBR 与 CBR |
| 未启用 | Venus（`sm8250_res`，HFI 6xx） | 代码路径存在：菜单含 CQ，HFI 6xx 有 `HFI_PROPERTY_CONFIG_HEIC_FRAME_QUALITY` 的处理分支 |

顶层 README 第 n 项中 "The mainline Venus driver exposes this as the constant-quality bitrate mode of its HEVC encoder" 一句，只在后一种配置下适用于 SC8280XP。以上是读源码的结论：设备树节点默认为 disabled，SC8280XP 的固件能否由 `sm8250_res` 加载并接受 CQ，就不知道了。Radxa 为 Q8B 提供的 BSP 内核是否采用 msm_vidc，也不知道。

SM8350 与 SC8280XP 的 iris 支持另有补丁系列 "media: iris: introduce SM8350 and SC8280XP support"（v3，2026-05）。其评审中提到 SC8280XP 固件来自不同的源分支，命名未定。该系列是否已合入，以及是否启用编码器，就不知道了：lore 检索返回 HTTP 403，可见的补丁片段只含 SM8350 的数据。

## 4. 设计约束的估算

### 4.1 码率预算与全帧内帧大小

设链路码率为 R，摄像头数为 N_cam = 2，帧率为 f，单帧分辨率为 W × H = 1520 × 1520（编码后为 1536 × 1536，bpp 相差约 2%）。每帧平均可用的比特数为

  b = R / (N_cam · f)，  bpp = b / (W · H)。

码率预算取 R = 10 Mbps，对应双目 1536×1536、30 fps 的工作点，于 2026-12-08 确定。下表同时列出 f = 60 fps 的情形。`video_transmission/lists.md` 的 256 kbps 与 `dataflow.canvas` 箭头标注的 1 Mbps（占位值）尚未随之更新。

| R | f | b | 每帧字节 | bpp |
| --- | --- | --- | --- | --- |
| 10 Mbps | 30 fps | 166 667 bit | 20 833 B | 7.2×10⁻² |
| 10 Mbps | 60 fps | 83 333 bit | 10 417 B | 3.6×10⁻² |

第 3.2 节的实测给出全帧内帧大小的下限参考。平涂插画素材在 `Constant Quality` = 1 时为 9 447 至 18 966 B，即 0.032 至 0.064 bpp，在 30 fps 下为每帧预算的 0.45 至 0.91 倍，在 60 fps 下为 0.91 至 1.82 倍。1 是该控件的最小值（第 3.1 节），CQ 模式下帧大小无法靠该控件再降；相机画面含传感器噪声，帧只会更大，所以 30 fps 下的余量有限，60 fps 下全帧内编码超出预算。此外，CQ 模式不约束码率，帧大小随画面内容变化，而链路给出的是固定的字节数。

按帧对计，30 对/s 下每对的预算为 41 667 B。第 3.5 节测得全帧内为每对 37 179 B，左眼 I 帧、右眼 P 帧的结构在均匀视差不超过 128 px 时为 25 478 至 26 151 B。

### 4.2 吞吐

双目输入的像素率为 2 · 1520² · 60 ≈ 277.2 Mpix/s，按 1536 对齐后约 283.1 Mpix/s，即 1 105 920 MB/s。实验平台上，两路 1536×1536@60 的并发会话以每路 55 至 58 fps 运行（第 3.4 节），单路 2048×2048@60（983 040 MB/s）完成 3 帧，单路 3072×1536@60 与 3840×2160@60 被固件拒绝（第 3.3 节）。实验平台因此以两路会话承载双目输入，不能以单路拼接帧承载。逐帧的出帧间隔是否稳定尚未测。SC8280XP 有 4 条 pipe，单路拼接帧须在 Q8B 上测定。10 Mbps 预算对应的工作点为双目 30 fps，像素率减半；第 3.5 节以单路 1536×1536@60 的会话交替送入左、右眼帧，即以一路会话承载双目 30 fps。

### 4.3 结果的可迁移性

| 项                          | 可否迁移到 Q8B                   | 依据                |
| -------------------------- | --------------------------- | ----------------- |
| V4L2 控件语义、码流结构、质量参数与帧大小的关系 | 大体可以，前提是 Q8B 的内核也用 msm_vidc | 同属 VPU20，HFI 接口同代 |
| 吞吐与单帧时延                    | 不可                          | pipe 数为 1 与 4     |
| mainline 路径                | 不可                          | 3.6 节             |

## 5. 实验设计与完成情况

| 编号 | 实验 | 已完成 | 尚未完成 |
| --- | --- | --- | --- |
| S1 | 能力确认 | CQ 与全帧内（GOP Size = 0）的组合被固件接受；1536×1536、2048×2048 可编，单路 3072×1536@60 与 3840×2160@60 被拒（`results/stream_probe/summary.md`，第 3.3 节） | 档次 Main Still Picture；设置后读回控件值 |
| S2 | 码流合规 | 每帧均为 `IDR_W_RADL`，每帧前带 VPS/SPS/PPS；经 `host/wrap_heic.py` 封装后 PC 端 ffmpeg 8.0 可解码（`results/stream_probe/summary.md`） | libde265 解码 |
| S3 | 时延与吞吐 | 两路并发 60 fps 的平均帧率与 CPU 负载（第 3.4 节） | `LOWLATENCY_MODE` 开与关；每帧从 OUTPUT `QBUF` 到 CAPTURE `DQBUF` 的时延（`CLOCK_MONOTONIC`，p50 与 p99）；最大帧率 |
| S4 | 质量与帧大小 | `Constant Quality` = 1 时的每帧字节数，素材为平涂插画与 SMPTE 测试图（第 3.2 节） | 相机画面或公开测试序列；PSNR 与 SSIM |
| S5 | 双目帧对的 I/P 编码 | 均匀视差 0 至 256 px 下的左、右眼帧大小，对照为全帧内（第 3.5 节） | 真实双目画面；右眼帧的 PSNR；运动搜索范围的确切值 |

S1 不再尝试单路 3072×1536：该规格已知被固件拒绝（第 3.3 节）。S4 的素材优先取 IMX477 的实拍样片，其次为公开测试序列。

已完成的实测全部经 GStreamer 的 `v4l2h265enc` 进行，没有逐帧时间戳。S3 的逐帧时延须由板端以 Python `ctypes` 直接调用 V4L2 的 ioctl 与 `mmap` 来记录，该程序尚未实现。板端现有脚本依赖 GStreamer 与系统自带的 `python3`，`load_probe.py` 另需 PIL；主机端现有脚本只用标准库。若后续分析需要 NumPy 等依赖，由 `pyproject.toml` 的 dependency group 管理，该 group 尚未建立。

## 6. 目录结构与使用方法

沿用组件 o 的 `board/`、`host/`、`results/` 划分。已实现的为码流探测、第 3.4 节的负载测量与第 3.5 节的帧对编码。码流探测以 8 组控件配置各编 12 帧 1536×1536 的 SMPTE 测试图，解析参数集的位置与帧型，结果为：`Video GOP Size` = 0 时每帧均为 IDR，`Prepend SPS and PPS to IDR` = 1 时每个 IDR 前依次带 VPS、SPS、PPS；第 5 节实验的程序待设计批准后实现。

```
src/components/n_hardware_heic_encoding/
  README.md
  board/
    stream_probe.sh      8 组推流与环境记录
    scan_hevc.py         NAL 与 slice header 解析，生成 summary.json 与 summary.md
    load_probe.py        第 3.4 节的两路并发编码与 CPU 时间记录
    stereo_probe.py      第 3.5 节的左眼 I 帧、右眼 P 帧编码与逐帧大小
  host/
    run_stream_probe.py  拷贝 board/ 至板上、运行、取回结果
    wrap_heic.py         在 PC 上将 HEVC 码流的第一帧不经重编码地封装为 HEIC
  results/
    stream_probe/        summary.md、summary.json、configs.tsv、env.txt
    cq_sweep/            第 3.2 节的 2 张源图，photo.png 与 scaled.png
```

板上工作目录为 `~/component-n`，码流保留在 `~/component-n/stream_probe/streams/`，不取回主机。

码流探测的结果在仓库根目录以一条命令复现：

```
uv run --no-project python src/components/n_hardware_heic_encoding/host/run_stream_probe.py
```

该命令在 PowerShell 与 POSIX shell 中相同。主机侧只用 Python 标准库以及 PATH 中的 `ssh` 与 `scp`，`--no-project` 使 uv 不同步项目依赖；板端只用 GStreamer 与系统自带的 `python3`。默认目标为 `ubuntu@q6490`，可用 `--target` 与 `--remote-dir` 改变；任何一步失败都以非零状态退出并给出失败的命令。已在板上工作目录清空的条件下运行，所得 8 组码流的字节数与 `results/stream_probe/summary.md` 中一致。

板上也可直接运行：`bash board/stream_probe.sh OUT_DIR`。

第 3.4 与 3.5 节的测量在板上直接运行，没有主机端的包装，结果留在板上，不取回主机：

```
python3 board/load_probe.py OUT_DIR
python3 board/stereo_probe.py OUT_DIR
```

两个脚本都需要 GStreamer、带 PIL 的 `python3` 以及免密的 `sudo dmesg`，输出 `summary.md`、`summary.json` 与 `env.txt` 于 `OUT_DIR`；`stereo_probe.py` 另在 `OUT_DIR/streams/` 保留码流。`load_probe.py` 在某一路管线失败时将该用例记为失败，并附管线报错与同一时段内核日志中的 msm_vidc 行；`stereo_probe.py` 在管线失败或帧型序列不符时以非零状态退出。失败的会话会留在驱动的实例表中并继续占用准入额度，须以 `sudo modprobe -r iris_vpu` 后 `sudo modprobe iris_vpu` 重新加载模块来清除。

HEIC 封装在 PC 上进行，参数为码流文件或含 `.265` 文件的目录，输出 `.heic` 于同一目录：

```
uv run --no-project python src/components/n_hardware_heic_encoding/host/wrap_heic.py STREAM_OR_DIR
```

第 3.2、3.3 节的板端步骤尚无仓库内的脚本。

## 7. 局限与待定事项

- 第 3.2 节的素材为平涂插画与测试图，不含传感器噪声；相机画面在同一 `Constant Quality` 下的帧大小以 S4 为准。
- 第 3.2、3.3 节的板端步骤以临时脚本完成，尚不能由仓库内的命令复现。
- 单路 3072×1536@60 在实验平台上不可行（第 3.3 节）；单路拼接帧的吞吐与 CPU 负载须在 Q8B 上测定。
- 第 3.3 节的拒绝针对单个会话，其判据未定。
- 第 3.4 节的素材为重复的平涂插画帧，未记录逐帧时间戳，全系统计数受板上后台作业影响；零拷贝输入未经验证。
- 第 3.5 节的视差为均匀平移，不含遮挡与传感器噪声；右眼帧的画质未测，运动搜索范围只定出区间。
- Q8B 所用内核与视频驱动未定。3.6 节只覆盖 mainline 情形，且只到读源码的层面。
- 全部实测的输入为 1536×1536 的 NV12，档次为驱动默认值。RGB8 至 NV12 的转换、1520 至 1536 的补边、Main Still Picture 档次与 `LOWLATENCY_MODE` 均未测；驱动对帧尺寸的对齐粒度未测。
- 4.1 节的 10 Mbps 预算下，平涂插画素材的全帧内帧在 30 fps、`Constant Quality` = 1 时为每帧预算的 0.45 至 0.91 倍，余量有限；相机画面的帧大小未测，CQ 模式也不约束码率。
- `video_transmission/lists.md` 与 `dataflow.canvas` 中的码率仍为 256 kbps 与 1 Mbps，与 4.1 节的 10 Mbps 不一致。
