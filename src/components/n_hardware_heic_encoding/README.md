# n：硬件 HEIC 编码

本组件研究以 SoC 内的硬件视频编码器，把视频流的每一帧编码为 HEIC 图像，即恒定质量的全帧内（intra-only）HEVC 帧。
目标平台为 Radxa Dragon Q8B（Snapdragon 8cx Gen 3，SC8280XP）。
Q8B 到货前，实验在 Thundercomm RUBIK Pi 3（QCS6490）上进行。

- QCS6490 板上运行的 downstream msm_vidc 驱动，在 HEVC 上下文中提供恒定质量（CQ）码率模式、取值 [1, 100] 的 `Constant Quality` 控件和 Main Still Picture 档次。
- mainline 内核中，SC8280XP 只能由 iris 驱动接管，而 iris 的全部编码器能力表把码率模式限定为 VBR 与 CBR。Venus 驱动实现了 CQ，但其设备匹配表不含 SC8280XP。

另据粗略估算，链路预算下每帧可用的字节数比全帧内编码在常见可用质量下的帧大小小约 28 至 108 倍。

本文档处于设计阶段：第 5 节的实验尚未实施；第 3.2 节的短推流已确认参数集的发出方式、全帧内的实现手段与 CQ 设置可被接受，CQ 的质量行为尚待 S4 测定。

## 1. 范围与定位

本组件对应顶层 README 的组件 n：

> Encode every frame of the video stream as a HEIC image, that is an intra-only HEVC frame at constant quality, with the hardware video encoder of the Snapdragon 8cx Gen 3 on the Q8B.

在视频数据流（`vendor/components/video_transmission/dataflow.canvas`）中，本组件位于高分辨率全视场 RGB8 缓冲与 CPU 端 RFC 7798 RTP 封装之间。输入为双目 1520×1520@60，输出为 HEIC 码流。

不在本组件范围内的内容：

- `.heic` 容器封装。链路上传输的是 RFC 7798 的 HEVC NAL 单元，不需要容器。
- RTP 发送与 Wi-Fi 链路，属于组件 m。
- 摄像头采集与 ISP，属于组件 k。

## 2. 平台

| 项目    | 实验平台                                                                                                | 目标平台                                                                                                      |
| ----- | --------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| 板卡    | Thundercomm RUBIK Pi 3                                                                              | Radxa Dragon Q8B                                                                                          |
| SoC   | QCS6490（设备树 `qcom,sc7280`）                                                                          | SC8280XP                                                                                                  |
| 视频 IP | VPU20，单 pipe（固件 `vpu20_p1`）                                                                         | VPU20，4 pipe（mainline 固件名 `vpu20_p4`）                                                                     |
| 系统    | Ubuntu 24.04.5，内核 6.8.0-1084-qcom                                                                   | 未定                                                                                                        |
| 视频驱动  | downstream msm_vidc，模块 `iris_vpu`，由 `linux-modules-6.8.0-1084-qcom` 提供（`kernel/ubuntu/qcom/video/`） | 若用 mainline 内核则为 iris，见 3.3 节                                                                             |
| 视频节点  | 设备树 `video-codec@aa00000`，`qcom,qcm6490-iris-vpu`                                                   | `sc8280xp.dtsi` 中 `video-codec@aa00000`，`"qcom,sc8280xp-iris", "qcom,sm8250-venus"`，`status = "disabled"` |
| 固件    | video-firmware 2.4.2（构建于 2024-11-12）                                                                | —                                                                                                         |
| 访问    | `ssh ubuntu@q6490`                                                                                  | —                                                                                                         |

## 3. 驱动能力查证

### 3.1 实验平台：downstream msm_vidc

查证方法：在 `/dev/video33`（`msm_vidc_encoder`）上以 `VIDIOC_QUERY_EXT_CTRL` 与 `VIDIOC_QUERYMENU` 枚举控件，以 `VIDIOC_ENUM_FMT` 与 `VIDIOC_ENUM_FRAMESIZES` 枚举格式。msm_vidc 的控件集合依赖当前的 CAPTURE 格式：默认格式为 H.264 时，码率模式菜单只有 VBR、CBR、MBR；把 CAPTURE 设为 HEVC 后，菜单增加 CQ，并出现 HEVC 专属控件。下表为 CAPTURE 设为 HEVC、OUTPUT 设为 NV12 1520×1520 时的结果。

| 控件或格式                      | 取值                                                         | 与本组件的关系                         |
| -------------------------- | ---------------------------------------------------------- | ------------------------------- |
| OUTPUT 格式                  | NV12、NV21、Q08C（Qualcomm nv12 UBWC）                         | 输入取 NV12                        |
| CAPTURE 格式                 | H.264、HEVC；==编码器侧无 HEIC 格式==                               | HEIC 格式只在解码器 `/dev/video32` 上出现 |
| 分辨率                        | 128 至 4096；1520×1520 的 NV12 被对齐为 ==1536×1536==             | 宽高按 128 对齐                      |
| Video Bitrate Mode         | {0: VBR, 1: CBR, 2: Constant Quality, 3: MBR}，默认 VBR       | CQ 可选                           |
| Constant Quality           | [1, 100]，步长 1，默认 90                                        | CQ 下的质量参数                       |
| PROFILE（HEVC）              | {Main, Main Still Picture, Main 10, Main 10 Still Picture} | 静止图像档次可选                        |
| Prepend SPS and PPS to IDR | [0, 1]，默认 0                                                | 使每帧可独立解码                        |
| LOWLATENCY_MODE            | [0, 1]，默认 0                                                | 时延实验的自变量                        |

控件存在只说明接口层面可设。

### 3.2 实验平台的码流实测

为确定参数集的发出方式与全帧内的实现手段，于 2026-12-08 在实验平台上作一组短推流。输入为 GStreamer `videotestsrc` 的 SMPTE 测试图，12 帧，1536×1536 NV12，标称 60 fps；编码经 `v4l2h265enc` 的 `extra-controls` 设置控件，输出为 byte-stream 格式的 HEVC 码流。解析在板上进行：按起始码切分 NAL 单元，读取 NAL 类型；对 VCL NAL 去除防竞争字节后读取 slice header 的 `first_slice_segment_in_pic_flag` 与 `slice_type`，其中 `num_extra_slice_header_bits` 取自 PPS。推流与解析分别由 `board/stream_probe.sh` 与 `board/scan_hevc.py` 实现，下表即后者生成的 `results/stream_probe/summary.md`；逐帧记录、运行环境与编码日志见同一目录。复现方法见第 6 节。

| 配置 | Prepend SPS and PPS to IDR | Video GOP Size | 码率模式 | 参数集出现位置 | 帧型序列 | 每帧 slice 数 | 码流字节数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0 | 59（默认） | VBR（默认） | 仅码流开头 | I P P P P P P P P P P P | 2 | 594 441 |
| B | 0 | 4 | VBR（默认） | 仅码流开头 | I P P P P I P P P P I P | 2 | 620 211 |
| C | 1 | 4 | VBR（默认） | 每个 IDR 前 | I P P P P I P P P P I P | 2 | 620 377 |
| D | 0 | 1 | VBR（默认） | 仅码流开头 | I P I P I P I P I P I P | 2 | 652 238 |
| E | 1 | 1 | VBR（默认） | 每个 IDR 前 | I P I P I P I P I P I P | 2 | 652 653 |
| F | 1 | 1 | CQ，`Constant Quality` = 90 | 每个 IDR 前 | I P I P I P I P I P I P | 2 | 1 099 423 |
| G | 1 | 0 | VBR（默认） | 每个 IDR 前 | 12 个 IDR | 2 | 503 332 |
| H | 1 | 0 | CQ，`Constant Quality` = 90 | 每个 IDR 前 | 12 个 IDR | 2 | 985 604 |

表中 I 为 `IDR_W_RADL` 且 `slice_type` 为 I，P 为 `TRAIL_R` 且 `slice_type` 为 P。参数集一栏中的参数集均为 VPS、SPS、PPS 三者依次出现。

由此得到以下结果：

1. **参数集。** `Prepend SPS and PPS to IDR` = 1 时，每个 IDR 之前依次出现 VPS、SPS 与 PPS，控件名中未列出的 VPS 同样被重复发出；该控件为 0 时，三者只在码流开头出现一次。每个 IDR 帧因此可以独立解码。
2. **全帧内。** msm_vidc 中 `Video GOP Size` 的含义为相邻两个 I 帧之间的 P 帧数：取 4 时 I 帧周期为 5 帧，取 1 时 I 帧与 P 帧交替，只有取 0 时每帧均为 IDR。全帧内编码因此以 GOP Size = 0、B Frames = 0 实现。
3. **slice 数。** 所有配置下每帧均编为 2 个 slice segment，第二个的 `first_slice_segment_in_pic_flag` 为 0，`Slice Partitioning Method` 为默认的 Single。切分的成因就不知道了。这一结构影响 RFC 7798 的分包。
4. **CQ。** 在相同 GOP 下，CQ 90 的码流约为默认 VBR 的 1.7 倍（F 对 E）与 2.0 倍（H 对 G），说明 CQ 设置被固件接受并改变了码率控制。推流后未读回控件值，固件内部是否按恒定质量运行就不知道了。默认 VBR 的目标码率为 20 Mbps，12 帧在 60 fps 下对应 20×10⁶ · 12 / 60 / 8 = 500 000 B，与表中 VBR 配置的 503 332 至 652 653 B 同一量级；VBR 配置之间的大小差异因此主要反映码率控制，与帧型的关系不大。

8 次推流的返回码均为 0。dmesg 中同期出现 `msm_vidc_enum_frameintervals`、`msm_vidc_reqbufs`、`msm_venc_g_selection` 与 `msm_vidc_exportbuf` 的报错，其时序与 GStreamer 协商阶段的能力探测一致，未影响编码。测试图为静态内容，帧大小不代表实拍画面，S4 的结论须以实拍或测试序列为准。

### 3.3 目标平台：mainline 内核

查证对象为 torvalds/linux master，于 2026-12-07 读取。

| 驱动 | 事实 | 出处 |
| --- | --- | --- |
| Venus | `venc.c` 将 `V4L2_MPEG_VIDEO_BITRATE_MODE_CQ` 映射为 `HFI_RATE_CONTROL_CQ`；CQ 且 `const_quality` 非零时设置 `HFI_PROPERTY_CONFIG_HEIC_FRAME_QUALITY` | `venc.c`，`venc_set_properties()` |
| Venus | 该属性只在 `pkt_session_set_property_6xx()` 中有处理分支，HFI 4xx 无 | `hfi_cmds.c` |
| Venus | 菜单允许 VBR、CBR、CQ；`CONSTANT_QUALITY` 取 [0, 100]，默认 0；HEVC 档次含 Main Still Picture | `venc_ctrls.c`，`venc_ctrl_init()` |
| Venus | `venus_dt_match[]` 不含 SC8280XP，也无 `sc8280xp_res` | `core.c` |
| iris | `iris_dt_match[]` 不含 `qcom,sc8280xp-iris`；SC8280XP 的节点经回退兼容串 `qcom,sm8250-venus` 匹配到 `sm8250_data` | `iris_probe.c`；`sc8280xp.dtsi` |
| iris | `iris_set_bitrate_mode_gen1()` 与 `_gen2()` 都含 CQ 分支 | `iris_ctrls.c` |
| iris | gen1（`inst_fw_cap_sm8250_enc`、`inst_fw_cap_gen1_ar50lt_enc`）与 gen2（sm8550、milos、ar50lt）的全部 `BITRATE_MODE` 条目均为 `.max = V4L2_MPEG_VIDEO_BITRATE_MODE_CBR`，掩码只含 VBR 与 CBR | `iris_hfi_gen1.c`，`iris_hfi_gen2.c` |
| iris | 全部能力表中无 `CONSTANT_QUALITY` 条目 | 同上 |

由此，README 第 n 项中 "The mainline Venus driver exposes this as the constant-quality bitrate mode of its HEVC encoder" 一句，对 Venus 支持的 SoC 成立，对 SC8280XP 不成立：mainline 内核下的 SC8280XP 由 iris 接管，而 iris 不开放 CQ。Radxa 为 Q8B 提供的 BSP 内核是否采用 msm_vidc，就不知道了。

SM8350 与 SC8280XP 的 iris 支持另有补丁系列 "media: iris: introduce SM8350 and SC8280XP support"（v3，2026-05）。其评审中提到 SC8280XP 固件来自不同的源分支，命名未定。该系列是否已合入，以及是否启用编码器，就不知道了：lore 检索返回 HTTP 403，可见的补丁片段只含 SM8350 的数据。

## 4. 设计约束的估算

### 4.1 码率预算与全帧内帧大小

设链路码率为 R，摄像头数为 N_cam = 2，帧率为 f = 60 fps，单帧分辨率为 W × H = 1520 × 1520。每帧平均可用的比特数为

  b = R / (N_cam · f)，  bpp = b / (W · H)。

| 预算来源 | R | b | 每帧字节 | bpp |
| --- | --- | --- | --- | --- |
| `video_transmission/lists.md` | 256 kbps | 2133 bit | 267 B | 9.2×10⁻⁴ |
| `dataflow.canvas` 箭头标注（占位值） | 1 Mbps | 8333 bit | 1042 B | 3.6×10⁻³ |

全帧内 HEVC 帧在常见可用质量下约为 0.1 bpp 以上。这是经验值，S4 将实测。按 0.1 bpp 计，单帧约 28.9 KB，为上表两种预算下每帧字节数的约 108 倍与 28 倍。此外，CQ 模式不约束码率，帧大小随画面内容变化。

### 4.2 吞吐

双目输入的像素率为 2 · 1520² · 60 ≈ 277.2 Mpix/s，按 1536 对齐后约 283.1 Mpix/s。4K30 对应 3840 · 2160 · 30 ≈ 248.8 Mpix/s。若 QCS6490 的编码能力为 4K30（此规格本组件尚未核对），实验平台可能无法满额承载双目 60 fps。SC8280XP 有 4 条 pipe，吞吐上限更高。

### 4.3 结果的可迁移性

| 项                          | 可否迁移到 Q8B                   | 依据                |
| -------------------------- | --------------------------- | ----------------- |
| V4L2 控件语义、码流结构、质量参数与帧大小的关系 | 大体可以，前提是 Q8B 的内核也用 msm_vidc | 同属 VPU20，HFI 接口同代 |
| 吞吐与单帧时延                    | 不可                          | pipe 数为 1 与 4     |
| mainline 路径                | 不可                          | 3.3 节             |
|                            |                             |                   |

## 5. 实验设计

| 编号  | 实验     | 自变量                                                           | 观测量                                                                       |
| --- | ------ | ------------------------------------------------------------- | ------------------------------------------------------------------------- |
| S1  | 能力确认   | CQ 与全帧内；档次 Main 与 Main Still Picture；分辨率 1520²、3040×1520、320² | 设置后读回的控件值；`STREAMON` 是否成功；dmesg 中的固件报错                                    |
| S2  | 码流合规   | S1 中可行的组合                                                     | 每帧 NAL 类型是否全为 IRAP；每帧前是否带 VPS/SPS/PPS；PC 端 libde265 与 ffmpeg 能否解码         |
| S3  | 时延与吞吐  | `LOWLATENCY_MODE` 开与关；单路与双路并发；60 fps 定速送帧                     | 每帧从 OUTPUT `QBUF` 到 CAPTURE `DQBUF` 的时延（`CLOCK_MONOTONIC`，p50 与 p99）；最大帧率 |
| S4  | 质量与帧大小 | `Constant Quality` 从 1 到 100，步长 5                             | 每帧字节数、PSNR、SSIM；与 4.1 节两种预算对照                                             |

测试素材默认为从公开测试序列裁出的 1520×1520 NV12 帧，在主机上生成后拷至板上。若有 IMX477 的实拍样片，S4 改用样片。

板端以 Python `ctypes` 直接调用 V4L2 的 ioctl 与 `mmap`，以便逐帧记录时间戳；GStreamer 的 `v4l2h265enc` 仅用于交叉核对。板端只用标准库。主机端分析所需的依赖（如 NumPy），由 `pyproject.toml` 新增的 dependency group `heic-host` 管理。

## 6. 目录结构与使用方法

沿用组件 o 的 `board/`、`host/`、`results/` 划分。已实现的为第 3.2 节的码流实测；第 5 节实验的程序待设计批准后实现。

```
src/components/n_hardware_heic_encoding/
  README.md
  board/
    stream_probe.sh      第 3.2 节的 8 组推流与环境记录
    scan_hevc.py         NAL 与 slice header 解析，生成 summary.json 与 summary.md
  host/
    run_stream_probe.py  拷贝 board/ 至板上、运行、取回结果
  results/
    stream_probe/        summary.md、summary.json、configs.tsv、env.txt、logs/
```

板上工作目录为 `~/component-n`，码流保留在 `~/component-n/stream_probe/streams/`，不取回主机。

第 3.2 节的结果在仓库根目录以一条命令复现：

```
uv run --no-project python src/components/n_hardware_heic_encoding/host/run_stream_probe.py
```

该命令在 PowerShell 与 POSIX shell 中相同。主机侧只用 Python 标准库以及 PATH 中的 `ssh` 与 `scp`，`--no-project` 使 uv 不同步项目依赖；板端只用 GStreamer 与系统自带的 `python3`。默认目标为 `ubuntu@q6490`，可用 `--target` 与 `--remote-dir` 改变；任何一步失败都以非零状态退出并给出失败的命令。已在板上工作目录清空的条件下运行，所得 8 组码流的字节数与第 3.2 节表中一致。

板上也可直接运行：`bash board/stream_probe.sh OUT_DIR`。

## 7. 局限与待定事项

- 第 3.2 节的推流以静态测试图进行，只确认了码流结构与 CQ 设置可被接受；CQ 下质量参数与帧大小、画质的关系以 S4 为准。
- 4.1 节的 0.1 bpp 为经验值，4.2 节的 QCS6490 编码规格未经核对。
- Q8B 所用内核与视频驱动未定，3.3 节只覆盖 mainline 情形。
- 4.1 节显示码率预算与全帧内恒定质量编码之间存在约 28 至 108 倍的差距，组件 n 与组件 m 的目标须在此基础上重新取舍。
