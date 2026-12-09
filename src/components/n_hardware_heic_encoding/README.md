# n：硬件 HEIC 编码

本组件研究以 SoC 内的硬件视频编码器，把视频流的每一帧编码为 HEIC 图像，即恒定质量的全帧内（intra-only）HEVC 帧。
目标平台为 Radxa Dragon Q8B（Snapdragon 8cx Gen 3，SC8280XP）。
Q8B 到货前，实验在 Thundercomm RUBIK Pi 3（QCS6490）上进行。

- QCS6490 板上运行的 downstream msm_vidc 驱动，在 HEVC 上下文中提供恒定质量（CQ）码率模式、取值 [1, 100] 的 `Constant Quality` 控件和 Main Still Picture 档次。
- mainline 内核中，SC8280XP 只能由 iris 驱动接管，而 iris 的全部编码器能力表把码率模式限定为 VBR 与 CBR。Venus 驱动实现了 CQ，但其设备匹配表不含 SC8280XP。

码率预算取 10 Mbps，按双目 30 fps 计，每帧可用 20 833 B；据粗略估算，全帧内编码在常见可用质量下的帧大小约为其 1.4 倍。
实测中，1536×1536 的全帧内帧在 `Constant Quality` = 1 时为 9.4 至 19.0 KB（平涂插画素材），为该每帧预算的 0.45 至 0.91 倍。

本文档处于设计阶段：第 5 节的实验尚未实施。第 3.2 至 3.4 节的实测已确定参数集的发出方式、全帧内的实现手段、tile 划分，以及 CQ 与帧大小、PSNR 的关系。3072×1536@60 的单路会话在实验平台上被固件拒绝（第 3.5 节）；宏块率相同的两路 1536×1536@60 并发会话可以运行，其 CPU 负载约为 0.4 核（第 3.6 节）。把一对双目帧编为左眼 I 帧与右眼 P 帧的备选结构，在 30 对/s 下比全帧内少约 30% 的码率（第 3.7 节）。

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
| 视频驱动  | downstream msm_vidc，模块 `iris_vpu`，由 `linux-modules-6.8.0-1084-qcom` 提供（`kernel/ubuntu/qcom/video/`） | 若用 mainline 内核则为 iris，见 3.8 节                                                                             |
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

为确定参数集的发出方式与全帧内的实现手段，于 2026-12-08 在实验平台上作一组短推流。输入为 GStreamer `videotestsrc` 的 SMPTE 测试图，12 帧，1536×1536 NV12，标称 60 fps；编码经 `v4l2h265enc` 的 `extra-controls` 设置控件，输出为 byte-stream 格式的 HEVC 码流。解析在板上进行：按起始码切分 NAL 单元，读取 NAL 类型；对 VCL NAL 去除防竞争字节后读取 slice header 的 `first_slice_segment_in_pic_flag` 与 `slice_type`，其中 `num_extra_slice_header_bits` 取自 PPS。推流与解析分别由 `board/stream_probe.sh` 与 `board/scan_hevc.py` 实现，下表即后者生成的 `results/stream_probe/summary.md`；逐帧记录与运行环境见同一目录。复现方法见第 6 节。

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
3. **slice 数。** 所有配置下每帧均编为 2 个 slice segment，第二个的 `first_slice_segment_in_pic_flag` 为 0，`Slice Partitioning Method` 为默认的 Single。成因为 tile 划分，见第 3.3 节。
4. **CQ。** 在相同 GOP 下，CQ 90 的码流约为默认 VBR 的 1.7 倍（F 对 E）与 2.0 倍（H 对 G），说明 CQ 设置被固件接受并改变了码率控制。推流后未读回控件值，固件内部是否按恒定质量运行就不知道了。默认 VBR 的目标码率为 20 Mbps，12 帧在 60 fps 下对应 20×10⁶ · 12 / 60 / 8 = 500 000 B，与表中 VBR 配置的 503 332 至 652 653 B 同一量级；VBR 配置之间的大小差异因此主要反映码率控制，与帧型的关系不大。

8 次推流的返回码均为 0。dmesg 中同期出现 `msm_vidc_enum_frameintervals`、`msm_vidc_reqbufs`、`msm_venc_g_selection` 与 `msm_vidc_exportbuf` 的报错，其时序与 GStreamer 协商阶段的能力探测一致，未影响编码。测试图为静态内容，帧大小不代表实拍画面，S4 的结论须以实拍或测试序列为准。

### 3.3 tile 划分

为确定每帧 2 个 slice 的成因，以 GOP Size = 0、SMPTE 测试图、声明 60 fps，对若干帧尺寸各编 3 帧，解析 SPS、PPS 与每个 slice 的 `slice_segment_address`。

| 帧尺寸 | CTB 网格 | `tiles_enabled_flag` | tile 列宽（CTB） | 每帧 slice 数 | 各 slice 起始地址 |
| --- | --- | --- | --- | --- | --- |
| 512×512 | 16×16 | 0 | 无 tile | 1 | 0 |
| 512×1536 | 16×48 | 0 | 无 tile | 1 | 0 |
| 1024×1024 | 32×32 | 1 | 21、11 | 2 | 0、21 |
| 1536×512 | 48×16 | 1 | 21、27 | 2 | 0、21 |
| 1536×1536 | 48×48 | 1 | 21、27 | 2 | 0、21 |
| 2048×2048 | 64×64 | 1 | 21、21、22 | 3 | 0、21、42 |
| 3840×2160 | — | — | — | 编码失败，见第 3.5 节 | — |

1. **CTB 为 32×32。** 1536 = 48 × 32 为整数个 CTB，1520 = 47.5 × 32 则不是；SPS 中无 conformance window。
2. **切分只取决于宽度。** 宽度为 512 时不启用 tile，高度由 512 增至 1536 亦然。启用 tile 时只有 tile 列，`num_tile_rows_minus1` = 0。
3. **列宽固定。** 除最后一列外，每列宽 21 个 CTB，即 672 像素，最后一列取余数。1536 宽的帧在 x = 672 处分为 672 与 864 像素两列。开始切分的宽度位于 512 与 1024 之间，列数由 2 变 3 的宽度位于 1536 与 2048 之间，确切阈值未测；固件取 21 个 CTB 的原因就不知道了。
4. **每个 tile 一个独立 slice。** PPS 中 `dependent_slice_segments_enabled_flag` = 0，`loop_filter_across_tiles_enabled_flag` = 1，`pps_loop_filter_across_slices_enabled_flag` = 1。

该结构对传输的含义如下。一个访问单元含多个 VCL NAL，RTP 的 marker 位置于最后一个 NAL，属 RFC 7798 的常规情形；实拍画面下每个 slice 均大于 MTU，分片与 slice 数无关。帧内预测与 CABAC 上下文在 tile 边界断开，码率因此略增，增量未测。slice 相互独立，一个 tile 的丢包不影响另一个 tile 的解码。3072 宽的拼接帧的 tile 边界按 672 像素排列，不与两眼的分界 x = 1536 重合。

本节的推流与解析以临时脚本完成，尚未并入 `board/`。

### 3.4 恒定质量扫描

**素材。** 三种 1536×1536 的画面：Ubuntu 壁纸 `Monument_valley_by_orbitelambda.jpg`（4736×2656，色块风格的插画）的居中原生裁剪；同图居中裁出 2656×2656 后缩至 1536×1536，单位像素的细节较多；GStreamer 的 SMPTE 测试图，含一块随机噪声。前两者为平涂色块，比相机画面易于压缩，本节的帧大小因此是相机画面的下限参考。

**方法。** GOP Size = 0，`Prepend SPS and PPS to IDR` = 1，每种设置编 3 帧，帧大小取三帧平均（含参数集）。码流取回 PC，由 `host/wrap_heic.py` 将第一帧不经重编码地封装为 HEIC（开销 329 B），以 ffmpeg 8.0 软件解码。PSNR-Y 的参考为源 PNG 按 BT.601、limited range 转出的亮度，与码流 VUI 所标的 `smpte170m`、`tv` 一致；滤镜为 `[0:v]format=gray[a];[1:v]scale=in_range=pc:out_range=tv:out_color_matrix=bt601,format=gray[b];[a][b]psnr`。两张源图见 `results/cq_sweep/`，`photo.png` 为原生裁剪，`scaled.png` 为缩放；封装后的 HEIC 图像不随仓库保存。

| Constant Quality | 原生裁剪（B/帧） | 原生裁剪 PSNR-Y（dB） | 缩放（B/帧） | 缩放 PSNR-Y（dB） | SMPTE（B/帧） | 缩放，双目 60 fps 码率（Mbps） |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 9 447 | 42.73 | 18 966 | 38.89 | 38 965 | 18.2 |
| 10 | 10 341 | 43.12 | 20 738 | 39.48 | 42 246 | 19.9 |
| 30 | 10 558 | 43.64 | 21 743 | 40.16 | 45 228 | 20.9 |
| 50 | 12 681 | 44.71 | 26 215 | 41.38 | 51 990 | 25.2 |
| 70 | 14 145 | 45.22 | 28 711 | 42.02 | 55 793 | 27.6 |
| 80 | 16 801 | 46.31 | 34 973 | 43.51 | 58 221 | 33.6 |
| 90（默认） | 25 321 | 47.96 | 51 080 | 45.95 | 81 119 | 49.0 |
| 100 | 132 689 | 50.65 | 258 501 | 50.36 | 153 210 | 248.2 |
| 默认 VBR | 12 764 | 44.87 | 26 335 | 41.60 | 38 936 | 25.3 |

1. **CQ 的整个取值范围位于高画质区间。** `Constant Quality` = 1 时 PSNR-Y 已为 38.9 至 42.7 dB；由 1 至 80，帧大小只增至约 1.8 倍，由 90 至 100 增至约 5 倍。经在 Windows 的 HEIC 查看器中目视，`Constant Quality` = 1 的图像可以接受。
2. **`Constant Quality` = 1 的帧大小与 10 Mbps 的预算同一量级。** 缩放素材在 `Constant Quality` = 1 时为 18 966 B，是 10 Mbps、双目 30 fps 下每帧 20 833 B 的 0.91 倍，是 60 fps 下每帧 10 417 B 的 1.82 倍；原生裁剪为 0.45 倍与 0.91 倍。默认的 `Constant Quality` = 90 下，缩放素材为 51 080 B，是 30 fps 预算的 2.45 倍。预算见第 4.1 节。
3. **PSNR 的上限。** `Constant Quality` = 100 时约 50.5 dB，可能受参考图 RGB 至 YUV 取整的限制。SMPTE 素材未测 PSNR。
4. **默认 VBR。** 目标码率 20 Mbps 下的帧大小与 `Constant Quality` = 50 相近。

板上的硬件解码器（`v4l2h265dec`）不作为参考：以其回环得到的 PSNR 在所有质量档均为 32 至 33 dB，亮度均值由 120.4 变为 123.8，反映的是解码链路的偏差。板上的编码步骤以临时脚本完成，尚未并入 `board/`。

### 3.5 规格上限与会话泄漏

| 帧尺寸与声明帧率 | 宏块率（MB/s，16×16） | 结果 |
| --- | --- | --- |
| 2048×2048@60 | 983 040 | 完成（3 帧） |
| 3072×1536@60 | 1 105 920 | 固件拒绝 |
| 3840×2160@60 | 1 944 000 | 固件拒绝 |
| 2 路 1536×1536@60 并发 | 1 105 920（合计） | 完成（每路 600 帧，第 3.6 节） |

固件的报错为 `encWorkerCalcNextFrame(1762): 3072 X 1536 @ 60 with 1 Pipe and fuseMonitorVal 0 is not supported`，3840×2160@60 同此。驱动一侧的准入检查通过，拒绝发生在固件。两路 1536×1536@60 的并发会话合计同为 1 105 920 MB/s，却被接受并接近实时地运行，所以这一拒绝针对的是单个会话的规格，全部会话的总吞吐并未到顶。但是判据是会话的宽度、单会话的宏块率还是别的量，以及 `fuseMonitorVal` 的含义，就不知道了。3072×1536@60 即双目 1536×1536@60 的拼接帧；实验平台不能以单路会话承载它，能以两路会话承载同样的像素。

驱动的准入上限由其报错读出：全部会话的宏块数之和不超过 77 522 MB（`msm_vidc_check_core_mbpf`），4K 会话不超过 2 路（`msm_vidc_check_max_sessions`）。

**会话泄漏。** 固件报致命错误（`session error received 0x4000003`）后，该会话在进程退出后仍留在驱动的运行实例表中，并继续计入上述宏块数。一次 3840×2160@60 与三次 3072×1536@60 的失败累计 32 400 + 3 × 18 432 = 87 696 MB，已超过 77 522 MB，此后包括 1536×1536 在内的任何新会话均在 `STREAMON` 时以 −12 被拒。没有进程持有设备节点时，泄漏的会话仍不释放。恢复方法为重新加载内核模块：`sudo modprobe -r iris_vpu` 后 `sudo modprobe iris_vpu`。2026-12-08 经此操作后，1536×1536、GOP Size = 0、`Constant Quality` = 90 的 12 帧编码成功，输出与第 3.2 节配置 H 的码流逐字节相同。在该驱动上试探超出能力的规格须计入这一代价。

### 3.6 两路并发会话的 CPU 负载

**方法。** 两个 `gst-launch-1.0` 进程各开一路编码会话：1536×1536、声明帧率 60 fps、GOP Size = 0、`Constant Quality` = 1，对应双目的两路画面。素材为第 3.4 节的缩放素材，转为 NV12 后由 `imagefreeze` 以 60 fps 的时间戳重复送出 600 帧；每帧均为 IDR，重复帧的编码代价与新帧相同。`filesink` 以 `sync=true` 按时间戳写出，码流写入 `/dev/shm`。记录量为墙钟时间、GStreamer 进程及其各线程的 CPU 时间、其余进程与内核线程的 CPU 时间增量，以及 `/proc/stat` 的全系统计数。对照为 10 s 的空闲基线与不接编码器的两路帧源。共测两轮，第二轮期间板上另有一个 `qnn-net-run` 作业在运行。下文的“核数”指 CPU 时间除以墙钟时间，板上共 8 核。

| 量 | 第一轮 | 第二轮 |
| --- | --- | --- |
| 空闲基线，全系统忙碌核数 | 0.80 | 0.76 |
| 2 路帧源（无编码器），GStreamer 核数 | 未留存 | 0.03 |
| 2 路帧源（无编码器），全系统忙碌核数 | 0.95 | 0.97 |
| 2 路编码，墙钟时间 | 10.37 s | 10.88 s |
| 2 路编码，每路帧率 | 57.9 fps | 55.1 fps |
| 2 路编码，GStreamer 核数（user / sys） | 0.39（0.24 / 0.15） | 0.43（0.20 / 0.24） |
| 2 路编码，全系统忙碌核数 | 1.34 | 2.12 |
| 每帧字节数 | 18 966 | 18 966 |

两路合计的 CPU 时间按线程分解如下。线程名取自 `/proc/[pid]/task/*/stat`，内核将其截断为 15 个字符。

| 线程 | 承担的工作 | 第一轮（核） | 第二轮（核） |
| --- | --- | --- | --- |
| `imagefreeze0:sr` | 将原始帧送入编码器，含原始帧至 V4L2 输入缓冲的拷贝 | 0.263 | 0.264 |
| `v4l2h265enc0:sr` | 取出码流缓冲并写文件 | 0.102 | 0.132 |
| `gst-launch-1.0` | 主线程 | 0.013 | 0.027 |
| `filesrc0:src` | 读源图 | 0.009 | 0.012 |
| `irq/209-msm-vidc`（内核线程） | 编码器的中断处理 | 0.025 | 0.022 |

1. **CPU 侧的开销约为 0.4 核。** 两路 GStreamer 进程合计 0.39 至 0.43 核，约为 8 核的 5%；帧源本身为 0.03 核。0.4 核不足以完成每秒 120 帧的 1536×1536 HEVC 编码，编码运算位于 CPU 之外。
2. **最大的一项为原始帧的拷贝。** 送帧线程约占三分之二。每帧 NV12 为 3.54 MB，两路共 120 帧/s，即约 425 MB/s 的内存拷贝。以 dmabuf 零拷贝输入应可去除这一项，但是这块板的 msm_vidc 是否支持就不知道了。
3. **帧率接近实时。** 每路 55.1 至 57.9 fps，由帧数除以墙钟时间得到，含管线启动时间，所以略低于 60。但是逐帧的出帧间隔是否稳定就不知道了，本次未记录逐帧时间戳。
4. **全系统计数受后台作业影响。** 第二轮的 2.12 核中，`qnn-net-run` 占 0.818 核，`kswapd0` 占 0.327 核，均与编码无关。
5. **固件未拒绝，也无会话泄漏。** 两路的宏块率合计 1 105 920 MB/s，与第 3.5 节中被拒绝的单路 3072×1536@60 相同。

由此得到计算负载的划分：

| 位置 | 工作 |
| --- | --- |
| VPU 硬件与固件（CPU 之外） | 帧内预测、变换与量化、CABAC 熵编码、环路滤波、码率控制、VPS/SPS/PPS 的生成 |
| CPU 内核态 | 驱动与固件之间的 HFI 消息收发、中断处理 |
| CPU 用户态 | 缓冲入队与出队的 ioctl、原始帧拷贝、码流读出，以及其后的 RTP 分包 |

第一行依据的是硬件编码器的一般架构，实测支持的只是 CPU 侧开销的量级。素材为重复的平涂插画帧，相机画面的帧更大，码流读出的开销随之上升。CPU 时间随 DVFS 的工作频率变化。

### 3.7 双目帧对的 I/P 编码

作为降低码率的备选，把一对双目帧编为一个 I 帧（左眼）与一个 P 帧（右眼），以视间预测代替右眼的帧内编码。

**方法。** 单路会话，1536×1536、声明帧率 60 fps，按左、右、左、右的顺序送帧，每秒 30 对；`Video GOP Size` = 1，`Constant Quality` = 1，`Prepend SPS and PPS to IDR` = 1。帧型序列为 I P I P，右眼的 P 帧参考同一对中左眼的 I 帧，帧对之间没有依赖。左眼帧为第 3.4 节的壁纸缩放至高 1728 后的一个 1536×1536 窗口，右眼帧为同一窗口水平平移一个均匀视差；相邻帧对的窗口横移 8 px、纵移 2 px。每种视差编 30 对，帧大小含参数集；对照为同一组帧的全帧内编码（GOP Size = 0）。测量由 `board/stereo_probe.py` 实现，于 2026-12-08 进行，其时板上内核已更新为 6.8.0-1089-qcom，下表即其生成的 `summary.md`。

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

### 3.8 目标平台：mainline 内核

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

设链路码率为 R，摄像头数为 N_cam = 2，帧率为 f，单帧分辨率为 W × H = 1520 × 1520。每帧平均可用的比特数为

  b = R / (N_cam · f)，  bpp = b / (W · H)。

码率预算取 R = 10 Mbps，对应双目 1536×1536、30 fps 的工作点，于 2026-12-08 确定。下表同时列出 f = 60 fps 的情形。`video_transmission/lists.md` 的 256 kbps 与 `dataflow.canvas` 箭头标注的 1 Mbps（占位值）尚未随之更新。

| R | f | b | 每帧字节 | bpp |
| --- | --- | --- | --- | --- |
| 10 Mbps | 30 fps | 166 667 bit | 20 833 B | 7.2×10⁻² |
| 10 Mbps | 60 fps | 83 333 bit | 10 417 B | 3.6×10⁻² |

全帧内 HEVC 帧在常见可用质量下约为 0.1 bpp 以上。这是经验值，S4 将实测。按 0.1 bpp 计，单帧约 28.9 KB，为上表 30 fps 与 60 fps 下每帧字节数的约 1.4 倍与 2.8 倍。此外，CQ 模式不约束码率，帧大小随画面内容变化。第 3.4 节的实测与此估算相容：平涂插画素材在 `Constant Quality` 50 至 90 之间为 0.04 至 0.17 bpp，`Constant Quality` = 1 时为 0.032 至 0.064 bpp。后者即 9.4 至 19.0 KB，在 30 fps 下为每帧预算的 0.45 至 0.91 倍，在 60 fps 下为 0.91 至 1.82 倍。按帧对计，30 对/s 下每对的预算为 41 667 B；第 3.7 节测得全帧内为 37 179 B，左眼 I 帧、右眼 P 帧的结构在视差不超过 128 px 时为 25 478 至 26 151 B。

### 4.2 吞吐

双目输入的像素率为 2 · 1520² · 60 ≈ 277.2 Mpix/s，按 1536 对齐后约 283.1 Mpix/s。4K30 对应 3840 · 2160 · 30 ≈ 248.8 Mpix/s。若 QCS6490 的编码能力为 4K30（此规格本组件尚未核对），实验平台可能无法满额承载双目 60 fps。SC8280XP 有 4 条 pipe，吞吐上限更高。实测中单路 3072×1536@60 被实验平台的固件拒绝（第 3.5 节），两路 1536×1536@60 的并发会话则以每路 55 至 58 fps 运行（第 3.6 节）。

### 4.3 结果的可迁移性

| 项                          | 可否迁移到 Q8B                   | 依据                |
| -------------------------- | --------------------------- | ----------------- |
| V4L2 控件语义、码流结构、质量参数与帧大小的关系 | 大体可以，前提是 Q8B 的内核也用 msm_vidc | 同属 VPU20，HFI 接口同代 |
| 吞吐与单帧时延                    | 不可                          | pipe 数为 1 与 4     |
| mainline 路径                | 不可                          | 3.8 节             |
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

沿用组件 o 的 `board/`、`host/`、`results/` 划分。已实现的为第 3.2 节的码流实测、第 3.6 节的负载测量与第 3.7 节的帧对编码；第 5 节实验的程序待设计批准后实现。

```
src/components/n_hardware_heic_encoding/
  README.md
  board/
    stream_probe.sh      第 3.2 节的 8 组推流与环境记录
    scan_hevc.py         NAL 与 slice header 解析，生成 summary.json 与 summary.md
    load_probe.py        第 3.6 节的两路并发编码与 CPU 时间记录
    stereo_probe.py      第 3.7 节的左眼 I 帧、右眼 P 帧编码与逐帧大小
  host/
    run_stream_probe.py  拷贝 board/ 至板上、运行、取回结果
    wrap_heic.py         在 PC 上将 HEVC 码流的第一帧不经重编码地封装为 HEIC
  results/
    stream_probe/        summary.md、summary.json、configs.tsv、env.txt
    cq_sweep/            第 3.4 节的 2 张源图
```

板上工作目录为 `~/component-n`，码流保留在 `~/component-n/stream_probe/streams/`，不取回主机。

第 3.2 节的结果在仓库根目录以一条命令复现：

```
uv run --no-project python src/components/n_hardware_heic_encoding/host/run_stream_probe.py
```

该命令在 PowerShell 与 POSIX shell 中相同。主机侧只用 Python 标准库以及 PATH 中的 `ssh` 与 `scp`，`--no-project` 使 uv 不同步项目依赖；板端只用 GStreamer 与系统自带的 `python3`。默认目标为 `ubuntu@q6490`，可用 `--target` 与 `--remote-dir` 改变；任何一步失败都以非零状态退出并给出失败的命令。已在板上工作目录清空的条件下运行，所得 8 组码流的字节数与第 3.2 节表中一致。

板上也可直接运行：`bash board/stream_probe.sh OUT_DIR`。

第 3.6 与 3.7 节的测量在板上直接运行，没有主机端的包装，结果留在板上，不取回主机：

```
python3 board/load_probe.py OUT_DIR
python3 board/stereo_probe.py OUT_DIR
```

两个脚本都需要 GStreamer、带 PIL 的 `python3` 以及免密的 `sudo dmesg`，输出 `summary.md`、`summary.json` 与 `env.txt` 于 `OUT_DIR`；`stereo_probe.py` 另在 `OUT_DIR/streams/` 保留码流。`load_probe.py` 在某一路管线失败时将该用例记为失败，并附管线报错与同一时段内核日志中的 msm_vidc 行；`stereo_probe.py` 在管线失败或帧型序列不符时以非零状态退出。失败的会话会泄漏，见第 3.5 节。

HEIC 封装在 PC 上进行，参数为码流文件或含 `.265` 文件的目录，输出 `.heic` 于同一目录：

```
uv run --no-project python src/components/n_hardware_heic_encoding/host/wrap_heic.py STREAM_OR_DIR
```

第 3.3 至 3.5 节的板端步骤尚无仓库内的脚本。

## 7. 局限与待定事项

- 第 3.4 节的素材为平涂插画与测试图，不含传感器噪声；相机画面在同一 `Constant Quality` 下的帧大小以 S4 为准。
- 第 3.3 至 3.5 节的板端步骤以临时脚本完成，尚不能由仓库内的命令复现。
- 单路 3072×1536@60 在实验平台上不可行，每次尝试还会泄漏一个会话（第 3.5 节）；单路拼接帧的吞吐与 CPU 负载须在 Q8B 上测定。
- 4.2 节的 QCS6490 编码规格未经核对；第 3.5 节的拒绝针对单个会话，其判据未定。
- 第 3.6 节的素材为重复的平涂插画帧，未记录逐帧时间戳，全系统计数受板上后台作业影响；零拷贝输入未经验证。
- 第 3.7 节的视差为均匀平移，不含遮挡与传感器噪声；右眼帧的画质未测，运动搜索范围只定出区间。
- Q8B 所用内核与视频驱动未定，3.8 节只覆盖 mainline 情形。
- 4.1 节的 10 Mbps 预算下，平涂插画素材的全帧内帧在 30 fps、`Constant Quality` = 1 时为每帧预算的 0.45 至 0.91 倍，余量有限；相机画面的帧大小未测，CQ 模式也不约束码率。
- `video_transmission/lists.md` 与 `dataflow.canvas` 中的码率仍为 256 kbps 与 1 Mbps，与 4.1 节的 10 Mbps 不一致。
