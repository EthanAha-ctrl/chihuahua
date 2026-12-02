# ViT / FastViT 推理引擎选型

调研日期: 2026-12-01 至 2026-12-02. 文中数字均取自公开文档与社区报告, 未做实机验证.

## 1. 结论

宿主平台为 Raspberry Pi 5, 推理引擎为两颗 Hailo-8, 经一块带 PCIe 交换芯片的双 M.2 扩展板接入:

| 物料 | 型号 | 数量 | 参考单价 | 备注 |
| --- | --- | --- | --- | --- |
| 双 M.2 扩展板 | Seeed PCIe 3.0 Switch to dual M.2 HAT (ASM2806) | 1 | 首发约 $45 | 支持 2230 / 2242 / 2260 / 2280; 额定 5V/3A, 其中顶针 2A, PCIe 排线 1A |
| Hailo-8 M.2 模块 | HM218B1C2LAE (Key B+M, 2280) | 2 | Mouser 约 $169 | 必须是 Key B+M; 同价位的 HM218B1C2FAE 为 Key M, 不适用 |
| 电源 | Raspberry Pi 官方 27 W USB-C | 1 | 未查 | Hailo 的 Pi 5 安装文档建议使用 |

合计约 $383, 不含 Pi 5 与电源. 价格来自不同时间的缓存页面, Mouser 另有一处显示阶梯价 $201 至 $233.

选择 Hailo-8 的理由: 模型以 FastViT 为主, 官方 `fastvit_sa12` 在 Hailo-8 上的吞吐约为 Hailo-10H 的四倍, 量化后精度相同. 选择两颗同型号的理由: 两颗 Hailo-8 共用同一套 HailoRT 4.x 驱动, 是三种双芯组合里证据最充分的一种 (见 3.3).

Hailo-10H 不在本方案内. 标准 ViT-B 在 Hailo-8 上仅约 29 FPS; 日后若需要 ViT-B 或 VLM, 须另作安排.

## 2. 约束

- 宿主平台: Raspberry Pi 5.
- 开箱即用: apt 安装, 厂商提供预编译模型与编译配方.
- 模型: 以 FastViT 为主, 兼顾标准 ViT.
- 权重: 自己训练, 需经厂商编译器转换.

## 3. 选型依据

### 3.1 Hailo Model Zoo 官方数字 (224×224)

| 模型 | 浮点 top-1 | Hailo-8 硬件 top-1 | Hailo-8 FPS (b1 / b8) | Hailo-10H 硬件 top-1 | Hailo-10H FPS (b1 / b8) |
| --- | --- | --- | --- | --- | --- |
| vit_tiny | 75.5 | 73.9 | 89.2 / 406 | 74.7 | 139 / 444 |
| vit_small | 81.5 | 80.0 | 70.2 / 309 | 80.5 | 116 / 414 |
| vit_base | 84.5 | 83.2 | 29.1 / 108 | 83.5 | 61.7 / 180 |
| deit_base | 80.9 | 80.0 | 28.5 / 107 | 79.8 | 50.9 / 140 |
| fastvit_sa12 | 79.8 | 76.7 | 1113 / 1113 | 76.7 | 279 / 841 |
| dinov2_vits14_lc | 81.4 | 未收录于本次摘录 | 未收录于本次摘录 | 76.1 | 81.2 / 246 |

Hailo-8 取自 Model Zoo v2.20.0, Hailo-10H 取自 v5.5.0. 一则论坛帖称官方基准在 PCIe Gen3 x2 上测得; Pi 5 只有 x1, 实际吞吐会偏低.

### 3.2 Raspberry Pi 5 上的候选对比

| 芯片 | Pi 5 上的产品形态 | 价格 | 安装路径 | ViT 开箱证据 | 已知障碍 |
| --- | --- | --- | --- | --- | --- |
| Hailo-10H | Raspberry Pi AI HAT+ 2 (官方) | $200 | apt 包 `hailo-h10-all`, `hailo-apps` | Model Zoo 提供预编译 ViT, DeiT, DINOv2, FastViT 的 HEF | HailoRT 5.3.0 有吞吐衰减报告; 多颗同跑报错 |
| Hailo-8 | Raspberry Pi AI HAT+ (官方), 或 M.2 模块 | HAT $110; M.2 模块约 $169 | apt 包 `hailo-all`, `hailo-apps` | Model Zoo 提供预编译 ViT, DeiT, FastViT 的 HEF | 无板载内存; ViT-B 仅约 29 FPS |
| DEEPX DX-M1M | Sixfab AI HAT+ | $150 | DEEPX SDK | 官方称 "partial support"; Sixfab 文档写 "not yet supported" | ViT 能否跑通存在文档矛盾 |
| Axera AX8850 | M5Stack LLM-8850 Kit | 未查到 | M5Stack APT 源装 AXCL 驱动 | 基准表含 ViT-B/16 (162 / 207 IPS, 仅计器件端), Swin-T | 需独立 9V/3A 供电; 需冷启动复位 PCIe; 旧款 AI-8850 模块已标 EOL; 约 7 W, 主动散热 |
| Axelera Metis M.2 | 官方 M.2 HAT+ 加 Metis 卡 | 未查到 | Voyager SDK, 目前需在 Docker 中运行 | ViT-S/B/L, DINOv2-S/14 标为 Beta | 卡在 M.2 HAT+ 上无法正常固定; 厂商文档称 Pi 5 的 M.2 供电不达标 |
| EdgeCortix SAKURA-II | M.2 模块, 厂商称已适配 Pi 5 | $249–349 | 未查到安装步骤 | 厂商列出 ViT, CLIP, MobileViT; 支持 BF16 | 模块 10 W 典型功耗; 独立验证很少 |
| MemryX MX3 | M.2 模块 | 未查到 | Pi 5 安装步骤未查到 | 已验证 ViT-tiny, ViT-small | 权重容量有限, ViT-B 很可能放不下 |
| NXP Ara240 (原 Kinara Ara-2) | M.2 模块 | 未查到 | Pi 5 支持未查到 | 仅类别级声明 | Pi 5 适配情况就不知道了 |
| Rockchip RK1820 / RK1828 | M.2 模块 | 未查到 | Pi 5 支持未查到 | RKNN3 列出 ViT | Pi 5 适配情况就不知道了 |

Hailo 系是唯一同时满足 apt 安装, 预编译 ViT 与 FastViT 模型两项的选择. FastViT 的公开吞吐与量化后精度只有 Hailo 一家提供.

### 3.3 Pi 5 上的双芯组合

Pi 5 只有一条 PCIe 通道. 官方 AI HAT+ 把芯片焊在板上并独占排线, 无法叠两块; 双芯须使用 M.2 模块加 PCIe 交换板.

| 组合 | 硬件 | 软件 | 证据 |
| --- | --- | --- | --- |
| 两颗 Hailo-8 | 可行, 经双 M.2 交换板 | 可行, 同一套 HailoRT 4.x 驱动 | 一位论坛用户称在单机上运行 4 颗以上 Hailo-8; Seeed 的双 M.2 板写明支持 Hailo-8/8L. Pi 5 上两颗同跑的实测没有查到 |
| Hailo-8 加 Hailo-10H | 可行, 经双 M.2 交换板 | 有官方路径, 内容未读到 | Hailo 员工指向 HailoRT User Guide 第 3.4 节 "Coexistence with Hailo-10H on the Same Host", 该手册需登录 Developer Zone; Raspberry Pi 的 apt 包写明两套不能共存 |
| 两颗 Hailo-10H | 可识别 | 目前跑不通 | 一位用户报告 `hailortcli scan` 能看到两颗, 但 `run2 --device-count 2` 报错; 无 Hailo 官方回复 |

供电核算以 Seeed 板的 15 W 为准: Hailo-8 手册给出的工作功耗为每颗 3.4 至 4.7 W, 两颗合计最高约 9.4 W.

## 4. 已知风险

1. **官方配方只覆盖 `fastvit_sa12`.** 其他变体 (t8, s12, sa24 等) 没有现成配置, 需要自己写, 能否通过解析就不知道了.
2. **FastViT 量化掉 3.1 点.** 官方配方已使用 `optimization_level=4` 与卷积层激活裁剪, 仍从 79.8 掉到 76.7. 自训练权重掉多少就不知道了.
3. **自训练 FastViT 没有查到编译成功的先例.** 一位用户在 DFC 5.2.0 与 5.3.0 上转换 SwinV2, ViT, ConvNeXt 架构的三个 ONNX 模型, 全部在解析阶段失败. 该报告针对 Hailo-10H 的工具链; Hailo-8 的工具链是否有同类问题就不知道了.
4. **Hailo-8 上 `fastvit_sa12` 的 b1 与 b8 吞吐同为 1113 FPS.** 该数字像是触到了某个上限; Pi 5 单通道 PCIe 上能剩多少需要实机测量.
5. **两颗 Hailo-8 同插 Seeed 板在 Pi 5 上没有查到实测报告.** 厂商宣传的场景是一颗 Hailo 加一块 SSD.
6. **两颗芯片共享一条单通道链路.** 交换芯片不增加总带宽. Sixfab 实测 Pi 5 的视频解码上限为 91 至 122 FPS, 宿主一侧可能先于芯片成为瓶颈.

## 5. 操作约束

- Pi 5 上的系统包为 `hailo-all` (HailoRT 4.23); Model Zoo 使用 v2.x 分支.
- Hailo 只正式支持在 x86 的 Ubuntu 或 WSL2 上运行 Dataflow Compiler; macOS 不可用.
- Hailo-8 的编译产物与 Hailo-10H 不通用.
- Seeed 的 wiki 有该扩展板的配置与基准页面, 其内容本次未读到.

## 6. 验证顺序

1. 导出 ONNX 前对 FastViT 做重参数化 (deploy 模式).
2. 在 x86 机器上用官方 `fastvit_sa12` 配方, 以自训练权重在 Hailo-8 工具链上编译. 这一步不需要硬件.
3. 在模拟器中对比量化前后的精度.
4. 硬件到货后, 先单颗接入, 在 Pi 5 上用 `hailortcli benchmark` 测量实际吞吐.
5. 两颗同时接入, 确认 `hailortcli scan` 能识别两颗, 再测量双芯同跑时的吞吐与整机功耗.

## 7. 来源

- [Hailo Model Zoo — HAILO8 classification](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO8/HAILO8_classification.rst)
- [Hailo Model Zoo — HAILO10H classification](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO10H/HAILO10H_classification.rst)
- [Hailo Model Zoo — fastvit_sa12 配置](https://github.com/hailo-ai/hailo_model_zoo/blob/master/hailo_model_zoo/cfg/networks/fastvit_sa12.yaml), [量化脚本](https://github.com/hailo-ai/hailo_model_zoo/blob/master/hailo_model_zoo/cfg/alls/generic/fastvit_sa12.alls)
- [Hailo-8 Datasheet Rev 1.9.2](https://hailo.ai/hailo-files/hailo-8-datasheet-en/)
- [Seeed — PCIe 3.0 Switch to dual M.2 HAT](https://www.seeedstudio.com/PCIe3-0-to-dual-M-2-hat-for-Raspberry-Pi-5-p-6358.html), [数据手册](https://mm.digikey.com/Volume0/opasdata/d220001/medias/docus/8932/103110065.pdf), [Seeed Wiki](https://wiki.seeedstudio.com/raspberry_pi_5_uses_pcie_hat_dual_hat/)
- [CNX Software — PCIe 3.0 双 M.2 HAT 介绍](https://www.cnx-software.com/2025/01/21/pcie3-0-to-dual-m-2-hat-for-raspberry-pi-5-features-asmedia-asm2806-pcie-3-0-switch/)
- [Mouser — HM218B1C2LAE](https://www.mouser.co.il/ProductDetail/Hailo/HM218B1C2LAE?qs=KLj0QfLrw0GOBuJ%2Bj0roEA%3D%3D)
- [Hailo Community — Hailo-8 与 Hailo-10H 能否同机运行](https://community.hailo.ai/t/is-it-possible-to-run-hailo-8-and-hailo-10h-concurrently-on-a-single-bare-metal-ubuntu-host/19643)
- [Hailo Community — Multi card hailo-10](https://community.hailo.ai/t/multi-card-hailo-10/19722)
- [hailo-rpi5-examples — Pi 5 安装文档](https://github.com/hailo-ai/hailo-rpi5-examples/blob/main/doc/install-raspberry-pi5.md)
- [Raspberry Pi AI HAT+ 2 产品页](https://www.raspberrypi.com/products/ai-hat-plus-2/)
- [Raspberry Pi 文档 — AI software](https://raspberrypi.com/documentation/computers/ai.html)
- [Hailo Community — DFC 对 Transformer 模型转换失败](https://community.hailo.ai/t/hailo-10h-on-rpi5-undocumented-api-findings-dfc-conversion-failures-with-transformer-based-models-swinv2-vit-convnext/18979)
- [Hailo Community — Hailo-10H 吞吐衰减](https://community.hailo.ai/t/hailo-10h-throughput-degrades-irreversibly-within-minutes-of-continuous-use-125-41-fps-only-host-reboot-recovers/19218)
- [Hailo Community — Pi 5 上的官方基准口径](https://community.hailo.ai/t/official-fps-benchmark-on-hailo-8-using-raspberry-pi-5/18873)
- [Hailo Community — Mac M1 无法编译](https://community.hailo.ai/t/cant-compile-from-onnx-to-hef-on-mac-m1/12061)
- [Sixfab — Pi 5 AI HAT 基准对比](https://sixfab.com/blog/raspberry-pi-5-ai-hat-benchmark-deepx-vs-hailo/)
- [DEEPX DX-AllSuite Release Notes](https://developer.deepx.ai/tech-docs/2.4.0/DX-AllSuite/Release_Notes/), [Sixfab supported models](https://docs.sixfab.com/docs/ai-model-deployment-supported-models)
- [M5Stack LLM-8850 NPU Benchmark](https://docs.m5stack.com/en/guide/ai_accelerator/llm-8850/m5_llm_8850_npu_benchmark), [LLM-8850 Kit 文档](https://docs.m5stack.com/en/ai_hardware/LLM-8850_Kit)
- [Axelera Voyager SDK release notes](https://docs.axelera.ai/sdk/release-notes/), [RidgeRun — Metis M.2 on Raspberry Pi 5](https://www.ridgerun.ai/post/axelera-metis-m2-on-raspberry-pi-5)
- [EdgeCortix — SAKURA-II 适配 Raspberry Pi 5](https://www.edgecortix.com/en/press-releases/edgecortixs-sakura-ii-ai-accelerator-brings-low-power-generative-ai-to-raspberry-pi-5-and-other-arm-based-platforms)
- [MemryX Transformer Support](https://developer.memryx.com/support/transformer_support.html)
- [NXP Ara240](https://www.nxp.com/products/ARA240)
- [Geniatech RK1828/RK1820 M.2](https://www.geniatech.com/rk1828-rk1820-m2-ai-computing-card/), [rknn3-toolkit](https://github.com/airockchip/rknn3-toolkit)
