# 推理引擎选型

调研日期: 2026-12-01 至 2026-12-06. 文中数字均取自公开文档与社区报告, 未做实机验证.

## 1. 结论

宿主平台为 Radxa Dragon Q8B (Qualcomm Snapdragon 8cx Gen 3), 推理引擎为两颗 Hailo-8, 各占板上的一个 M.2 M Key 槽:

| 物料 | 型号 | 数量 | 参考单价 | 备注 |
| --- | --- | --- | --- | --- |
| Hailo-8 M.2 模块 | HM218B1C2LAE (Key B+M, 2280) | 2 | Mouser 约 $169 | Q8B 的两个槽均为 M Key 2280, 一个 PCIe 3.0 ×4, 一个 PCIe 3.0 ×2; M Key 插座兼容 Key B+M 的卡. Key B+M 版为 2 lane; 同价位的 HM218B1C2FAE 为 Key M, 4 lane |

合计约 $338, 不含 Q8B 与电源. 价格来自不同时间的缓存页面, Mouser 另有一处显示阶梯价 $201 至 $233.

选择 Hailo-8 的理由: 图像骨干为卷积网络 `regnetx_1.6gf`, 官方数字下它在 Hailo-8 与 Hailo-10H 上的吞吐相当 (2551 对 2742 FPS), 量化后精度相同; 双芯同跑只有两颗 Hailo-8 的组合有运行证据, 且 Hailo-8 的价格已知. 选择两颗同型号的理由: 两颗 Hailo-8 共用同一套 HailoRT 4.x 驱动, 是三种双芯组合里证据最充分的一种 (见 3.3).

Hailo-10H 不在本方案内. 标准 ViT-B 在 Hailo-8 上仅约 29 FPS; 日后若需要 ViT-B 或 VLM, 须另作安排.

## 2. 约束

- 宿主平台: Radxa Dragon Q8B, 加速器经板上的 M.2 M Key 槽接入.
- 开箱即用: 厂商提供驱动, 预编译模型与编译配方.
- 模型: 以卷积骨干 `regnetx_1.6gf` 为主, 兼顾标准 ViT.
- 权重: 自己训练, 需经厂商编译器转换.

## 3. 选型依据

### 3.1 Hailo Model Zoo 官方数字 (224×224)

| 模型 | 浮点 top-1 | Hailo-8 硬件 top-1 | Hailo-8 FPS (b1 / b8) | Hailo-10H 硬件 top-1 | Hailo-10H FPS (b1 / b8) |
| --- | --- | --- | --- | --- | --- |
| vit_tiny | 75.5 | 73.9 | 89.2 / 406 | 74.7 | 139 / 444 |
| vit_small | 81.5 | 80.0 | 70.2 / 309 | 80.5 | 116 / 414 |
| vit_base | 84.5 | 83.2 | 29.1 / 108 | 83.5 | 61.7 / 180 |
| deit_base | 80.9 | 80.0 | 28.5 / 107 | 79.8 | 50.9 / 140 |
| regnetx_1.6gf | 77.0 | 76.7 | 2551 / 2551 | 76.7 | 2742 / 2742 |
| dinov2_vits14_lc | 81.4 | 未收录于本次摘录 | 未收录于本次摘录 | 76.1 | 81.2 / 246 |

Hailo-8 取自 Model Zoo v2.20.0, Hailo-10H 取自 v5.5.0; `regnetx_1.6gf` 的 Hailo-10H 一栏取自 master 分支, 读取于 2026-12-10. 一则论坛帖称官方基准在 PCIe Gen3 x2 上测得; Q8B 的两个槽分别为 Gen3 ×4 与 ×2, 与该口径一致.

### 3.2 M.2 加速器候选对比

| 芯片 | 产品形态 | 价格 | 软件 | ViT 开箱证据 | 已知障碍 |
| --- | --- | --- | --- | --- | --- |
| Hailo-10H | M.2 模块 | 未查到 | HailoRT 5.x, `hailo-apps` | Model Zoo 提供预编译 ViT, DeiT, DINOv2 的 HEF | HailoRT 5.3.0 有吞吐衰减报告; 多颗同跑报错 |
| Hailo-8 | M.2 模块 | 约 $169 | HailoRT 4.x, `hailo-apps` | Model Zoo 提供预编译 ViT, DeiT 的 HEF | 无板载内存; ViT-B 仅约 29 FPS |
| DEEPX DX-M1 | M.2 模块 | 约 $190 | DEEPX SDK | 官方称 "partial support"; Sixfab 文档写 "not yet supported" | ViT 能否跑通存在文档矛盾 |
| Axera AX8850 | M5Stack LLM-8850 M.2 卡 | 未查到 | AXCL 驱动 | 基准表含 ViT-B/16 (162 / 207 IPS, 仅计器件端), Swin-T | 约 7 W, 主动散热 |
| Axelera Metis M.2 | M.2 卡 | 未查到 | Voyager SDK, 目前需在 Docker 中运行 | ViT-S/B/L, DINOv2-S/14 标为 Beta | 厂商文档对 M.2 槽的供电有额外要求 |
| EdgeCortix SAKURA-II | M.2 模块 | $249–349 | 未查到安装步骤 | 厂商列出 ViT, CLIP, MobileViT; 支持 BF16 | 模块 10 W 典型功耗; 独立验证很少 |
| MemryX MX3 | M.2 模块 | 未查到 | 未查到安装步骤 | 已验证 ViT-tiny, ViT-small | 权重容量有限, ViT-B 很可能放不下 |
| NXP Ara240 (原 Kinara Ara-2) | M.2 模块 | 未查到 | 未查到 | 仅类别级声明 | 宿主适配情况就不知道了 |
| Rockchip RK1820 / RK1828 | M.2 模块 | 未查到 | 未查到 | RKNN3 列出 ViT | 宿主适配情况就不知道了 |

Hailo 系是唯一同时提供预编译 ViT 模型以及公开编译配方的选择. 表中各家的证据均来自其他宿主, 在 Q8B 上都没有查到运行先例.

### 3.3 Q8B 上的双芯组合

Q8B 有两个 M.2 M Key 槽, 各走一条独立的 PCIe 3.0 链路, 双芯不需要 PCIe 交换芯片.

| 组合 | 硬件 | 软件 | 证据 |
| --- | --- | --- | --- |
| 两颗 Hailo-8 | 可行, 各占一个 M.2 槽 | 可行, 同一套 HailoRT 4.x 驱动 | 一位论坛用户称在单机上运行 4 颗以上 Hailo-8. Q8B 上两颗同跑的实测没有查到 |
| Hailo-8 加 Hailo-10H | 可行, 各占一个 M.2 槽 | 有官方路径, 内容未读到 | Hailo 员工指向 HailoRT User Guide 第 3.4 节 "Coexistence with Hailo-10H on the Same Host", 该手册需登录 Developer Zone |
| 两颗 Hailo-10H | 可识别 | 目前跑不通 | 一位用户报告 `hailortcli scan` 能看到两颗, 但 `run2 --device-count 2` 报错; 无 Hailo 官方回复 |

供电: Hailo-8 手册给出的工作功耗为每颗 3.4 至 4.7 W, 两颗合计最高约 9.4 W, 由两个 M.2 槽的 3.3 V 分别供给; Q8B 每个槽的 3.3 V 电流上限没有查到.

两个 M.2 槽都用于 Hailo-8 后, 系统盘放在 UFS 模组或 microSD 上.

## 4. 已知风险

1. **官方配方只覆盖原版 `regnetx_1.6gf`.** 即 224×224×3 输入的 1000 类分类器. 本项目的骨干改了输入规格与 stage 4 的步长, 其编译与实测见 [组件 p](../../../src/components/p_regnetx_integer_replica/README.md).
2. **自训练权重量化后掉多少精度就不知道了.** 官方 `regnetx_1.6gf` 从 77.0 掉到 76.7.
3. **Transformer 类的自训练模型没有查到编译成功的先例.** 一位用户在 DFC 5.2.0 与 5.3.0 上转换 SwinV2, ViT, ConvNeXt 架构的三个 ONNX 模型, 全部在解析阶段失败. 该报告针对 Hailo-10H 的工具链; Hailo-8 的工具链是否有同类问题就不知道了.
4. **Hailo-8 上 `regnetx_1.6gf` 的 b1 与 b8 吞吐同为 2551 FPS.** 该数字像是触到了某个上限; Q8B 上的实际吞吐需要实机测量.
5. **HailoRT 在 Q8B 的内核上没有查到运行先例.** PCIe 驱动需针对 Radxa 的内核编译; 两颗同跑同样没有实测报告.
6. **M.2 槽的供电余量没有数据.** 每颗 Hailo-8 最高约 4.7 W, 槽的 3.3 V 电流上限须从原理图或实测确认.

## 5. 操作约束

- 宿主侧使用 HailoRT 4.x (4.23); Model Zoo 使用 v2.x 分支.
- Hailo 只正式支持在 x86 的 Ubuntu 或 WSL2 上运行 Dataflow Compiler; macOS 不可用.
- Hailo-8 的编译产物与 Hailo-10H 不通用.

## 6. 验证顺序

1. 在 x86 机器上以 `regnetx_1.6gf` 的骨干在 Hailo-8 工具链上编译. 这一步不需要硬件.
2. 在模拟器中对比量化前后的精度.
3. 硬件到货后, 先单颗接入, 在 Q8B 上用 `hailortcli benchmark` 测量实际吞吐.
4. 两颗同时接入, 确认 `hailortcli scan` 能识别两颗, 再测量双芯同跑时的吞吐与整机功耗.

## 7. 来源

- [Radxa Dragon Q8B 文档](https://docs.radxa.com/en/dragon/q8b), [产品页](https://radxa.com/products/dragon/q8b/)
- [Hailo-8 M.2 模块规格](https://hailo.ai/products/ai-accelerators/hailo-8-m2-ai-acceleration-module/)
- [Hailo Model Zoo — HAILO8 classification](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO8/HAILO8_classification.rst)
- [Hailo Model Zoo — HAILO10H classification](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO10H/HAILO10H_classification.rst)
- [Hailo Model Zoo — regnetx_1.6gf 配置](https://github.com/hailo-ai/hailo_model_zoo/blob/master/hailo_model_zoo/cfg/networks/regnetx_1.6gf.yaml), [量化脚本](https://github.com/hailo-ai/hailo_model_zoo/blob/master/hailo_model_zoo/cfg/alls/generic/regnetx_1.6gf.alls)
- [Hailo-8 Datasheet Rev 1.9.2](https://hailo.ai/hailo-files/hailo-8-datasheet-en/)
- [Mouser — HM218B1C2LAE](https://www.mouser.co.il/ProductDetail/Hailo/HM218B1C2LAE?qs=KLj0QfLrw0GOBuJ%2Bj0roEA%3D%3D)
- [Hailo Community — Hailo-8 与 Hailo-10H 能否同机运行](https://community.hailo.ai/t/is-it-possible-to-run-hailo-8-and-hailo-10h-concurrently-on-a-single-bare-metal-ubuntu-host/19643)
- [Hailo Community — Multi card hailo-10](https://community.hailo.ai/t/multi-card-hailo-10/19722)
- [Hailo Community — DFC 对 Transformer 模型转换失败](https://community.hailo.ai/t/hailo-10h-on-rpi5-undocumented-api-findings-dfc-conversion-failures-with-transformer-based-models-swinv2-vit-convnext/18979)
- [Hailo Community — Hailo-10H 吞吐衰减](https://community.hailo.ai/t/hailo-10h-throughput-degrades-irreversibly-within-minutes-of-continuous-use-125-41-fps-only-host-reboot-recovers/19218)
- [Hailo Community — 官方基准口径](https://community.hailo.ai/t/official-fps-benchmark-on-hailo-8-using-raspberry-pi-5/18873)
- [Hailo Community — Mac M1 无法编译](https://community.hailo.ai/t/cant-compile-from-onnx-to-hef-on-mac-m1/12061)
- [DEEPX DX-AllSuite Release Notes](https://developer.deepx.ai/tech-docs/2.4.0/DX-AllSuite/Release_Notes/), [Sixfab supported models](https://docs.sixfab.com/docs/ai-model-deployment-supported-models)
- [M5Stack LLM-8850 NPU Benchmark](https://docs.m5stack.com/en/guide/ai_accelerator/llm-8850/m5_llm_8850_npu_benchmark)
- [Axelera Voyager SDK release notes](https://docs.axelera.ai/sdk/release-notes/)
- [EdgeCortix — SAKURA-II 发布稿](https://www.edgecortix.com/en/press-releases/edgecortixs-sakura-ii-ai-accelerator-brings-low-power-generative-ai-to-raspberry-pi-5-and-other-arm-based-platforms)
- [MemryX Transformer Support](https://developer.memryx.com/support/transformer_support.html)
- [NXP Ara240](https://www.nxp.com/products/ARA240)
- [Geniatech RK1828/RK1820 M.2](https://www.geniatech.com/rk1828-rk1820-m2-ai-computing-card/), [rknn3-toolkit](https://github.com/airockchip/rknn3-toolkit)
