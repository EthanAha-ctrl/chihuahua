# 相机模组选型

调研日期: 2026-12-09. 文中数字取自厂家文档, Radxa 原理图, 内核邮件列表与经销商页面, 未做实机验证.

选定一块自研的立体相机板: 板上两颗 Sony IMX577, 一颗 Lattice CrossLink-NX FPGA, 一颗 Bosch IMU (型号待定). FPGA 把两路 CSI-2 以 virtual channel 聚合为一路 4-lane, 接 Radxa Dragon Q8B 的 50-pin 板对板座 J16. 它在 [electronics list](lists.md) 中的条目是 `camera`.

2026-12-02 选定的 Raspberry Pi 5 加两块 Kurokesu 477C-CSI-M12 的方案已作废: 主机改为 Q8B, Q8B 只引出一路 CSI.

## 主机接口

Q8B 的 SoC (SC8280XP) 有 CSI0 至 CSI3 四路 PHY. 原理图 V1.30 第 9 页上 CSI0, CSI1, CSI2 的引脚全部悬空, 只有 CSI3 引到第 49 页的 J16 (`BTB_S_50P`).

| J16 引脚 | 网络名 | 类别 | 说明 |
| --- | --- | --- | --- |
| 1 | `CSI3_NC_CLK_P` | CSI | CSI3 时钟对, 正 |
| 2 | `CSI3_A0_CLK_M` | CSI | CSI3 时钟对, 负 |
| 3 | `GND` | 地 |  |
| 4 | `CSI3_B0_LN0_P` | CSI | 数据 lane 0, 正 |
| 5 | `CSI3_C0_LN0_M` | CSI | 数据 lane 0, 负 |
| 6 | `GND` | 地 |  |
| 7 | `CAM_MCLK3` | 相机 | 唯一的相机主时钟 |
| 8 | `CAM3_RESET_N` | 相机 | 唯一的相机 reset, 低有效 |
| 9 | `CCI_I2C5_SDA` | 相机 | 唯一的 I²C; 板上 R403 10 kΩ 上拉到 VCC_1V8 |
| 10 | `CCI_I2C5_SCL` | 相机 | 板上 R404 10 kΩ 上拉到 VCC_1V8 |
| 11 | `GND` | 地 |  |
| 12 | `QPS_DS0_PCIE0_TX1_M` | PCIe | lane 1 发送, 负; 板上串 C179 220 nF |
| 13 | `QPS_DS0_PCIE0_TX1_P` | PCIe | lane 1 发送, 正; 板上串 C181 220 nF |
| 14 | `GND` | 地 |  |
| 15 | `QPS_DS0_PCIE0_TX0_M` | PCIe | lane 0 发送, 负; 板上串 C628 220 nF |
| 16 | `QPS_DS0_PCIE0_TX0_P` | PCIe | lane 0 发送, 正; 板上串 C629 220 nF |
| 17 | `GND` | 地 |  |
| 18 | `QPS_DS0_PCIE0_REFCLK_M` | PCIe | 参考时钟, 负 |
| 19 | `QPS_DS0_PCIE0_REFCLK_P` | PCIe | 参考时钟, 正 |
| 20 | `VCC_3V3` | 电源 |  |
| 21 | `VCC_3V3` | 电源 |  |
| 22 | `VCC_3V3` | 电源 |  |
| 23 | `VCC_3V3` | 电源 |  |
| 24 | `VCC_3V3` | 电源 |  |
| 25 | `VCC_3V3` | 电源 |  |
| 26 | `GND` | 地 |  |
| 27 | `GND` | 地 |  |
| 28 | `GND` | 地 |  |
| 29 | `GND` | 地 |  |
| 30 | `GND` | 地 |  |
| 31 | `GND` | 地 |  |
| 32 | `GND` | 地 |  |
| 33 | `QPS_DS0_PCIE0_RX0_P` | PCIe | lane 0 接收, 正 |
| 34 | `QPS_DS0_PCIE0_RX0_M` | PCIe | lane 0 接收, 负 |
| 35 | `GND` | 地 |  |
| 36 | `QPS_DS0_PCIE0_RX1_P` | PCIe | lane 1 接收, 正 |
| 37 | `QPS_DS0_PCIE0_RX1_M` | PCIe | lane 1 接收, 负 |
| 38 | `GND` | 地 |  |
| 39 | `PCIE0_WAKEn_3V3_CN` | PCIe | WAKE#, 经板上电平转换到 3.3 V |
| 40 | `PCIE0_CLKREQn_3V3_CN` | PCIe | CLKREQ#, 经板上电平转换到 3.3 V |
| 41 | `PCIE0_PERSTn_3V3_CN` | PCIe | PERST#, 经板上电平转换到 3.3 V |
| 42 | `GND` | 地 |  |
| 43 | `CSI3_C2_LN3_M` | CSI | 数据 lane 3, 负 |
| 44 | `CSI3_B2_LN3_P` | CSI | 数据 lane 3, 正 |
| 45 | `GND` | 地 |  |
| 46 | `CSI3_A2_LN2_M` | CSI | 数据 lane 2, 负 |
| 47 | `CSI3_C1_LN2_P` | CSI | 数据 lane 2, 正 |
| 48 | `GND` | 地 |  |
| 49 | `CSI3_B1_LN1_M` | CSI | 数据 lane 1, 负 |
| 50 | `CSI3_A1_LN1_P` | CSI | 数据 lane 1, 正 |

汇总: CSI 占 1, 2, 4, 5, 43, 44, 46, 47, 49, 50; 相机控制占 7 至 10; PCIe 2-lane 占 12, 13, 15, 16, 18, 19, 33, 34, 36, 37, 39 至 41; 3.3 V 占 20 至 25; 其余 17 个引脚为地.

- 原理图上 J16 的两列引脚号相对: 1 对 50, 2 对 49, 依此类推至 25 对 26. 实物座子上引脚 1 的位置要对照 Radxa 的元件布置图.
- CSI 的网络名同时带 C-PHY 的 trio 名 (A0, B0, C0 等) 与 D-PHY 的 lane 名; 本设计按 D-PHY 使用.
- PCIe 来自板上的 QPS615 交换芯片的下行口 DS0. 发送对已在 Q8B 板上串了隔直电容, 接收对没有; 三根边带信号经板上的 MOS 电平转换到 3.3 V.
- `CAM_MCLK3` 与 `CAM3_RESET_N` 的电平原理图这一页没有标注; I²C 上拉到 1.8 V.
- 座子上没有 1.8 V 电源脚, 也没有多余的 GPIO.

引脚号与网络名读自原理图 V1.30 第 49 页的 4 倍渲染图, 画板时以原理图原件为准.

## 选定方案

| 项 | 决定 | 依据 |
| --- | --- | --- |
| 主机 | Radxa Dragon Q8B, 不改板 | 用户决定 |
| Sensor | 两颗 Sony IMX577 | 1/2.3 英寸, 4056 × 3040, 像元 1.55 µm; 取代 IMX477 |
| 读出规格 | 每颗 1520 × 1520, RAW10, 60 fps, 取自 2×2 binning 后的中心方形窗口 | 用户要求; 窗口边长 4.71 mm, 对应 1/2.3 英寸圆像鱼眼 |
| 每路带宽 | 有效载荷 1.39 Gbps, 含消隐约 1.6 Gbps (消隐按 15% 估) | 1520 × 1520 × 10 × 60 |
| Sensor 到 FPGA | 每颗 2-lane, 每 lane 约 0.8 Gbps | IMX577 单 lane 上限 2.1 Gbps |
| 合并器件 | Lattice CrossLink-NX, 放在相机板上 | 用户决定; 两组硬核 4-lane D-PHY, 每 lane 2.5 Gbps |
| 合并方式 | virtual channel 聚合: 两路各带一个 VC ID, 交替发送 | 用户决定; Lattice 的参考设计 FPGA-RD-02148 在维护 |
| FPGA 到主机 | 一路 4-lane; 有效载荷 2.77 Gbps, 含消隐约 3.2 Gbps, 每 lane 约 0.8 Gbps | 两路之和 |
| 同步 | 两颗 sensor 共用一颗晶振作 INCK, XVS 与 XHS 互连 | 消除两路之间的时钟漂移, 行级锁定的前提 |
| IMU | Bosch, 板载, 与相机刚性固连; 型号在 BMI088, BMI330, BMI323, BMI270 四款中按库存确定 | 见下文 IMU 一节; 不用 InvenSense |
| 镜头座 | 两个 M12 座 | 用户要求 |
| 基线 | 由本仓库的几何优化给出 | 用户决定; 两颗 sensor 在同一块刚性板上, 基线在开板时固定 |
| 控制总线 | 两颗 sensor, FPGA 与 IMU 都挂在 CCI_I2C5 上; 两颗 sensor 的地址要错开 | J16 只有一组 I²C |
| 供电 | 板上由 3.3 V 生成 sensor 的 2.8 V, 1.8 V, 1.05 V 与 FPGA 的核电压 | J16 只供 3.3 V |
| Bitstream | 自行开发, 基于 Lattice 参考设计, 用 Radiant 的免费授权 | 用户决定 |
| 板的硬件设计 | 委托深圳的 design house | 用户决定 |

## 合并器件

| 型号 | 逻辑规模 | 封装 | 单价 (小批量) | 状态 |
| --- | --- | --- | --- | --- |
| LIFCL-40 | 40k 逻辑单元 | 121 csfBGA, 6 × 6 mm | 约 $39–52 | 首选 |
| LIFCL-17 | 17k 逻辑单元 | 72 WLCSP, 3.7 × 4.1 mm, 0.4 mm 间距 | 约 $16–19 | 待核实, 见下 |

两个型号都只有两组硬核 D-PHY, 而本设计需要两路进, 一路出共三路接口. 输出走硬核; 两路输入中至少一路要用普通高速 I/O 搭的软核 D-PHY. 软核的速率上限低于硬核.

**待核实: LIFCL-17 是否够用.** 聚合要缓存整行像素 (1520 像素 × 10 bit × 两路), 它的块存储够不够没有核实; 72 WLCSP 引出的高速差分对够不够接两路软核输入也没有核实, 该封装的用户 I/O 数在不同资料里写的是 36, 40, 45, 互相不一致.

FPGA 之外, 板上还要一颗 SPI flash 存 bitstream: CrossLink-NX 的配置是易失的, 上电后从外部 flash 加载.

Lattice 的 virtual channel 聚合参考设计: 文档 FPGA-RD-02148, v1.2, 2025-10-28, 在维护, 免费; CrossLink-NX 上支持 2 至 8 路输入, 1, 2, 4 lane, 全部 RAW 数据类型.

开发工具 Lattice Radiant 的免费授权覆盖 CrossLink-NX, 支持 Windows 11, RHEL 8 与 9, Ubuntu 22.04 与 24.04, 没有 macOS 版. 评估板为 LIFCL-40-EVN (LIFCL-40-9BG400C, 带 CSI-2 相机座与 Raspberry Pi 排针).

## IMU

候选限定为 Bosch, 共四款, 由 design house 查询库存后确定型号. 数据取自 Bosch 官网产品页:

| 型号 | Bosch 的定位 | 封装 | 陀螺噪声密度 | 加速度计噪声密度 | ODR | 中断脚 | 接口 | 上游内核驱动 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BMI088 | 无人机与机器人 | 3 × 4.5 × 0.95 mm | 0.014 °/s/√Hz | 175 µg/√Hz | 12.5 Hz–2 kHz | 4 | SPI, I²C | 加速度计有 `bmi088-accel`, I²C 与 SPI 两种; 陀螺部分没有查到 |
| BMI330 | 通用低功耗; 农业, 工业, 机器人; 最高 105 °C | 2.5 × 3.0 × 0.83 mm | 0.007 °/s/√Hz | 180 µg/√Hz | 12.5 Hz–6.4 kHz | 2 | I³C, I²C, SPI | 没有查到 |
| BMI323 | 通用; 手机, 可穿戴, 游戏 | 2.5 × 3.0 × 0.83 mm | 0.007 °/s/√Hz | 180 µg/√Hz | 至 6.4 kHz | 2 | I³C, I²C, SPI | `drivers/iio/imu/bmi323` |
| BMI270 | 可穿戴与耳戴 | 2.5 × 3.0 × 0.8 mm | 0.007 °/s/√Hz | 160 µg/√Hz | 加速度计至 1.6 kHz, 陀螺至 6.4 kHz | 2 | SPI, I²C | `drivers/iio/imu/bmi270` |

四款的 VDDIO 范围都覆盖 1.8 V, 与 J16 上 1.8 V 的 I²C 直接相容. BMI088 是其中唯一由 Bosch 明确定位于无人机与机器人的型号, 加速度计与陀螺各有两个中断脚, 陀螺噪声密度为另外三款的两倍. BMI330, BMI323, BMI270 的封装尺寸相近, 引脚是否兼容没有核对; BMI088 的封装与它们不同, 型号要在画板前确定.

四款的产品页都没有列出外部同步输入脚. 相机与 IMU 的时间对齐因此要靠把 sensor 的 XVS 或 strobe 与 IMU 的 data-ready 引到同一个时间戳源上. J16 没有多余的 GPIO, 这两个信号若要进主机, 需要另走 Q8B 的 40-pin 排针.

IMU 走 CCI_I2C5 时采样率受这组 I²C 的速率限制; 要更高的采样率须另从 40-pin 排针引 SPI. 接口取哪一种还没有定.

## 已否决的方案

| 方案 | 否决原因 |
| --- | --- |
| Qualcomm CSIPHY combo 模式, 两颗 IMX577 直连 | 第二个口只有 1 条数据 lane, IMX577 公开资料只有 2-lane 与 4-lane 输出; 上游内核只为 X1E80100 写了描述, 驱动拒绝该模式, SC8280XP 没有覆盖 |
| Combo 模式, 换用 OV4689 | 约 40 fps, 达不到 60 fps; 像元降到 2 µm; 仍需自写内核驱动 |
| 换用引出多路 CSI 的主机 | 用户不换主机 |
| Raspberry Pi 5 加两块 Kurokesu 477C-CSI-M12 | 主机已改为 Q8B |

Combo 模式的 lane 划分, 取自 Qualcomm 的 RB5 移植文档: 第一颗相机用 PHY lane 2:0, 时钟在 lane 1, 数据最多 2 条; 第二颗用 lane 4:3, 时钟在 lane 4, 数据 1 条在 lane 3.

## 没有核实的

- SC8280XP 的 camss 是否能按 virtual channel 把一路 CSI 拆成两路图像. 这是选定方案在主机软件上的前提.
- LIFCL-17 的存储与高速差分对数量, 见合并器件一节.
- CrossLink-NX 软核 D-PHY 接收的每 lane 速率上限, 须不低于这里的 0.8 Gbps.
- 聚合的延迟: Lattice 称极小, 没有给数字.
- 输出端的时钟模式 (连续或非连续) 与线速率要与 SC8280XP 的 CSIPHY 接收端对上. Arducam 论坛有 CamArray 接自制主机时检测不到时钟 lane 的案例, bitstream 里应做成可配置.
- IMX477 的停产: Sony 的官方通知没有找到, 旁证为 NVIDIA 论坛 2024 年的帖子与 Luxonis 把 IMX477 模组下架并以 IMX577 替代.
- IMX577 单 lane 2.1 Gbps 的上限来自转载的规格摘要, Sony 原件没有读到.
- IMX577 是否有 1-lane 输出模式: 公开资料只列 2-lane 与 4-lane, 完整寄存器手册没有拿到.
- IMX577 的驱动: 上游内核的 `imx412` 据记忆覆盖 IMX577, 没有针对 Q8B 的内核查证.
- 两颗 IMX577 的 I²C 地址选择方式, 以及与 IMU, FPGA 的地址是否冲突.
- J16 座子的确切料号: 原理图只写 `BTB_S_50P`, 系统框图写 I-PEX.
- Radiant 2025.2 之后 MIPI IP 的授权划分: 老版手册写明 D-PHY 模块不需要授权, 新版把一部分 IP 划入订阅, MIPI 在免费与订阅两栏里都出现.
- Radiant 在 Fedora 上能否安装.
- BMI088 陀螺部分与 BMI330 的上游驱动.
- 四款 Bosch IMU 的库存与生命周期状态: Bosch 产品页没有标注.
- 合并器件的价格来自代理商页面的搜索摘要, 没有逐页核对.

## 实施顺序

软核 D-PHY 的差分对必须落在特定的高速 I/O bank 上, 这会约束 PCB 的引脚分配. 因此先在 LIFCL-40-EVN 评估板上跑通 bitstream 并确定引脚分配, 再让 design house 按验证过的引脚表画板.

## 来源

- [Radxa Dragon Q8B 产品页](https://docs.radxa.com/en/dragon/q8b)
- [Radxa Dragon Q8B 原理图 V1.30](https://dl2.radxa.com/dragon/q8b/hw/radxa_dragon_q8b_schematic_v1.30.pdf)
- [Sony IMX477 flyer](https://www.sony-semicon.com/files/62/pdf/p-13_IMX477-AACK_Flyer.pdf)
- [Framos FSM-IMX577 规格书](https://www.mouser.com/datasheet/2/1051/FSM_IMX577_Datasheet-3312839.pdf)
- [IMX577-AACK-C 规格摘要 (CSDN 转载)](https://blog.csdn.net/mryyb123/article/details/140735310)
- [Commonlands: Sony IMX577](https://commonlands.com/pages/image-sensors/imx577)
- [NVIDIA 论坛: Native ISP support for IMX577](https://forums.developer.nvidia.com/t/native-isp-support-for-orin-nano-nx-orin-imx577/278878/1)
- [Luxonis: OAK-FFC IMX477 M12](https://shop.luxonis.com/products/oak-ffc-imx477)
- [Lattice: CrossLink-NX 产品页](https://www.latticesemi.com/CrossLinkNX)
- [Lattice: MIPI CSI-2 Virtual Channel Aggregation Reference Design](https://www.latticesemi.com/products/designsoftwareandip/intellectualproperty/referencedesigns/referencedesign04/nto1)
- [Lattice: CrossLink-NX Evaluation Board](https://www.latticesemi.com/Products/DevelopmentBoardsAndKits/CrossLink-NXEvaluationBoard)
- [Lattice Radiant](https://www.latticesemi.com/en/Products/DesignSoftwareAndIP/FPGAandLDS/Radiant)
- [Mouser: LIFCL-17-8UWG72C](https://www.mouser.com/en/ProductDetail/Lattice/LIFCL-17-8UWG72C?qs=W%2FMpXkg%2BdQ4iUy99WZH8Uw%3D%3D)
- [Mouser: LIFCL-40-8MG121I](https://www.mouser.com/ProductDetail/Lattice/LIFCL-40-8MG121I?qs=W/MpXkg%252BdQ4K%252B3wUrH9Omw%3D%3D)
- [Bosch BMI088](https://www.bosch-sensortec.com/en/products/motion-sensors/imus/bmi088)
- [Bosch BMI330](https://www.bosch-sensortec.com/en/products/motion-sensors/imus/bmi330)
- [Bosch BMI323](https://www.bosch-sensortec.com/en/products/motion-sensors/imus/bmi323)
- [Bosch BMI270](https://www.bosch-sensortec.com/en/products/motion-sensors/imus/bmi270)
- [Linux: drivers/iio/accel](https://github.com/torvalds/linux/tree/master/drivers/iio/accel)
- [Linux: drivers/iio/imu](https://github.com/torvalds/linux/tree/master/drivers/iio/imu)
- [Qualcomm: RB5 Platform Software Porting Guide, Module configuration](https://docs.qualcomm.com/bundle/publicresource/topics/80-88500-1/61_Module_configuration_.html)
- [LKML: dt-bindings qcom,x1e80100-camss combo-mode endpoints](https://lkml.iu.edu/hypermail/linux/kernel/2603.3/04958.html)
- [PATCH v18 phy: qcom-mipi-csi2](https://ratatoskr.run/linux-arm-msm/2026/09/17590361/t)
- [OmniVision OV4689 产品简介](https://www.ovt.com/wp-content/uploads/2023/08/OV4689-PB-v1.8-WEB.pdf)
- [Arducam 论坛: CamArray HAT 接自制主机, 时钟 lane 检测不到](https://forum.arducam.com/t/camarray-hat-4x-imx519-on-custom-xilinx-host-mipi-tx-clock-lane-not-detected-what-line-rate-and-clock-mode-does-the-hat-output/11180)
