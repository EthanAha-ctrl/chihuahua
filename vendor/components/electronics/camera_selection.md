# 相机模组选型

调研日期: 2026-12-09. 

选定一块自研的立体相机板: 板上两颗 Sony IMX577, 一颗 Lattice CrossLink LIF-MD6000 FPGA, 一颗 Bosch IMU (型号待定). FPGA 把两路 CSI-2 以 virtual channel 聚合为一路 4-lane, 接 Radxa Dragon Q8B 的 50-pin 板对板座 J16.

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

| 项             | 决定                                                                                                                                                                       |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 主机            | Radxa Dragon Q8B, 不改板                                                                                                                                                    |
| Sensor        | 两颗 Sony IMX577<br>1/2.3 英寸, 4056 × 3040, 像元 1.55 µm;                                                                                                                     |
| 读出规格          | 每颗 1520 × 1520, RAW10, 60 fps, 取自 2×2 binning 后的中心方形窗口                                                                                                                   |
| 每路带宽          | 有效载荷 1.39 Gbps, 含blanking约 1.6 Gbps (blanking按 15% 估)<br>1520 × 1520 × 10 × 60                                                                                           |
| Sensor 到 FPGA | 每颗 4-lane, 每 lane 约 0.4 Gbps<br>2:1 Bridge IP 的 RX 线速率上限为每 lane 750 Mb/s, 且 TX 的 lane 数恒等于 RX; 2-lane 时每 lane 约 0.8 Gbps, 超出上限<br>IMX577 单 lane 上限 2.1 Gbps, D-PHY 1.2 (datasheet 第 1 页) |
| 合并器件 | Lattice CrossLink LIF-MD6000, 放在相机板上<br>两组硬核 4-lane D-PHY, 每 lane 1.5 Gbps; 可编程 I/O 上另有 D-PHY RX, 每 lane 1.2 Gbps |
| 合并方式 | virtual channel 聚合: 两路各带一个 VC ID<br>用 Lattice 的 2:1 MIPI CSI-2 Bridge IP 的 Virtual Channel Interleave 模式 |
| FPGA 到主机      | 一路 4-lane; 有效载荷 2.77 Gbps, 含blanking约 3.2 Gbps, 每 lane 约 0.8 Gbps                                                                                                        |
| 同步            | ==两颗 sensor 共用一颗晶振作 INCK, XVS 与 XHS 互连 // 还不确定==                                                                                                                         |
| IMU           | Bosch, 板载, 与相机刚性固连; 型号在 BMI088, BMI330, BMI323, BMI270 四款中按库存确定                                                                                                          |
| 镜头座           | 两个 M12 座                                                                                                                                                                 |
| 基线            | 由本仓库的几何优化给出                                                                                                                                                              |
| 控制总线          | 两颗 sensor, FPGA 与 IMU 都挂在 CCI_I2C5 上; 两颗 sensor 的地址用 IMX577 的 `SLASEL` 脚 (A8) 错开: 一颗接低或悬空, 7 位地址 0x1A; 一颗接高, 0x10<br><br>J16 只有一组 I²C; 依据 IMX577-AACK-C datasheet 第 17 页 |
| 供电            | 板上由 3.3 V 生成 sensor 的 2.8 V, 1.8 V, 1.05 V 与 FPGA 的核电压<br><br>J16 只供 3.3 V                                                                                               |
| Bitstream | 基于 Lattice 的 2:1 MIPI CSI-2 Bridge IP, 用 Lattice Diamond |

## Merger Chip

选用 Lattice CrossLink LIF-MD6000. Lattice 为它提供双目专用的 2:1 MIPI CSI-2 Bridge IP (FPGA-IPUG-02002), 自带 Virtual Channel Interleave 模式. 2026-12-09 选的 CrossLink-NX (LIFCL-40, LIFCL-17) 作废: 它的每 lane 2.5 Gbps 在这里用不上.

| 项 | LIF-MD6000 | 出处 |
| --- | --- | --- |
| 逻辑规模 | 5936 LUT; EBR 20 块, 共 180 kbit | FPGA-DS-02007 v2.2 |
| 硬核 D-PHY | 两组 4-lane, 每组 6 Gbps, 即每 lane 1.5 Gbps | 同上 |
| 可编程 I/O 上的 D-PHY RX | 每 lane 最高 1.2 Gbps | 同上 |
| 配置 | 片内 NVCM (一次性烧写), 或外挂 SPI flash, 或由主机经 I²C, SPI 加载 | 同上 |
| IP 的输出 | 每 lane 最高 1.5 Gbps; D-PHY 1.1, CSI-2 1.1 | FPGA-IPUG-02002 v1.4 |
| IP 的 lane 数 | 每路 RX 为 1, 2 或 4; TX 的 lane 数恒等于 RX | 同上 |
| IP 的 RX 线速率 | 80–750 Mb/s, 恒为 TX 的一半 | 同上 |
| IP 的 VC ID | 每路 0–3 | 同上 |
| IP 的资源占用 | VC 模式, 4-lane, 目标器件 LIF-MD6000-6MG81I: 4373 LUT, 16 块 EBR, 2475 个寄存器 | 同上 |
| 开发工具 | Lattice Diamond 3.8 及以上 | 同上 |

| 封装 | 尺寸 | 球间距 | 用户 I/O | 状态 |
| --- | --- | --- | --- | --- |
| 81 csfBGA | 4.5 × 4.5 mm | 0.5 mm | 37 | 首选; IP 资源表的目标封装 |
| 64 ucfBGA | 3.5 × 3.5 mm | 0.4 mm | 29 | I/O 够不够接一路 4-lane RX 没有核实 |
| 80 ctfBGA | 6.5 × 6.5 mm | 0.65 mm | 37 | 备选, 间距大 |
| 80 ckfBGA | 7.0 × 7.0 mm | 0.65 mm | 37 | 备选, 间距大 |

36 WLCSP 只有一组硬核 D-PHY, 不在候选之内.

本设计有两路进, 一路出共三路 D-PHY, 器件只有两组硬核. 输出走硬核; 两路输入中一路走硬核, 另一路走可编程 I/O 上的 D-PHY RX.

每颗 sensor 走 4-lane 的原因: IP 的 TX lane 数恒等于 RX, RX 线速率上限是每 lane 750 Mb/s. 各 2-lane 时每 lane 约 0.8 Gbps (blanking 按 15% 估), 超出上限; 各 4-lane 时每 lane 约 0.4 Gbps, 输出 4-lane 每 lane 约 0.8 Gbps, 都在范围内. 板上的差分对因此是两组 4 对数据加 1 对时钟进, 一组 4 对数据加 1 对时钟出.

两颗 sensor 的线速率必须相同, 输出的时钟取自输入. 两颗 sensor 共用晶振因此是必需的.

资源余量: LUT 占 5936 中的 4373, EBR 占 20 块中的 16 块. 行缓冲的深度默认 2048, 可降到 512 (一行 1900 字节, 4-lane 下是 475 个字), 以腾出 EBR.

==开发阶段板上还要一颗 SPI flash 存 bitstream==: 片内 NVCM 只能烧一次. 定型后可烧进 NVCM, 省掉 flash. 烧 NVCM 时 VCCAUX 必须是 2.5 V.

## IMU

候选限定为 Bosch, 共四款, 由 design house 查询库存后确定型号:

| 型号 | Bosch 的定位 | 封装 | 陀螺噪声密度 | 加速度计噪声密度 | ODR | 中断脚 | 接口 | 上游内核驱动 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BMI088 | 无人机与机器人 | 3 × 4.5 × 0.95 mm | 0.014 °/s/√Hz | 175 µg/√Hz | 12.5 Hz–2 kHz | 4 | SPI, I²C | 加速度计有 `bmi088-accel`, I²C 与 SPI 两种; 陀螺部分没有查到 |
| BMI330 | 通用低功耗; 农业, 工业, 机器人; 最高 105 °C | 2.5 × 3.0 × 0.83 mm | 0.007 °/s/√Hz | 180 µg/√Hz | 12.5 Hz–6.4 kHz | 2 | I³C, I²C, SPI | 没有查到 |
| BMI323 | 通用; 手机, 可穿戴, 游戏 | 2.5 × 3.0 × 0.83 mm | 0.007 °/s/√Hz | 180 µg/√Hz | 至 6.4 kHz | 2 | I³C, I²C, SPI | `drivers/iio/imu/bmi323` |
| BMI270 | 可穿戴与耳戴 | 2.5 × 3.0 × 0.8 mm | 0.007 °/s/√Hz | 160 µg/√Hz | 加速度计至 1.6 kHz, 陀螺至 6.4 kHz | 2 | SPI, I²C | `drivers/iio/imu/bmi270` |

四款的 VDDIO 范围都覆盖 1.8 V, 与 J16 上 1.8 V 的 I²C 直接相容. BMI088 是其中唯一由 Bosch 明确定位于无人机与机器人的型号, 加速度计与陀螺各有两个中断脚, 陀螺噪声密度为另外三款的两倍. BMI330, BMI323, BMI270 的封装尺寸相近, 引脚是否兼容没有核对; BMI088 的封装与它们不同, 型号要在画板前确定.

四款的产品页都没有列出外部同步输入脚. 相机与 IMU 的时间对齐因此要靠把 sensor 的 XVS 或 strobe 与 IMU 的 data-ready 引到同一个时间戳源上. J16 没有多余的 GPIO, 这两个信号若要进主机, 需要另走 Q8B 的 40-pin 排针.

IMU 走 CCI_I2C5 时采样率受这组 I²C 的速率限制; 要更高的采样率须另从 40-pin 排针引 SPI. 接口取哪一种还没有定.

## 没有核实的

- 2:1 Bridge IP 的授权: 手册写明不申请 IP license 时生成的 bitstream 带约四小时的硬件评估超时; Lattice 产品页写该 IP 免费提供, 但是免费申请到的 license 是否解除这个超时就不知道了.
- Diamond 的免费授权是否覆盖 LIF-MD6000, 以及 Diamond 在 Fedora 上能否安装.
- LIF-MD6000 的价格, 库存与评估板.
- 输出端的时钟模式 (连续或非连续) 与线速率要与 SC8280XP 的 CSIPHY 接收端对上. Arducam 论坛有 CamArray 接自制主机时检测不到时钟 lane 的案例, bitstream 里应做成可配置.
- J16 座子的确切料号: 原理图只写 `BTB_S_50P`, 系统框图写 I-PEX.

## 实施顺序

可编程 I/O 上的 D-PHY RX 必须落在特定的 I/O bank 上, 这会约束 PCB 的引脚分配. 因此先在 Diamond 里生成 2:1 Bridge IP 并跑通布局布线, 确定引脚分配, 再让 design house 按这份引脚表画板.

## 来源

- [Radxa Dragon Q8B 产品页](https://docs.radxa.com/en/dragon/q8b)
- [Radxa Dragon Q8B 原理图 V1.30](https://dl2.radxa.com/dragon/q8b/hw/radxa_dragon_q8b_schematic_v1.30.pdf)
- [Framos FSM-IMX577 规格书](https://www.mouser.com/datasheet/2/1051/FSM_IMX577_Datasheet-3312839.pdf)
- [IMX577-AACK-C 规格摘要 (CSDN 转载)](https://blog.csdn.net/mryyb123/article/details/140735310)
- [Commonlands: Sony IMX577](https://commonlands.com/pages/image-sensors/imx577)
- [NVIDIA 论坛: Native ISP support for IMX577](https://forums.developer.nvidia.com/t/native-isp-support-for-orin-nano-nx-orin-imx577/278878/1)
- [Luxonis: OAK-FFC IMX477 M12](https://shop.luxonis.com/products/oak-ffc-imx477)
- [Lattice: CrossLink 产品页](https://www.latticesemi.com/Products/FPGAandCPLD/CrossLink)
- [Lattice: CrossLink Family Data Sheet, FPGA-DS-02007 v2.2](https://www.latticesemi.com/view_document?document_id=51662)
- [Lattice: 2:1 MIPI CSI-2 Bridge Soft IP User Guide, FPGA-IPUG-02002 v1.4](https://www.latticesemi.com/api/document/download?id=51674)
- [Lattice: 2 Input to 1 Output MIPI CSI-2 Camera Aggregator Bridge](https://www.latticesemi.com/en/Products/DesignSoftwareAndIP/IntellectualProperty/IPCore/IPCores04/2Inputto1OutputMIPICSI2CameraAggregatorBridge)
- [Bosch BMI088](https://www.bosch-sensortec.com/en/products/motion-sensors/imus/bmi088)
- [Bosch BMI330](https://www.bosch-sensortec.com/en/products/motion-sensors/imus/bmi330)
- [Bosch BMI323](https://www.bosch-sensortec.com/en/products/motion-sensors/imus/bmi323)
- [Bosch BMI270](https://www.bosch-sensortec.com/en/products/motion-sensors/imus/bmi270)
- [Sony IMX577-AACK-C datasheet (Sunnywale 转存)](https://www.sunnywale.com/uploadfile/2023/0607/IMX577-AACK-C(Awin).pdf)
- [Raspberry Pi HQ Camera 原理图](https://datasheets.raspberrypi.com/hq-camera/hq-camera-schematics.pdf)
- [Qualcomm: RB5 Platform Software Porting Guide, Module configuration](https://docs.qualcomm.com/bundle/publicresource/topics/80-88500-1/61_Module_configuration_.html)
- [LKML: dt-bindings qcom,x1e80100-camss combo-mode endpoints](https://lkml.iu.edu/hypermail/linux/kernel/2603.3/04958.html)
- [PATCH v18 phy: qcom-mipi-csi2](https://ratatoskr.run/linux-arm-msm/2026/09/17590361/t)
- [Arducam 论坛: CamArray HAT 接自制主机, 时钟 lane 检测不到](https://forum.arducam.com/t/camarray-hat-4x-imx519-on-custom-xilinx-host-mipi-tx-clock-lane-not-detected-what-line-rate-and-clock-mode-does-the-hat-output/11180)
