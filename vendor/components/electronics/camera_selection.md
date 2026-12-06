# 相机模组选型

调研日期: 2026-12-02 至 2026-12-06. 文中数字均取自厂家文档、经销商页面与社区报告, 未做实机验证.

选定 [Kurokesu 477C-CSI-M12](https://www.kurokesu.com/item/477C-CSI-M12L), 两颗, 经一块自研的合并板接到 Radxa Dragon Q8B 的 50 针板对板接口; 它在 [electronics list](lists.md) 中的条目是 `camera`.

筛选条件: IMX477, 22 针 MIPI CSI-2 接口, M12 镜头座, PCB 尽量小.

## 候选列表

| 型号 | 板面 | 板上 CSI 接口 | M12 | XVS 同步 | 备注 |
| --- | --- | --- | --- | --- | --- |
| [Arducam B0262](https://www.welectron.com/mediafiles/productimg/arducam/Amazon/B0262_Manual.pdf)（Mini HQ） | 25 × 24 mm | 22-pin，2-lane | 是，带 3.9 mm 镜头 | Arducam 官方答复：不支持 | 板面最小；附 15–22 pin 与 22-pin 排线 |
| [Arducam B0452](https://docs.arducam.com/Raspberry-Pi-Camera/Native-camera/12MP-IMX477/) | Arducam 目录标为 Mini Size，具体数值没有查到 | 22-pin | 是 | 没有查到 | 只在 Arducam 目录表里出现，没有找到单独的规格页 |
| [Waveshare IMX477-160](https://www.waveshare.com/imx477-160-12.3mp-camera.htm) | 25 × 24 mm（RobotShop）或 26 × 25 mm（Waveshare 选型表），两处不一致 | 没有查到针数 | 是，带 160° 镜头 | 没有查到 | 自带的就是广角镜头 |
| [Kurokesu 477C-CSI-M12](https://www.kurokesu.com/item/477C-CSI-M12L) | 26 × 26 × 8.31 mm，约 2.8 g | 22-pin，4-lane | 是，M12 座高 9.5 mm，厂家注明用于广角与鱼眼 | 有：独立 5-pin AUX 接口引出 XVS 与 XSTROBE | €152.46 含税（M12L 配置的页面价）；立陶宛产 |
| [Raspberry Pi HQ Camera M12 版](https://www.raspberrypi.com/documentation/accessories/camera.html) | 38 × 38 × 18.4 mm，30.4 g | 15-pin | 是，后焦可调 2.6–11.8 mm | 有：官方文档的 sync-source / sync-sink | 最大最重；Pi Hut 称 2026 年 1 月起随附 22-pin 排线 |

五款的传感器驱动都是 Raspberry Pi 下游内核的 `imx477`; 主线内核与 Radxa 的 Q8B 内核没有这个驱动, 须移植.

## 接入 Q8B

Q8B 的相机接口只在 50 针板对板接口 (原理图位号 J16) 上引出:

| 资源 | 数量 |
| --- | --- |
| MIPI CSI-2 | 1 路 (SoC 的 CSIPHY3), 1 对时钟加 4 对数据 |
| 相机 I²C (CCI) | 1 条, GPIO 12／13, 1.8 V 上拉 |
| 主时钟 MCLK | 1 个, GPIO 17 |
| 复位 | 1 个, GPIO 15, 同时是 SoC 的启动配置脚 |
| 电源 | 仅 3.3 V |

两颗相机因此经一块合并板接入: 合并板接收两路 CSI-2, 合成一路 4 lane 输出, 并在板上完成 I²C 电平转换与复位脚隔离. 两颗相机之间的同步用模组 AUX 接口上的 XVS.

主机侧的软件通路: 主线内核自 v6.10 起支持 8cx Gen 3 的采集驱动 (camss), 只做原始 Bayer 采集, 没有硬件 ISP; 去马赛克与自动曝光由 libcamera 的软件 ISP 完成, 其 GPU 去马赛克自 0.7.0 起提供. Radxa 的 Q8B 设备树没有相机节点, 须自写 overlay; ThinkPad X13s 的 ov5675 节点用的是同一组相机 I²C, 主时钟与复位引脚, 可作模板.

合并板完成之前, 用两颗 USB 3 输出 Bayer raw 的成品相机做 bringup.

## 没有核实的

- Waveshare 的产品页与 wiki 被验证页拦截, 表中该行的数字来自搜索摘要与经销商页面.
- Arducam B0262 的 XVS: Arducam 支持人员在论坛答复不支持; 同帖有用户转述 Luxonis 称支持, Arducam 回应以官方答复为准.
- 50 针接口的料号: 原理图没有给出; 3D 模型里的封装为 50 脚, 0.4 mm 间距, 外形 12.5 × 3.4 mm, 与 Hirose DF40C-50DS-0.4V (12.6 × 3.38 mm) 吻合, 但原理图框图称其为 I-PEX 连接器, 两者没有对上.
- CSIPHY3 的 4 lane 在 8cx Gen 3 上有没有人实测过, 没有查到.
- 合并板的输出方式 (左右拼接, 或两路各带一个 CSI-2 虚拟通道号) 没有定; 采集驱动对虚拟通道的支持情况没有查.
- XVS 主从两颗需写入不同的寄存器, 合并板须能对两路分别转发 I²C.
- XVS 同步能否做到行级对齐, 文档没有说明.

## 来源

- [Arducam 12MP IMX477 文档与产品目录](https://docs.arducam.com/Raspberry-Pi-Camera/Native-camera/12MP-IMX477/)
- [Arducam B0262 手册](https://www.welectron.com/mediafiles/productimg/arducam/Amazon/B0262_Manual.pdf)
- [Arducam 论坛: XVS of Arducam 12MP IMX477 MINI](https://forum.arducam.com/t/xvs-of-arducam-12mp-imx477-mini/5693)
- [Kurokesu 477C-CSI-M12L 产品页](https://www.kurokesu.com/item/477C-CSI-M12L)
- [Kurokesu wiki: 477x-CSI 引脚与 AUX 接口](https://wiki.kurokesu.com/books/mipi-csi2-camera-modules/page/477x-csi)
- [Kurokesu wiki: 板尺寸与质量](https://wiki.kurokesu.com/books/mipi-csi2-camera-modules/page/dimensions)
- [Raspberry Pi 文档: Camera Module hardware](https://www.raspberrypi.com/documentation/accessories/camera.html)
- [Raspberry Pi 文档: Camera software](https://www.raspberrypi.com/documentation/computers/camera_software.html)
- [The Pi Hut: Raspberry Pi HQ Camera M12 Mount](https://thepihut.com/products/raspberry-pi-m12-mount-high-quality-camera-module)
- [Waveshare IMX477-160 12.3MP Camera](https://www.waveshare.com/imx477-160-12.3mp-camera.htm)
- [RobotShop: Waveshare IMX477-160](https://www.robotshop.com/products/waveshare-imx477-160-123mp-camera-160-fov-applicable-for-raspberry-pi-jetson-nano?variant=51838261297516)
- [Radxa Dragon Q8B 原理图 V1.30 与 3D 模型](https://dl.radxa.com/dragon/q8b/hw/)
- [Linux 内核: ThinkPad X13s 设备树](https://github.com/torvalds/linux/blob/master/arch/arm64/boot/dts/qcom/sc8280xp-lenovo-thinkpad-x13s.dts)
- [Linux 内核文档: Qualcomm camss](https://docs.kernel.org/admin-guide/media/qcom_camss.html)
- [libcamera 运行时配置 (软件 ISP)](https://gitlab.freedesktop.org/camera/libcamera/-/raw/master/Documentation/runtime_configuration.rst)
- [Raspberry Pi 下游内核: imx477.c](https://github.com/raspberrypi/linux/blob/rpi-6.12.y/drivers/media/i2c/imx477.c)
