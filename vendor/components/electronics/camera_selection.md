# 相机模组选型

调研日期: 2026-12-02. 文中数字均取自厂家文档、经销商页面与社区报告, 未做实机验证.

选定 [Kurokesu 477C-CSI-M12](https://www.kurokesu.com/item/477C-CSI-M12L), 两颗, 各接 Raspberry Pi 5 的一个 CSI 口; 它在 [electronics list](lists.md) 中的条目是 `camera`.

筛选条件: IMX477, 能直接接到 Pi 5 的 CSI 接口, M12 镜头座, PCB 尽量小.

## 候选列表

| 型号 | 板面 | 板上 CSI 接口 | M12 | XVS 同步 | 备注 |
| --- | --- | --- | --- | --- | --- |
| [Arducam B0262](https://www.welectron.com/mediafiles/productimg/arducam/Amazon/B0262_Manual.pdf)（Mini HQ） | 25 × 24 mm | 22-pin，2-lane | 是，带 3.9 mm 镜头 | Arducam 官方答复：不支持 | 板面最小；附 15–22 pin 与 22-pin 排线 |
| [Arducam B0452](https://docs.arducam.com/Raspberry-Pi-Camera/Native-camera/12MP-IMX477/) | Arducam 目录标为 Mini Size，具体数值没有查到 | 22-pin | 是 | 没有查到 | 只在 Arducam 目录表里出现，没有找到单独的规格页 |
| [Waveshare IMX477-160](https://www.waveshare.com/imx477-160-12.3mp-camera.htm) | 25 × 24 mm（RobotShop）或 26 × 25 mm（Waveshare 选型表），两处不一致 | 没有查到针数；经销商称 Pi 5 需另配排线 | 是，带 160° 镜头 | 没有查到 | 自带的就是广角镜头 |
| [Kurokesu 477C-CSI-M12](https://www.kurokesu.com/item/477C-CSI-M12L) | 26 × 26 × 8.31 mm，约 2.8 g | 22-pin，4-lane | 是，M12 座高 9.5 mm，厂家注明用于广角与鱼眼 | 有：独立 5-pin AUX 接口引出 XVS 与 XSTROBE | €152.46 含税（M12L 配置的页面价）；立陶宛产 |
| [Raspberry Pi HQ Camera M12 版](https://www.raspberrypi.com/documentation/accessories/camera.html) | 38 × 38 × 18.4 mm，30.4 g | 15-pin，需 Standard-Mini 排线接 Pi 5 | 是，后焦可调 2.6–11.8 mm | 有：官方文档的 sync-source / sync-sink | 最大最重；Pi Hut 称 2026 年 1 月起随附 22-pin 排线 |

五款都使用内核自带的 `imx477` overlay.

## 没有核实的

- Waveshare 的产品页与 wiki 被验证页拦截, 表中该行的数字来自搜索摘要与经销商页面.
- Arducam B0262 的 XVS: Arducam 支持人员在论坛答复不支持; 同帖有用户转述 Luxonis 称支持, Arducam 回应以官方答复为准.
- Pi 5 两个 CSI 口的 lane 数: Kurokesu 的 wiki 写 CAM1 为 4-lane, CAM0 为 2-lane; 这一点没有在 Raspberry Pi 官方文档中核对到.
- XVS 同步在 Pi 5 上的可靠性: 搜索摘要里有一条 Raspberry Pi 论坛的用户反馈称不太可靠, 该帖被验证页拦截, 原文没有读到.
- XVS 同步能否做到行级对齐, 文档没有说明.

## 来源

- [Arducam 12MP IMX477 文档与产品目录](https://docs.arducam.com/Raspberry-Pi-Camera/Native-camera/12MP-IMX477/)
- [Arducam B0262 手册](https://www.welectron.com/mediafiles/productimg/arducam/Amazon/B0262_Manual.pdf)
- [Arducam 论坛: XVS of Arducam 12MP IMX477 MINI](https://forum.arducam.com/t/xvs-of-arducam-12mp-imx477-mini/5693)
- [Kurokesu 477C-CSI-M12L 产品页](https://www.kurokesu.com/item/477C-CSI-M12L)
- [Kurokesu wiki: 477x-CSI 引脚与 AUX 接口](https://wiki.kurokesu.com/books/mipi-csi2-camera-modules/page/477x-csi)
- [Kurokesu wiki: 板尺寸与质量](https://wiki.kurokesu.com/books/mipi-csi2-camera-modules/page/dimensions)
- [Kurokesu wiki: Pi 5 配置](https://wiki.kurokesu.com/books/raspberry-pi-and-imx283-and-imx477-csi-2-cameras-how-to/page/raspberry-pi5-and-cm5-bookworm)
- [Raspberry Pi 文档: Camera Module hardware](https://www.raspberrypi.com/documentation/accessories/camera.html)
- [Raspberry Pi 文档: Camera software](https://www.raspberrypi.com/documentation/computers/camera_software.html)
- [The Pi Hut: Raspberry Pi HQ Camera M12 Mount](https://thepihut.com/products/raspberry-pi-m12-mount-high-quality-camera-module)
- [Waveshare IMX477-160 12.3MP Camera](https://www.waveshare.com/imx477-160-12.3mp-camera.htm)
- [RobotShop: Waveshare IMX477-160](https://www.robotshop.com/products/waveshare-imx477-160-123mp-camera-160-fov-applicable-for-raspberry-pi-jetson-nano?variant=51838261297516)
- [Raspberry Pi 论坛: Synchronization of two HQ cameras on RPi 5](https://forums.raspberrypi.com/viewtopic.php?t=374248)
