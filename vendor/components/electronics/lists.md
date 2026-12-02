| ID | mass_kg | dimensions_m.x | dimensions_m.y | dimensions_m.z | Status | Sources | power_w |
| --- | --- | --- | --- | --- | --- | --- | --- |
| controller | 0.200 | 0.06 | 0.087 | 0.056 | Raspberry Pi 5 + Hailo-10H + CAN interface stack (ai_board plans C/D): board 85 x 56 mm from the vendor drawing; the 50 mm stack height is an estimate; the mass is a sum of distributor-listed part masses; unverified |  | 19 |
| power_distribution | 0.025 | 0.045 | 0.03 | 0.014 | Prototype estimate; unverified |  | — |
| wire_harness | 0.06 |  |  |  | Prototype estimate; unverified |  | — |
| connectors | 0.025 |  |  |  | Prototype estimate; unverified |  | — |
| camera | 0.0028 | 0.00831 | 0.026 | 0.026 | Kurokesu 477C-CSI-M12 (IMX477, M12 mount), values per unit; two units planned; board dimensions and mass from the vendor wiki, lens not included; power is the vendor's "<1 W typical" taken as 1 W; unverified | [product page](https://www.kurokesu.com/item/477C-CSI-M12L), [dimensions](https://wiki.kurokesu.com/books/mipi-csi2-camera-modules/page/dimensions), [overview](https://wiki.kurokesu.com/books/mipi-csi2-camera-modules/page/overview) | 1 |

`power_w`：工作时的电功率，用于电池定容。"—"表示没有数据。

`controller` 一行的主机方案已由 Radxa Dragon Q8B 改为 Raspberry Pi 5＋Hailo-10H，两条待实物验证的路径见 [ai_board list](../ai_board/lists.md)。`power_w` 取 12 W：Pi 5 四核持续满载的整板实测为 8.8 W（[CNX Software](https://www.cnx-software.com/2023/11/05/raspberry-pi-5-review-raspberry-pi-os-bookworm-benchmarks-power-consumption/)，`stress -c 4`）至 9.7 W（[Jeff Geerling](https://github.com/geerlingguy/sbc-reviews/issues/21)，`stress-ng`），加上 Hailo-10H 典型负载 2.5 W（[Hailo 数据手册](https://hailo.ai/hailo-files/hailo-10h-m-2-key-m-et-datasheet-en/)）。这是两项相加的估算；四核满载与 Hailo 推理同时进行的整机实测没有找到。Hailo-10H 的峰值为 8.25 W，CAN 接口板、IMU 与舵机适配板的功耗没有数据，均未计入。

同一行的 `mass_kg` 与 `dimensions_m` 按同一配置取：

- 质量 174 g 是各部件的相加：Pi 5 46 g、主动散热器 29 g、AI HAT+ 2 19 g、两块 2-CH CAN FD HAT 各 40 g。五个数都出自分销商页面，是净重还是含包装没有说明，厂家均未公布质量。
- 板面 85 × 56 mm 取自 [Raspberry Pi 5 产品简介](https://datasheets.raspberrypi.com/rpi5/raspberry-pi-5-product-brief.pdf) 的图纸；各 HAT 的板面相同或更小。
- 高度 50 mm 是三层叠装的估算，没有厂家数字。

两条路径的叠层组成不同（方案 C 以 pi3hat 取代 CAN FD HAT，改用 M.2 模组时不装 AI HAT+ 2），这一行在实物选定后须按实测重填。IMU 与舵机适配板未计入。

`camera` 一行是 [Kurokesu 477C-CSI-M12](https://www.kurokesu.com/item/477C-CSI-M12L) 的单颗数值，整机计划装两颗，候选对比见 [camera selection](camera_selection.md)。板尺寸 26 × 26 × 8.31 mm 与质量约 2.8 g 取自厂家 wiki；8.31 mm 是否含 M12 镜头座，厂家没有说明。镜头的质量与包络未计入。`power_w` 取 1 W，是厂家「<1 W typical」的上限。这一行尚未写入机体描述的 `build.electronics`，因此还不进入质量模型与电池定容；两颗相机各自安装时需要各占一个 ID。
