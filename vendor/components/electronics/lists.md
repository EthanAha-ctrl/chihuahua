| ID | mass_kg | dimensions_m.x | dimensions_m.y | dimensions_m.z | Status | Sources | power_w |
| --- | --- | --- | --- | --- | --- | --- | --- |
| controller | 0.224 | 0.06 | 0.087 | 0.056 | Raspberry Pi 5 + Seeed dual M.2 board with two Hailo-8 + CAN interface stack (ai_board plans C/D), mounted in the head with the boards facing forward: x is the stack thickness (estimate), y and z the 87 x 56 mm board outline; the mass is a sum of distributor-listed part masses; unverified |  | 19 |
| power_distribution | 0.025 | 0.045 | 0.03 | 0.014 | Prototype estimate; unverified |  | — |
| wire_harness | 0.06 |  |  |  | Prototype estimate; unverified |  | — |
| connectors | 0.025 |  |  |  | Prototype estimate; unverified |  | — |
| camera | 0.0028 | 0.00831 | 0.026 | 0.026 | Kurokesu 477C-CSI-M12 (IMX477, M12 mount), values per unit; two units planned; board dimensions and mass from the vendor wiki, lens not included; power is the vendor's "<1 W typical" taken as 1 W; unverified | [product page](https://www.kurokesu.com/item/477C-CSI-M12L), [dimensions](https://wiki.kurokesu.com/books/mipi-csi2-camera-modules/page/dimensions), [overview](https://wiki.kurokesu.com/books/mipi-csi2-camera-modules/page/overview) | 1 |
| microphone_array | 0.005 | 0.025 | 0.025 |  | ST BlueCoin Core System board STEVAL-BCNCS01V1 (from the STEVAL-BCNKT01V1 kit): four MP34DT06J digital MEMS microphones and an STM32F446; circular 25 mm board per the vendor manual, thickness not published; mass is an estimate, the vendor publishes none; power is the on-board 150 mA LDO limit at 5 V input; unverified | [data brief DB3258](https://www.st.com/resource/en/data_brief/steval-bcnkt01v1.pdf), [user manual UM2240](https://www.st.com/resource/en/user_manual/um2240-getting-started-with-the-bluecoin-starter-kit-stmicroelectronics.pdf), [FP-AUD-SMARTMIC1 data brief](https://www.st.com/resource/en/data_brief/fp-aud-smartmic1.pdf) | 0.75 |

`power_w`：工作时的电功率，用于电池定容。"—"表示没有数据。

`dimensions_m` 按部件的安装朝向列出：x、y、z 是它所在安装坐标系里的前、左、上三个方向上的尺寸。

`controller` 一行是 Raspberry Pi 5＋两颗 Hailo-8 的整个叠层，两条待实物验证的路径见 [ai_board list](../ai_board/lists.md)。它装在头部，板面朝前。

- `power_w` 取 19 W：Pi 5 四核持续满载的整板实测 9.7 W（[Jeff Geerling](https://github.com/geerlingguy/sbc-reviews/issues/21)，`stress-ng`；[CNX Software](https://www.cnx-software.com/2023/11/05/raspberry-pi-5-review-raspberry-pi-os-bookworm-benchmarks-power-consumption/) 的 `stress -c 4` 为 8.8 W），加上两颗 Hailo-8 的上限 9.4 W（见 ai_board list）。这是两项相加的估算，取上限以免电池定容偏乐观；整机实测没有找到。CAN 接口板、IMU 与舵机适配板的功耗没有数据，均未计入。
- 质量 224 g 是各部件的相加：Pi 5 46 g、主动散热器 29 g、Seeed 双 M.2 板 55 g、两颗 Hailo-8 M.2 模组各约 7 g、两块 2-CH CAN FD HAT 各 40 g。这些数都出自分销商页面，厂家均未公布质量；Seeed 板的 55 g 是 The Pi Hut 的发货重量，含包装，是上限；Hailo-8 模组的 7 g 取自同系列 Hailo-8L 2280 模组的分销商数字，Hailo-8 本身的质量没有查到。
- 板面 87 × 56 mm：Seeed 双 M.2 板为 87 × 55 mm（分销商页面），Pi 5 为 85 × 56 mm（[产品简介](https://datasheets.raspberrypi.com/rpi5/raspberry-pi-5-product-brief.pdf)的图纸），取两者的外包。
- 叠层厚度 60 mm 是估算：Seeed 板 10 mm，其上是 Pi 5 与两层 CAN 板，没有厂家给出的叠装总高。

两条路径的叠层组成不同（方案 C 以 pi3hat 取代两块 CAN FD HAT），这一行在实物选定后须按实测重填。IMU 与舵机适配板未计入。


`camera` 一行是 [Kurokesu 477C-CSI-M12](https://www.kurokesu.com/item/477C-CSI-M12L) 的单颗数值，整机计划装两颗，候选对比见 [camera selection](camera_selection.md)。板尺寸 26 × 26 × 8.31 mm 与质量约 2.8 g 取自厂家 wiki；8.31 mm 是否含 M12 镜头座，厂家没有说明。镜头的质量与包络未计入。`power_w` 取 1 W，是厂家「<1 W typical」的上限。两颗相机在机体描述里是 `build.electronics.camera_left` 与 `camera_right` 两个实例，都以 `item` 指向这一行，装在头部、控制板包络的前表面，间距 60 mm；它们进入质量模型、干涉检查与电池定容。表中的尺寸按安装朝向列出，x 的 8.31 mm 是光轴方向。


`microphone_array` 一行是 ST BlueCoin 套件 STEVAL-BCNKT01V1 中的核心板 STEVAL-BCNCS01V1，用作全向麦克风阵列，输出人声所在的东南西北四个象限之一。数值只含核心板，不含套件里的 CoinStation、Cradle 与 130 mAh 电池。

- 板上有 4 颗 MP34DT06J 数字 MEMS 麦克风（64 dB SNR）与 STM32F446；4 颗麦克风由同一个 2.048 MHz PDM 时钟驱动。ST 的 FP-AUD-SMARTMIC1 功能包含 AcousticSL 库，用 2 或 4 路麦克风信号估计声源到达方向，并给出了 BlueCoin 上的示例实现。
- 板上另有 LSM6DSM、LSM303AGR 与 LPS22HB。本机的 IMU 不复用它们。
- 外形：用户手册称核心板为直径 25 mm 的圆形板，大部分元件在底面。厚度厂家没有给出，`dimensions_m.z` 留空；ST 称提供 3D CAD 文件，尚未取得。表中按板面朝上列出，x、y 为板面直径；安装朝向确定后须按实际朝向重填。
- 质量 5 g 是估算：直径 25 mm、厚 1.6 mm 的 FR-4 圆板约 1.5 g，加上元件与连接器后取 5 g 作为上限。厂家没有公布核心板质量；分销商页面的数字是整套套件的发货重量（Kynix 约 23 g，Farnell 约 104 g，Mouser 与 Ersa 约 181 g），彼此不一致，均未采用。
- `power_w` 取 0.75 W：核心板由 STBC03J 的 3.0 V LDO 供电，上限 150 mA，输入 VIN 为 4.5–5.5 V，按 5 V × 150 mA 计。这是上限，实际工作电流厂家没有给出。
- 接口：核心板自身没有 USB 插座，USB OTG、UART、SPI、I2S、SAI、I2C、CAN 等信号经板对板连接器引出；套件中的 Cradle 与 CoinStation 各带一个 USB 插座。接到 Raspberry Pi 5 所用的载板与链路尚未确定。烧录固件需要外接 SWD 调试器，套件不含。
- 它在机体描述里是 `build.electronics.microphone_array` 一个实例，装在头顶、板面朝上，位于控制板包络上表面的中心：控制板中心高 0.088 m、包络高 0.056 m，上表面在 0.116 m；实例中心取 0.119 m，其中 3 mm 是按核心板总高约 6 mm 估算的半高，厚度取得后须重填。它进入质量模型与电池定容；`dimensions_m.z` 留空，因此没有外形包络，不参与干涉检查。
