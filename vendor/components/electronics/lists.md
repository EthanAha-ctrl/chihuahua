| ID | mass_kg | dimensions_m.x | dimensions_m.y | dimensions_m.z | Status | Sources | power_w |
| --- | --- | --- | --- | --- | --- | --- | --- |
| controller | 0.224 | 0.06 | 0.087 | 0.056 | Radxa Dragon Q8B with two Hailo-8 in its M.2 slots + CAN interface stack (ai_board plans C/D), mounted in the head with the boards facing forward: x is the stack thickness, y and z the board outline; mass, envelope and power are prototype estimates to be refilled from the actual stack; unverified |  | 19 |
| power_distribution | 0.025 | 0.045 | 0.03 | 0.014 | Prototype estimate; unverified |  | — |
| wire_harness | 0.06 |  |  |  | Prototype estimate; unverified |  | — |
| connectors | 0.025 |  |  |  | Prototype estimate; unverified |  | — |
| camera | 0.0028 | 0.00831 | 0.026 | 0.026 | One sensor head (Sony IMX577, M12 mount) of the custom stereo camera board, values per head; the board carries two heads, a Lattice CrossLink LIF-MD6000 FPGA and a Bosch IMU (model not fixed); mass, envelope and power are placeholders carried over from a 26 × 26 mm module of the same sensor format, to be refilled from the board design; lens not included; unverified | [camera selection](camera_selection.md) | 1 |
| microphone_array | 0.005 | 0.025 | 0.025 |  | ST BlueCoin Core System board STEVAL-BCNCS01V1 (from the STEVAL-BCNKT01V1 kit): four MP34DT06J digital MEMS microphones and an STM32F446; circular 25 mm board per the vendor manual, thickness not published; mass is an estimate, the vendor publishes none; power is the on-board 150 mA LDO limit at 5 V input; unverified | [data brief DB3258](https://www.st.com/resource/en/data_brief/steval-bcnkt01v1.pdf), [user manual UM2240](https://www.st.com/resource/en/user_manual/um2240-getting-started-with-the-bluecoin-starter-kit-stmicroelectronics.pdf), [FP-AUD-SMARTMIC1 data brief](https://www.st.com/resource/en/data_brief/fp-aud-smartmic1.pdf) | 0.75 |

`power_w`：工作时的电功率，用于电池定容。"—"表示没有数据。

`dimensions_m` 按部件的安装朝向列出：x、y、z 是它所在安装坐标系里的前、左、上三个方向上的尺寸。

`controller` 一行是 Radxa Dragon Q8B＋两颗 Hailo-8＋CAN 接口板的整个叠层，两条待实物验证的路径见 [ai_board list](../ai_board/lists.md)。它装在头部，板面朝前。

- `power_w` 取 19 W，是原型估算。两颗 Hailo-8 的上限为 9.4 W（见 ai_board list）；Q8B 整板的功耗、以及整个叠层同时工作的实测都没有数据。CAN 接口板、IMU 与舵机适配板的功耗未计入。
- 质量 224 g 是原型估算；Q8B、散热器与 Hailo-8 模组的实际质量没有查。
- 包络 60 × 87 × 56 mm 是原型估算。Q8B 的板面为 100 × 75 mm，大于表中的 87 × 56 mm；叠层厚度没有厂家数据。

这一行的三项数值在实物到手后须按实测重填。IMU 与舵机适配板未计入。


`camera` 一行是自研立体相机板上的一个 sensor 头（Sony IMX577 加 M12 镜头座）的数值，整块板有两个头，方案见 [camera selection](camera_selection.md)。板上另有一颗 Lattice CrossLink LIF-MD6000 FPGA 与一颗 Bosch IMU（型号未定），FPGA 把两路 CSI-2 以 virtual channel 聚合为一路，接 Q8B 的 50-pin 板对板座。

- 质量 2.8 g、包络 26 × 26 × 8.31 mm 与 `power_w` 1 W 都是占位值，沿用自同一 sensor 画幅的 26 × 26 mm 模组，相机板设计出来后须重填。FPGA、IMU、板上电源与两个头之间的板材都没有计入。镜头的质量与包络未计入。
- 两个头在机体描述里是 `build.electronics.camera_left` 与 `camera_right` 两个实例，都以 `item` 指向这一行，装在头部、控制板包络的前表面；它们进入质量模型、干涉检查与电池定容。表中的尺寸按安装朝向列出，x 是光轴方向。
- 机体描述里两个头的间距目前是 60 mm。基线由本仓库的几何优化给出；两颗 sensor 在同一块刚性板上，基线在开板时固定。


`microphone_array` 一行是 ST BlueCoin 套件 STEVAL-BCNKT01V1 中的核心板 STEVAL-BCNCS01V1，用作全向麦克风阵列，输出人声所在的东南西北四个象限之一。数值只含核心板，不含套件里的 CoinStation、Cradle 与 130 mAh 电池。

- 板上有 4 颗 MP34DT06J 数字 MEMS 麦克风（64 dB SNR）与 STM32F446；4 颗麦克风由同一个 2.048 MHz PDM 时钟驱动。ST 的 FP-AUD-SMARTMIC1 功能包含 AcousticSL 库，用 2 或 4 路麦克风信号估计声源到达方向，并给出了 BlueCoin 上的示例实现。
- 板上另有 LSM6DSM、LSM303AGR 与 LPS22HB。本机的 IMU 不复用它们。
- 外形：用户手册称核心板为直径 25 mm 的圆形板，大部分元件在底面。厚度厂家没有给出，`dimensions_m.z` 留空；ST 称提供 3D CAD 文件，尚未取得。表中按板面朝上列出，x、y 为板面直径；安装朝向确定后须按实际朝向重填。
- 质量 5 g 是估算：直径 25 mm、厚 1.6 mm 的 FR-4 圆板约 1.5 g，加上元件与连接器后取 5 g 作为上限。厂家没有公布核心板质量；分销商页面的数字是整套套件的发货重量（Kynix 约 23 g，Farnell 约 104 g，Mouser 与 Ersa 约 181 g），彼此不一致，均未采用。
- `power_w` 取 0.75 W：核心板由 STBC03J 的 3.0 V LDO 供电，上限 150 mA，输入 VIN 为 4.5–5.5 V，按 5 V × 150 mA 计。这是上限，实际工作电流厂家没有给出。
- 接口：核心板自身没有 USB 插座，USB OTG、UART、SPI、I2S、SAI、I2C、CAN 等信号经板对板连接器引出；套件中的 Cradle 与 CoinStation 各带一个 USB 插座。接到 Q8B 所用的载板与链路尚未确定。烧录固件需要外接 SWD 调试器，套件不含。
- 它在机体描述里是 `build.electronics.microphone_array` 一个实例，装在头顶、板面朝上，位于控制板包络上表面的中心：控制板中心高 0.088 m、包络高 0.056 m，上表面在 0.116 m；实例中心取 0.119 m，其中 3 mm 是按核心板总高约 6 mm 估算的半高，厚度取得后须重填。它进入质量模型与电池定容；`dimensions_m.z` 留空，因此没有外形包络，不参与干涉检查。
