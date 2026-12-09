| Category       | Component list                                                                                                                | Status                                                                                                                                                |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| Joint actuator | [joint/lists.md](joint/lists.md)                                                                                              | Sixteen actuator candidates with supplier sources: six QDD joint modules and ten lightweight servos                                                   |
| Motor          | [Motor parameters](motor/lists.md), [motor/](motor/), [source records](motor/sources.json), [geometry notes](motor/README.md) | CubeMars RI20 / RI30 supplier files; T-MOTOR MN4004 KV300 parameters and sources                                                                      |
| Battery        | [battery/lists.md](battery/lists.md)                                                                                          | Three prototype estimates; unverified                                                                                                                 |
| Electronics    | [electronics/lists.md](electronics/lists.md), [camera selection](electronics/camera_selection.md)                             | Six entries: Radxa Dragon Q8B controller stack, custom IMX577 stereo camera board, ST BlueCoin microphone array, and three prototype estimates; unverified |
| Material       | [material/lists.md](material/lists.md)                                                                                        | Five material estimates; not calibrated coupon data                                                                                                   |
| AI board       | [ai_board/lists.md](ai_board/lists.md), [inference engine selection](ai_board/inference_engine_selection.md)                  | 主机为 Radxa Dragon Q8B＋两颗 Hailo-8；三块 CAN 控制板对比；方案 C、D 两条路径待实物验证；未实机验证                                                                                   |
| Tendon         | [tendon/](tendon/)                                                                                                            | No candidates yet                                                                                                                                     |

## Actuator

每个候选 actuator 需要至少包含：

```text
mass
dimensions
mounting pattern
max torque
continuous torque
stall torque
max speed
gear ratio
backlash
thermal limit
current draw
voltage
driver mass
```

actuator 提供 torque，它本身也是 mass，并且通常在离 COM 很远的位置。actuator placement 会直接改变 torque requirement。

热模型参数见 [temperature rise](joint/temperature_rise.md)。

### Actuator selection

候选数据见 [joint list](joint/lists.md)。Actuator 选型不做连续松弛，设计层直接评价真实型号。
Actuator 选型与 geometry / 传动 / 弹性元件同属一个设计层；controller 是跨设计共享的设计条件策略，结构定径由载荷回路完成。这项决定不额外规定设计层搜索或 RL 的算法。

## Battery And Electronics

需要记录：

```text
battery mass
battery volume
battery voltage
usable capacity
peak current
continuous current
BMS / protection assumptions
controller mass
driver mass
wire mass
connector mass
```

电池质量不能当作后期附加物。它会显著改变 COM、支撑多边形、关节 torque 和摔倒载荷。

候选见 [battery list](battery/lists.md) 与 [electronics list](electronics/lists.md)。

## Fastener And Bearing

需要建立标准件库：

```text
screws
heat-set inserts
shafts
bearings
bushings
washers
spacers
pins
```

每个标准件都要有 mass、尺寸、安装约束和载荷假设。不要每个关节发明一种紧固方式。

标准件库目前还没有对应的清单。
