# a. Basic motion

给定 geometry，把当前关节几何展开成带有 mass、COM、inertia 和 torque limit 的 free-motion rigid body model，并把足端目标解成关节角。不含重力、接触、动力学。前提：减速机构采用 off-the-shelf，选厂家已经匹配并装配好的电机、减速器与轴承总成。1.5 kg 整机、每腿四个主动自由度和躯干集中驱动的目标。腰有 yaw 与 pitch 两个自由度。

input：机体描述，以及 `vendor/components/` 下的 material、joint、battery、electronics 四张清单。部件清单应包含的字段见 [components](../../../vendor/components/lists.md)。

output：质量与力矩表、足端残差、关节指令，以及逐帧可行性检查（见文末）。

| 文件                                                    | 作用                            |
| ----------------------------------------------------- | ----------------------------- |
| [`ik_control.py`](ik_control.py)                      | 足端目标 → 关节指令，并按质量与力矩模型做逐帧可行性检查 |
| [`pygame_mass_viewer.py`](pygame_mass_viewer.py)      | 骨架、质量、COM、力矩、IK 触达的交互式查看器     |
| [`z_common/mass_model.py`](../z_common/mass_model.py) | 质量模型、力矩估算、腿链求解                |
| [`z_common/knee_spring.py`](../z_common/knee_spring.py) | 膝关节并联弹簧经椭圆凹轮的力矩 |
| [`z_common/tendon/`](../z_common/tendon/)             | 腱传动模块的 CAD                    |

## 机体由什么搭成

`pygame_mass_viewer --model chihuahua` 与质量模型用到的部件，按质量约 77% 直接来自各张 `lists.md`，约 23% 来自代码里的假定。

| 来源 | 取什么 | 当前选择 | 质量 kg | 占比 |
| --- | --- | --- | --- | --- |
| joint list | 21 个执行器的重量、额定与峰值扭矩 | 6 个 AKE40-6（大腿与腰），15 个 STS3215（12 V） | 1.665 | 65.2% |
| electronics list | 控制器、配电、线束、接插件的质量 | 四项全用 | 0.155 | 6.1% |
| battery list | 电池质量 | `lipo_3s_1500mah` | 0.135 | 5.3% |
| material list 加代码中的截面与填充率假定 | 打印结构件 18 件 | `pla_plus`、`tpu_95a` | 0.567 | 22.2% |
| 代码中的假定 | 足垫 4 只，每只 8 克 | — | 0.032 | 1.3% |

选哪个型号、装在哪里，写在机体描述的 `build.*` 字段里；连杆长度、关节限位等几何也来自同一个文件。整机质量 2.554 kg。

## 并联弹簧与椭圆凹轮

膝关节有并联弹簧，经椭圆凹轮作用在膝上，前肢、后肢各一组。弹簧力矩计入膝关节的所需力矩与裕度。

### 参数

写在机体描述的 `build.knee_spring.front` 与 `.rear`，共 12 个字段，缺任何一项直接报错。

| 参数 | 前肢 | 后肢 | 依据 |
| --- | --- | --- | --- |
| 凹轮长半轴 $a$ | 23.33 mm | 19.17 mm | Dogger 的轮半径 16.5 mm 作几何平均。后肢按 ANYmal 的长短轴比 8.1 : 6.0；前肢取 2.0，使深弯时力臂更小 |
| 凹轮短半轴 $b$ | 11.67 mm | 14.20 mm | 同上 |
| 初始角 $\phi_0$ | 0 | 0 | ANYmal |
| 平衡角 | 0.36 rad（20.6°） | 0.36 rad（20.6°） | ANYmal |
| offset | 0 | 0 | ANYmal 没有这一项 |
| 刚度 | 3132.1 N/m | 3555.0 N/m | 使弹簧在站立膝角下恰好承担静态膝力矩（前 0.425、后 0.370 N·m） |

这样定出来的刚度在 3100 至 3600 N/m，与 Dogger 的 4180 N/m 和 ANYmal 的 4154 N/m 落在同一量级。

前后肢的凹轮不同。前膝在俯身姿态下要弯到 101°，后膝在所有代表姿态下都是 39.7°。前肢若沿用 1.35 的长短轴比，101° 处的弹簧力矩为 1.311 N·m，超过 STS3215（12 V）的持续扭矩 0.981 N·m；改为 2.0 后，凹轮的力臂从站立处的 19.4 mm 降到深弯处的 12.3 mm，力矩降到 0.858 N·m。

### 力矩函数

实现在 [`z_common/knee_spring.py`](../z_common/knee_spring.py)。力臂取旋转椭圆在出绳方向上的支撑距离，绳的伸长量是力臂对膝角的积分，力矩等于刚度乘伸长量再乘力臂；弹簧只拉不推。

其中有一处简化：假定绳离开凹轮的方向在大腿坐标系里固定不变，即弹簧的固定点离凹轮足够远。ANYmal 原文按有限距离的几何求切点。

### 进入力矩表的方式

膝关节的所需力矩 = 惯性力矩 + 弹簧力矩。a 不含重力，电机可能要逆着弹簧加速，所以两者相加。`joint_torque_estimate.csv` 的 `spring_torque_nm` 一列标出其中弹簧的部分。

### 测试

`ci/test_knee_spring.py`，7 个：圆轮特例与 Dogger 的公式逐位一致；平衡角处为零且不为负；椭圆力臂在两个半轴之间；刚度与力矩互相换算一致；缺字段报错；直腿的膝弯角为零；弹簧力矩确实进了膝关节的所需力矩。

## 计入弹簧之后的力矩

各类关节按持续裕度从紧到松排列，取所有代表姿态中最紧的一个。

| 关节 | 所需力矩 N·m | 其中弹簧 | 持续扭矩 N·m | 持续裕度 | 峰值裕度 |
| --- | --- | --- | --- | --- | --- |
| 前膝 | 0.864 | 0.858 | 0.981 | 1.13 倍 | 3.40 倍 |
| 腰偏航 | 0.823 | 0 | 1.800 | 2.19 倍 | 6.68 倍 |
| 后膝 | 0.378 | 0.370 | 0.981 | 2.60 倍 | 7.78 倍 |
| 腰俯仰 | 0.507 | 0 | 1.800 | 3.55 倍 | 10.84 倍 |

最紧的是 `pitch_down_pose` 下的前膝：俯身时前腿膝盖弯到 101°，弹簧力矩从站立时的 0.425 N·m 升到 0.858 N·m，持续裕度 1.13 倍。其余三行出现在中立站姿。

这里的力矩由惯性力矩与弹簧力矩组成。惯性力矩 = 转动惯量 × 假定的角加速度，后者是 `mass_model.py` 中 `BasicMotionAssumptions` 的固定数值：腿 10、腰 6、颈 8 rad/s²。

## CLI

均从仓库根目录运行。

### 质量模型

```bash
uv run python -m src.components.z_common.mass_model --out-dir /tmp/chihuahua_basic_motion_acceptance
```

输出：

- `mass_elements.csv`
- `joint_torque_estimate.csv`
- `case_summary.csv`：mass、COM、max IK stretch、max fixed-world target residual、每个代表姿态的 max required torque
- `leg_endpoint_summary.csv`：每条腿的 requested toe endpoint、solved toe endpoint、residual，以及 hip、knee、toe-joint 坐标
- `mass_summary.yaml`

力矩是自由空间惯性力矩：point-mass inertia 乘以假定的关节角加速度，覆盖 waist、legs、neck 与 head-claw 各关节。电池与电子件按显式的 `mount_frame` 放置：`rear`、`waist` 或 `front`。头颈锚点在上半身，`neck_origin == body_anchor` 是有意为之。

### IK

```bash
uv run python -m src.components.a_basic_motion.ik_control --primitive crawl_step
```

运动基元有 `stand` 与 `crawl_step`。每条腿的 `hip_ab`、`hip_pitch`、`knee_bend`、`toe_bend` 由阻尼最小二乘求解。每一帧检查四项：IK 残差、持续力矩裕度、关节限位裕度、COM 是否落在支撑多边形内。输出到 `artifacts/ik/ik_control/`：

- `joint_commands.csv`
- `foot_targets.csv`
- `trajectory_frames.csv`
- `control_safety_summary.csv`
- `ik_ik_control_summary.yaml`

### 模型对比 viewer

`uv run python -m src.components.a_basic_motion.pygame_mass_viewer --model go2`（也可选 `aibo`、`chihuahua`、`pupper`）。
窗口内按 `1/2/3/4` 切换 Chihuahua / Go2 / Aibo ERS-7 / Pupper v3；Go2 和 Aibo 保留 URDF 拓扑，关节角度遵守 URDF 限位。
`B` 全身转动，`M` 单关节，`N` 或 `[/]` 选关节，左右键或横拖关节行调角；`空格` 暂停，`0` 零姿态，`F` 居中，`V` 切换 mesh 包围盒。
模型显示为骨架及包围盒；质量/COM 取自 URDF。`R` 切换自动目标触达，`G` 切换关节控制条；自动选择脚端（Aibo 还包括头部）。`Y` 显示共用材料／力矩面板；URDF 用相对密度缩放质量，力矩裕度使用 `effort` 上限。[模型来源](../../../vendor/reference/urdf/README.md)。

### 腱传动 CAD

Source code: `src/components/z_common/tendon/`.
Manufacturer drawings: `vendor/components/motor/` (including `sources.json`).
Generated STEP, geometry, screenshots and review bundles: `artifacts/ri_tendon_module/`.

```bash
uv run python -m src.components.z_common.tendon.build_cad
uv run python -m src.components.z_common.tendon.publish_view
```

`build_cad` 生成 STEP 与几何数据，约需 3 分钟。`publish_view` 把几何数据写成一个可独立打开的交互网页 `artifacts/ri_tendon_module/ri-tendon-assembly.html`：拖动旋转，滚轮缩放，点击零件查看说明，可切换五个装配视图、按装配阶段显示、爆炸展开。网页运行时从 jsdelivr 加载 three.js，需要联网。缺少输入时报错。

### 验收

Both commands must pass:

```bash
uv run python -m unittest ci/test_basic_motion_acceptance.py
uv run python -m src.components.z_common.mass_model --out-dir /tmp/chihuahua_basic_motion_acceptance
```

相关测试：`ci/test_basic_motion_acceptance.py`、`ci/test_ik_control.py`、`ci/test_pygame_mass_viewer_ik.py`。

## 范围之外

- Gravity torque.
- Foot contact reaction.
- Static load.
- Ground collision.
- Contact dynamics, whole-body balance control.
- FEM.
- MuJoCo.
- Printable CAD validation.

## 逐帧可行性检查

`ik_control.py` 对 IK 解出的每一帧姿态做四项检查，判定这一帧能不能执行。结果写入 `control_safety_summary.csv`，每帧一行：四个数值、各自的阈值、是否可执行、不通过的原因。

| 检查项 | 判据 | 默认阈值 |
| --- | --- | --- |
| IK 残差 | 四条腿中足端与目标点的最大距离 | 不超过 0.1 mm |
| 持续力矩裕度 | 各关节“执行器持续扭矩 ÷ 所需力矩”的最小值 | 不低于 1.0 |
| 关节限位裕度 | 各关节角到其限位的最小距离 | 不低于 1° |
| 支撑多边形 | COM 的水平投影到支撑足所围多边形边界的距离 | 落在多边形内 |

任何一项不满足，该帧标记为不可执行。这里的力矩是自由空间惯性力矩，不含重力与接触；支撑多边形是静态几何判断。它检查的是这组关节指令在运动学和粗略力矩上是否可行，不保证真机上不摔倒。
