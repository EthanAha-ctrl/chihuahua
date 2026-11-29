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

`pygame_mass_viewer --model chihuahua` 与质量模型用到的部件，按质量约 88% 直接来自各张 `lists.md`，约 12% 来自代码里的假定。

| 来源 | 取什么 | 当前选择 | 质量 kg | 占比 |
| --- | --- | --- | --- | --- |
| joint list | 21 个执行器的重量、额定与峰值扭矩 | 6 个 AKE40-6（大腿与腰），15 个 STS3215（12 V） | 1.665 | 74.4% |
| electronics list | 控制器、配电、线束、接插件的质量 | 四项全用 | 0.155 | 6.9% |
| battery list | 电池质量 | `lipo_3s_1500mah` | 0.135 | 6.0% |
| material list 加代码中的截面与填充率假定 | 打印结构件 18 件 | `pla_plus`、`tpu_95a` | 0.251 | 11.2% |
| 代码中的假定 | 足垫 4 只，每只 8 克 | — | 0.032 | 1.4% |

选哪个型号、装在哪里，写在机体描述的 `build.*` 字段里；连杆长度、关节限位等几何也来自同一个文件。整机质量 2.238 kg。

## 腿的弯曲方向

左右腿互为镜像。前膝在髋到趾的连线之后（类似肘），后膝在连线之前。髋外展的正方向是向外张开；髋俯仰、膝、趾三个关节绕同一根横轴，正的膝关节角表示膝弯得更深。这些轴由 `mass_model.leg_joint_axes` 统一定义，IK、质量模型与 MuJoCo 导出共用。

每条腿四个关节，足端位置只用掉三个自由度。第四个用来把趾段摆成与地面成固定夹角、趾尖朝前：夹角是机体描述里的 `viewer.stance_toe_angle_deg`，现为 30°；站立髋高 `viewer.body_z_m` 为 0.225 m。按足端目标求腿链（`mass_model.leg_angles_for_toe_target`）是解析解；`ik_control` 的数值 IK 以它为初值，在关节限位内同时满足足端位置与趾段夹角。

躯干长（肩到髋的水平距离，`geometry.body_length_total_m`）为 0.28 m，是站立髋高的 1.24 倍。狼体型牧羊犬的体长与肩高之比是 1.04，对应 0.234 m；这里加长到 0.28 m，使后躯在腰偏航电机与后髋俯仰电机之间放得下髋外展舵机（需要 25.5 + 45.2 + 25.5 = 96.2 mm，现为 100 mm）。躯干与颈有固定的弯曲，不可动：前躯段从腰向肩上扬 8°（`geometry.front_body_rest_pitch_deg`），后躯段从腰向髋上扬 8°（`geometry.rear_body_rest_pitch_deg`），所以腰关节比肩髋低 14 mm，背线轻微下凹；颈段在零位时上扬 45°（`viewer.head_claw.neck_rest_pitch_deg`），头部仍与颈关节坐标系对齐。腰与颈的四个关节照常保留。

头爪是绳驱的：它的舵机不在头上，放在前躯里、颈根处颈偏航舵机的正下方，由一根穿过颈的绳拉爪。质量模型里这个舵机的质量点也在前躯，颈的两个关节不再带它，颈俯仰的需求力矩由 0.0035 降到 0.0008 N·m。

肩宽取狼的比例：肩宽为肩高的 0.24 倍，按站立髋高 0.225 m 折算为 54 mm，即 `geometry.hip_half_width_m` = 0.027，机体壳同宽（`geometry.body_half_width_m` = 0.027）；足端比髋向外 20 mm（`geometry.foot_lateral_outset_m` = 0.02），像狗那样略微岔开站：足距 94 mm，髋外展约 5°，质心投影到足外缘的侧倾裕度由 8.8° 提到 15°，代价是髋外展舵机站立时各出约 0.09 N·m。依据与出处记在机体描述的 `sources.wolf_shoulder_width` 里；狼胸宽的直接测量值没有找到，用的是步迹宽度与狼体型牧羊犬的胸宽。

## 并联弹簧与椭圆凹轮

膝关节有并联弹簧，经椭圆凹轮作用在膝上，前肢、后肢各一组。弹簧力矩计入膝关节的所需力矩与裕度。

### 参数

写在机体描述的 `build.knee_spring.front` 与 `.rear`，共 12 个字段，缺任何一项直接报错。

| 参数 | 前肢 | 后肢 | 依据 |
| --- | --- | --- | --- |
| 凹轮长半轴 $a$ | 23.33 mm | 19.17 mm | Dogger 的轮半径 16.5 mm 作几何平均。后肢按 ANYmal 的长短轴比 8.1 : 6.0；前肢取 2.0，使深弯时力臂更小 |
| 凹轮短半轴 $b$ | 11.67 mm | 14.20 mm | 同上 |
| 初始角 $\phi_0$ | 0 | 0 | ANYmal |
| 平衡角 | 10° | 0.36 rad（20.6°） | 后肢取 ANYmal 的值；前肢取 10°，使深弯时的弹簧力矩留在舵机持续扭矩以内 |
| offset | 0 | 0 | ANYmal 没有这一项 |
| 刚度 | 1448.5 N/m | 896.6 N/m | 使弹簧在站立膝角 35.2° 下恰好承担静态膝力矩（前 0.282、后 0.073 N·m）。静态膝力矩 = 足端载荷 × 膝到足端的前后距离（前 50.9 mm，后 13.5 mm） |

后膝几乎在足端正上方，所以后肢的静态膝力矩与刚度都小得多。

前后肢的凹轮与平衡角不同。前膝在俯身姿态下要弯到 80.8°，后膝在所有代表姿态下都是 35.2°。前肢取更扁的凹轮和更小的平衡角，弹簧力矩在 80.8° 处为 0.391 N·m。平衡角若取 ANYmal 的 20.6°，站立膝角离它只有约 15°，弹簧伸长量小，刚度要到 2574 N/m 才撑得住站立，80.8° 处的力矩是 0.564 N·m。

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
| 前膝 | 0.401 | 0.391 | 0.981 | 2.44 倍 | 7.33 倍 |
| 腰偏航 | 0.169 | 0 | 1.800 | 10.65 倍 | 32.55 倍 |
| 后膝 | 0.083 | 0.073 | 0.981 | 11.87 倍 | 35.58 倍 |
| 腰俯仰 | 0.082 | 0 | 1.800 | 22.07 倍 | 67.42 倍 |

最紧的是 `pitch_down_pose` 下的前膝：俯身时前腿膝盖弯到 80.8°，弹簧力矩从站立时的 0.282 N·m 升到 0.391 N·m，持续裕度 2.44 倍。a 不含重力，这个数对应前腿悬空并深弯的情形；脚踩在地上时体重与弹簧相抵。躯干缩短后，腰部两个关节带动的转动惯量小了很多，所需力矩降到 640 mm 躯干时的四分之一左右。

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
