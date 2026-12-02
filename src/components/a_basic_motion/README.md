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

`pygame_mass_viewer --model chihuahua` 与质量模型用到的部件，按质量约 94% 直接来自各张 `lists.md`，4.9% 来自结构件的 STEP 实体，1.0% 来自代码里的假定。

| 来源 | 取什么 | 当前选择 | 质量 kg | 占比 |
| --- | --- | --- | --- | --- |
| joint list | 21 个执行器的重量、额定与峰值扭矩 | 14 个 AKE40-6（腰、大腿、膝、趾），7 个 STS3215（12 V，髋外展、颈、头爪） | 2.345 | 73.5% |
| electronics list | 控制器、配电、线束、接插件与两颗相机的质量 | 六个实例 | 0.340 | 10.6% |
| battery list | 电池质量 | 两块 `iniu_p50_e1_10000mah_45w`（带 PD 的 USB-C 充电宝），胸口与下腹各一块 | 0.320 | 10.0% |
| structure geometry 的 STEP 实体，乘以 material list 的密度 | 结构件 24 件的质量、质心与转动惯量 | `structure/` 下的 24 根圆杆，`sugar_maple` | 0.155 | 4.9% |
| 代码中的假定 | 足垫 4 只，每只 8 克 | — | 0.032 | 1.0% |

选哪个型号、装在哪里，写在机体描述的 `build.*` 字段里。执行器按槽位选型（`build.actuators.*`，共 13 个）：腰偏航、腰俯仰、颈偏航、颈俯仰、头爪各一个，腿上的髋外展、髋俯仰、膝、趾分前肢与后肢两组；左右腿相同，前后腿可以不同。连杆长度、关节限位等几何也来自同一个文件。整机质量 3.192 kg。

## 腿的弯曲方向

左右腿互为镜像。前膝在髋到趾的连线之后（类似肘），后膝在连线之前。髋外展的正方向是向外张开；髋俯仰、膝、趾三个关节绕同一根横轴，正的膝关节角表示膝弯得更深。这些轴由 `mass_model.leg_joint_axes` 统一定义，IK、质量模型与 MuJoCo 导出共用。

每条腿四个关节，足端位置只用掉三个自由度。第四个用来把趾段摆成与地面成固定夹角、趾尖朝前：夹角是机体描述里的 `viewer.stance_toe_angle_deg`，现为 30°；站立髋高 `viewer.body_z_m` 为 0.225 m。按足端目标求腿链（`mass_model.leg_angles_for_toe_target`）是解析解；`ik_control` 的数值 IK 以它为初值，在关节限位内同时满足足端位置与趾段夹角。

躯干长（肩到髋的水平距离，`geometry.body_length_total_m`）为 0.28 m，是站立髋高的 1.24 倍。狼体型牧羊犬的体长与肩高之比是 1.04，对应 0.234 m；这里加长到 0.28 m，使后躯在腰偏航电机与后髋俯仰电机之间放得下髋外展舵机（需要 25.5 + 45.2 + 25.5 = 96.2 mm，现为 100 mm）。躯干与颈有固定的弯曲，不可动：前躯段从腰向肩上扬 8°（`geometry.front_body_rest_pitch_deg`），后躯段从腰向髋上扬 8°（`geometry.rear_body_rest_pitch_deg`），所以腰关节比肩髋低 14 mm，背线轻微下凹；颈段在零位时上扬 45°（`viewer.head_claw.neck_rest_pitch_deg`），头部仍与颈关节坐标系对齐。腰与颈的四个关节照常保留。

执行器不都在关节轴上。每个执行器放在哪里由 `mass_model.actuator_placements` 决定，质量点就放在那里，MuJoCo 里画的包络也取同一个位置：

| 执行器 | 位置 | 机体描述里的参数 |
| --- | --- | --- |
| 髋俯仰 | 髋点，轴线横向，挂在腿平面外侧 | — |
| 髋外展 | 躯干内纵向平放，整个在腿平面内侧；沿躯干方向让开髋俯仰电机的半径 | `build.actuator_mounts.clearance_m` = 0.002，相邻执行器之间留的间隙 |
| 膝 | 大腿上，盘平贴在大腿外侧，内端面在腿平面上 | `build.actuator_mounts.knee_along_thigh` = 0.54，0 为髋、1 为膝 |
| 趾 | 小腿上，盘平贴在小腿外侧 | `build.actuator_mounts.toe_along_shank` = 0.7，0 为膝、1 为趾关节 |
| 腰偏航、腰俯仰 | 各自的关节上 | — |
| 颈偏航 | 前躯中线上，叠在两个前髋外展舵机的上方，固定在躯干上 | — |
| 颈俯仰 | 骑在偏航连杆上，位于偏航轴线上、颈偏航舵机的正上方，原地转 | — |
| 头爪 | 前躯中线上，叠在两个前髋外展舵机的下方，固定在躯干上；由穿过颈的绳拉爪 | — |

这套布置是按"关节全行程内执行器互不相撞"定的。几条规则各自针对一类干涉：

- 腿上的盘都在腿平面外侧，左右腿之间保留完整的 54 mm 髋间距；再加上髋内收只到 −7°（`joint_ranges_deg.hip_ab.min_deg`），左右腿的盘碰不到一起。
- 髋外展舵机整个在腿平面内侧，大腿上的膝盘在外侧，大腿朝腰摆动时两者各走各的。
- 趾盘在小腿的 0.7 处，膝弯到 135° 的限位时与大腿上的膝盘仍不相碰。
- 前躯里的三个舵机沿竖直方向叠放；会转的那个（颈俯仰）放在转轴上，不扫过别的部件。

仍然留着的一对：同侧前趾与后趾的盘。前腿后摆、后腿前摆、两腿又都伸直时会相碰，在关节限位内均匀抽样时约占 0.1%。单独收窄某个关节的限位消不掉它（会连下蹲的行程一起砍掉），所以它由运动来避开：逐帧可行性检查里多了一项 `actuator_interference`，同侧前后腿上的膝、趾执行器按包围球算间隙，间隙为负的帧判为不可行；站立、静步、小跑、起跳在 MuJoCo 里也都逐步检查过，没有碰。

膝和趾用的是 AKE40-6，与大腿、腰相同：舵机（STS3215）的空载转速只有 4.71 rad/s，起跳时膝和趾跟不上髋，原地只能跳约 26 mm；换成 AKE40-6（34.6 rad/s）后原地跳约 130 mm，代价是整机重 0.68 kg。


膝、趾、头爪三类关节由绳驱动，共 9 根。每根是一圈闭环的拉拉式绳（`loop`），两个方向都能传力，传动比为关节滑轮半径与绕线轮半径之比。参数在机体描述的 `build.tendons.*`，前后肢共用：

| 关节 | 关节滑轮半径 | 绕线轮半径 | 传动比 | 最大需求下的绳张力 | 执行器堵转时的绳张力 |
| --- | --- | --- | --- | --- | --- |
| 膝 | 12 mm | 12 mm | 1 | 42.1 N（前膝，`pitch_down_pose`） | 458 N |
| 趾 | 10 mm | 10 mm | 1 | 0.02 N（a 不含重力；MuJoCo 站立时约 28 N） | 550 N |
| 头爪 | 8 mm | 8 mm | 1 | 0.01 N | 368 N |

绳张力 = 关节力矩 ÷ 关节滑轮半径；舵机要出的力矩 = 关节力矩 ÷ 传动比，裕度按舵机力矩算。半径是起步用的量级值，没有文献出处。绳和滑轮轴承要按堵转那一列选型；`vendor/components/tendon` 目前是空的，所以绳的额定拉力没有核对。绳被当作无摩擦、不伸长；头爪的绳假定经过颈偏航与颈俯仰的轴心，不与颈耦合。力矩 CSV 里对应的列是 `actuator_torque_nm`、`tendon_tension_n`、`tendon_stall_tension_n`。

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
| 刚度 | 2230.9 N/m | 1174.6 N/m | 使弹簧在站立膝角 35.2° 下恰好承担静态膝力矩（前 0.434、后 0.096 N·m）。静态膝力矩 = 足端载荷 × 膝到足端的前后距离（前 50.9 mm，后 13.5 mm） |

后膝几乎在足端正上方，所以后肢的静态膝力矩与刚度都小得多。

前后肢的凹轮与平衡角不同。前膝在俯身姿态下要弯到 80.8°，后膝在所有代表姿态下都是 35.2°。前肢取更扁的凹轮和更小的平衡角，弹簧力矩在 80.8° 处为 0.602 N·m。平衡角若取 ANYmal 的 20.6°，站立膝角离它只有约 15°，弹簧伸长量小，刚度要到 3964 N/m 才撑得住站立，80.8° 处的力矩是 0.869 N·m。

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
| 前膝 | 0.614 | 0.602 | 1.800 | 2.93 倍 | 8.96 倍 |
| 腰偏航 | 0.207 | 0 | 1.800 | 8.69 倍 | 26.55 倍 |
| 后膝 | 0.107 | 0.096 | 1.800 | 16.90 倍 | 51.63 倍 |
| 前髋外展 | 0.057 | 0 | 0.981 | 17.29 倍 | 51.84 倍 |
| 后髋外展 | 0.056 | 0 | 0.981 | 17.51 倍 | 52.52 倍 |
| 腰俯仰 | 0.099 | 0 | 1.800 | 18.13 倍 | 55.39 倍 |

最紧的是 `pitch_down_pose` 下的前膝：俯身时前腿膝盖弯到 80.8°，弹簧力矩从站立时的 0.434 N·m 升到 0.602 N·m，持续裕度 2.93 倍。a 不含重力，这个数对应前腿悬空并深弯的情形；脚踩在地上时体重与弹簧相抵。躯干缩短后，腰部两个关节带动的转动惯量小了很多，所需力矩降到 640 mm 躯干时的三分之一左右。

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

力矩是自由空间惯性力矩：point-mass inertia 乘以假定的关节角加速度，覆盖 waist、legs、neck 与 head-claw 各关节。电池与电子件按显式的 `mount_frame` 放置：`rear`、`waist`、`front` 或 `head`；`head` 随两个颈关节转动，位置相对头部铰点给出（前、左、上）。电池可以有多块，每块一个槽位（`build.batteries.<槽位>`）；同一种电子件可以装多个实例，实例用 `item` 指向清单里的行。头颈锚点在上半身，`neck_origin == body_anchor` 是有意为之。

### IK

```bash
uv run python -m src.components.a_basic_motion.ik_control --primitive crawl_step
```

静步，两个周期：

```bash
uv run python -m src.components.a_basic_motion.ik_control --primitive crawl_walk --step-length-m 0.03 --step-height-m 0.02
```

对角小跑，四个周期：

```bash
uv run python -m src.components.a_basic_motion.ik_control --primitive trot_walk --cycles 4 --step-length-m 0.03 --step-height-m 0.02 --swing-time-s 0.15 --frame-dt-s 0.01
```

这三条只做规划与逐帧检查，写出 CSV，不开窗口。要看它在 MuJoCo 里走，用 b 的回放命令（详见 [b 的 README](../b_mujoco_sim/README.md) 第 7 节）：

```bash
uv run python -m src.components.b_mujoco_sim.view_mujoco --walk
```

```bash
uv run python -m src.components.b_mujoco_sim.view_mujoco --walk --gait trot --cycles 4
```

原地起跳（开 MuJoCo 窗口，反复跳，终端里打印每次的跳高；加 `--record` 则不开窗口、录成 GIF）：

```bash
uv run python -m src.components.b_mujoco_sim.view_mujoco --jump
```

运动基元有 `stand`、`crawl_step` 与 `crawl_walk`。`crawl_walk` 是静步：每次只抬一条腿（顺序为左后、左前、右后、右前），抬腿前机体先平移，使质心落进其余三足的支撑三角形内至少 `--com-margin-m`（默认 12 mm）；机体走路时比站立低 `--body-drop-m`（默认 6 mm），免得腿向侧面够的时候膝伸直到限位。`trot_walk` 是对角小跑：左前与右后、右前与左后两对腿轮流同时摆动，机体匀速前移，两次摆动之间四足同时着地 `--overlap-time-s`（默认 0.05 s）。摆动时只有一条对角线支撑，所以这些帧必然通不过支撑多边形检查，这是小跑的性质，其余三项检查照常。两种走法都有自己的节拍（`--cycles`、`--shift-time-s`、`--swing-time-s`、`--frame-dt-s`），不使用 `--frame-count`、`--duration-s` 和 `--swing-leg`。足端目标与质量模型都在机体坐标系里，机体在地面上走到了哪里记在每帧的 `body_xy_m`。每条腿的 `hip_ab`、`hip_pitch`、`knee_bend`、`toe_bend` 由阻尼最小二乘求解。每一帧检查四项：IK 残差、持续力矩裕度、关节限位裕度、COM 是否落在支撑多边形内。输出到 `artifacts/ik/ik_control/`：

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
