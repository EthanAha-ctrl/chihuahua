# MuJoCo: MuJoCo Contact First Light

目标：把 Basic motion/2/3 的几何、质量、关节命令和支撑检查接到 MuJoCo/contact
侧，先建立可测试的 XML export、接触载荷表和 FEM 回灌接口。

MuJoCo first-light 不是完整行走仿真，也不是闭环 balance controller。它先回答：

```text
当前 IK control 姿态能不能导出为 MuJoCo-readable model？
脚端 contact geometry 和 friction 是否结构化？
准静态支撑力能否平衡 weight / COM moment？
接触载荷能否写成 FEM 后续复验可读的 load-case table？
```

## Scope

当前 MuJoCo 覆盖：

- 从 IK control trajectory frame 生成 rough MuJoCo XML。
- 从 `z_common/rod_graph.py` 的 rod graph 生成 whole-body capsule geometry。b 不引用 c；c 的 FEM 用的是同一张 rod graph。
- 默认 MuJoCo GUI 入口导出 21 个 actuator：waist yaw/pitch、四条腿的
  articulated chains，以及真实挂在前躯干上的 neck/head chain。每个默认
  control slider 都连接到可见 articulated geometry。
- 每条腿的四个 DOF 是串联 MuJoCo bodies：`hip_ab -> hip_pitch -> knee -> toe`。
  `hip_ab` 和 `hip_pitch` 不再堆在同一个 body 里。
- `head_claw` 遵循 pygame viewer / Basic motion mass model 的语义：upper
  jaw 和 lower jaw 由同一个 control 反向联动，对称开合。
- 默认 actuator 是 MuJoCo torque motor。关节位置保持在 Python 侧完成：
  `torque = kp * (target - q) - kd * qdot`，再按各执行器的力矩上限限幅
  （`position_hold_torques`，kp = 25 N·m/rad，kd = 0.4 N·m·s/rad）。
- 执行器外形包络：21 个执行器按 joint list 的 `envelope_shape` 与 `envelope_size_mm` 画成半透明的圆柱或长方体
  （geom group 2，名字为 `<关节>_envelope`）。只作显示，不参与接触，不带质量。位置取自质量模型的
  `mass_model.actuator_placements`，与执行器的质量点是同一处；可调的参数在机体描述的 `build.actuator_mounts.*`。
  每个执行器挂在它所驱动关节的前一段连杆上：髋外展在躯干，髋俯仰在外展连杆，膝的在大腿，趾的在小腿。
- 绳驱：膝、趾、头爪共 9 个关节各有一根 fixed tendon（`<关节>_cable`），系数是关节滑轮半径；电机作用在绳上，
  gear 为 1 / 绕线轮半径。电机的控制量和 `actuator_force` 仍是舵机力矩，绳张力由 `mujoco_contact.cable_tensions_n` 给出。
  闭环绳双向传力，没有摩擦与伸长。位置保持仍是关节空间的 PD，再按传动比折算成舵机力矩。
- 转速–力矩限制：每个电机带着它的空载转速（joint list 的 `max_speed_rad_s`），控制器按直流电机的线性特性限幅：
  静止时是堵转力矩，到空载转速时降为零，超过空载转速时变成制动。没有这一条，起跳会被高估二十倍以上。
- 原地起跳（`mujoco_contact.simulate_jump`）：先下蹲，再用很硬的关节 PD 把所有腿关节推向伸直，让每个执行器都顶在
  转速–力矩线上，上升段腿保持伸直，过了最高点再回到站姿落地。跳高按质心相对站立时的升高计。
- 膝关节的并联弹簧：参数（刚度、平衡角、offset、凹轮 a、b、phi0）作为
  `<custom><numeric name="knee_spring_front|rear">` 写进 MJCF。力矩是膝弯角的
  非线性函数（椭圆凹轮），MJCF 的被动元件表达不了，由 `KneeSpringField` 在每个
  仿真步按 `z_common/knee_spring.py` 算出，写入膝关节的 `qfrc_applied`。膝弯角由
  髋、膝、趾关节三个刚体原点量得。
- `simulate_position_hold` 在重力下保持导出的姿态，报告躯干高度变化、
  着地的 geom、地面法向力之和，以及各执行器的均方根与峰值力矩。
- 默认 MuJoCo body tree 由 `MujocoTopologySpec` / `MujocoBodySpec` 数据树
  递归 emit，不再由 viewer-safe builder 手写 nested `<body>` XML 调用。
- 导出四个 foot contact geoms、collision-enabled structural capsule geoms
  和 ground plane。
- 默认 MuJoCo GUI 模型把 `mass_model.py` / `pygame_mass_viewer.py` 同源的
  `MassModel.elements` 分配到 live articulated bodies 上，而不是把总质量
  lump 到 root body。
- 用 COM 投影和支撑脚端位置求 quasi-static normal reaction proxy。
- `contact_loadcases.csv` 来自 MuJoCo `mj_contactForce` contact samples，采样时带关节位置保持与膝部弹簧，
  机体是站着的；准静态 proxy 另存为 `quasi_static_contact_proxy.csv`。
- 两个关节共点处（髋外展与髋俯仰、颈偏航与颈俯仰）的连杆与祖父刚体之间不计接触，
  否则连杆起点嵌在机体几何里，会产生几百牛的虚假接触力。
- 输出 FEM feedback load-case CSV。
- 可选尝试 Python `mujoco` smoke simulation，同样带位置保持与弹簧。

当前 MuJoCo 不覆盖：

- closed-loop balance controller（位置保持只是逐关节 PD，不做平衡）
- real gait dynamics
- actuator current / thermal state integration
- frictional tangential force solve
- collision-rich CAD geometry
- measured hip bearing spacing / servo housing geometry
- arbitrary robot topology loaded from an external schema
- MuJoCo-to-FEM automatic load application
- proof that the robot can walk

## Entry Point

回放用的命令都在这里，全部打开 MuJoCo 的原生窗口，关掉窗口即结束。

| 想看什么 | 命令 |
| --- | --- |
| 站立（位置保持加膝部弹簧） | `uv run python -m src.components.b_mujoco_sim.view_mujoco` |
| 静步，默认 2 个周期 | `uv run python -m src.components.b_mujoco_sim.view_mujoco --walk` |
| 对角小跑，4 个周期 | `uv run python -m src.components.b_mujoco_sim.view_mujoco --walk --gait trot --cycles 4` |
| 原地起跳，反复跳，终端里打印每次的跳高 | `uv run python -m src.components.b_mujoco_sim.view_mujoco --jump` |
| 深蹲 60 mm 再起跳 | `uv run python -m src.components.b_mujoco_sim.view_mujoco --jump --crouch-mm 60` |
| 蹬完全程再离地（各关节按最慢的那个同步） | `uv run python -m src.components.b_mujoco_sim.view_mujoco --jump --crouch-mm 60 --full-stroke` |
| 假设膝、趾的绳传动 6 倍增速（不改机体描述） | `uv run python -m src.components.b_mujoco_sim.view_mujoco --jump --crouch-mm 40 --cable-speedup 6` |
| 不加任何控制，滑块是原始力矩 | `uv run python -m src.components.b_mujoco_sim.view_mujoco --no-hold` |

走路的两条走完之后机体停在最后一帧继续站着。起跳的几条会先花几秒钟解下蹲与伸展姿态，然后开窗口；落地后歇 1.5 s 再跳，一直重复。
在任何一条 `--jump` 命令后面加 `--record`，就不开窗口：只仿真一次，打印完整数据，并录成 `artifacts/mujoco/mujoco_viewer/jump.gif`。

`--cycles N` 改周期数，两种走法都适用；`--crouch-mm N` 改起跳前的下蹲深度（默认 20）；`--cable-speedup N` 是"假如"开关，只在这一次运行里把膝和趾的绕线轮放大到关节滑轮的 N 倍。
步长 30 mm、抬脚 20 mm、小跑的摆动 0.15 s 与四足着地 0.05 s 写在 `view_mujoco.py` 顶部的常量里。执行器的蓝色包络在 geom group 2，窗口里按 `2` 开关；窗口里按空格暂停，按退格键复位。

Open the default MuJoCo stand model directly in MuJoCo's native GUI:

```bash
uv run python -m src.components.b_mujoco_sim.view_mujoco
```

Walk a static crawl (two cycles, 30 mm steps) instead of standing still:

```bash
uv run python -m src.components.b_mujoco_sim.view_mujoco --walk
```

Trot (diagonal pairs, not statically stable) instead of crawling:

```bash
uv run python -m src.components.b_mujoco_sim.view_mujoco --walk --gait trot --cycles 4
```

The walk is a's `crawl_walk` primitive tracked open loop: joint-space PD toward the interpolated IK frames,
with the knee springs and cable drives active. There is no balance feedback; the plan itself keeps the
COM inside the support triangle. `mujoco_contact.simulate_trajectory` runs the same thing headless and
reports displacement, tilt, stray ground contacts, actuator torques and cable tensions.

It refreshes the default MuJoCo MJCF in `artifacts/mujoco/mujoco_viewer/` and
opens MuJoCo's viewer with every joint held at the exported pose, so the body
stands under gravity. While the hold is active it writes the control values, so
the control sliders show the hold torques. Pass `--no-hold` to open the model
with raw torque sliders instead. The launcher exports
a gravity-on GUI inspection model with four real foot contact geoms on the
ground plane. Visible structural capsules are also collision-enabled. It does
not use invisible foot-anchor bodies or foot-pin equalities. The control panel
intentionally contains only joints wired to visible articulated geometry; there
are no payload balls, joint marker balls, or detached fake sliders in the
default viewer model. Its inertials are distributed from Basic motion
`MassModel.elements`: body shells, payload/electronics, actuators, links, foot
pads, neck, and jaws are assigned to the corresponding live MuJoCo bodies.

Expected outputs:

```text
mujoco_model.xml
mujoco_model.mjcf
contact_loadcases.csv
quasi_static_contact_proxy.csv
fem_feedback_loadcases.csv
mujoco_mujoco_contact_summary.yaml
```

`mujoco_model.mjcf` is the MuJoCo description alias for the same MJCF XML
content. MuJoCo no longer writes a `.mjsd` alias because that extension was
only the same XML under a misleading name.

## Contact Proxy

`contact_loadcases.csv` is sampled from MuJoCo after loading the exported MJCF.
Each row is one MuJoCo contact point at one simulation step, with geom/body
names, contact position, contact-frame normal/tangential force components, and
the contact friction coefficient.

`quasi_static_contact_proxy.csv` is still written separately. For each IK control
frame, MuJoCo solves a small quasi-static support problem:

```text
sum(Fz_i)       = mass * gravity
sum(Fz_i * x_i) = mass * gravity * COM_x
sum(Fz_i * y_i) = mass * gravity * COM_y
Fz_i >= 0
```

This produces candidate normal reactions at support feet. It is deliberately
not a dynamic contact solve. Tangential force is currently zero, so friction
utilization is only a placeholder field.

Frames with COM outside the support polygon or high force-balance residual are
marked not statically solvable.

## FEM Feedback

`fem_feedback_loadcases.csv` writes one row per nonzero support reaction:

```text
fem_node = <leg>_toe_endpoint
force_z_n  = contact normal force
source     = mujoco_quasi_static_contact_proxy
```

These rows are candidate inputs for later FEM no-gravity structural replay.
They are not automatically applied to FEM, and they should not be mixed into
the FEM native torque-replay case without an explicit load-case policy.

## Relationship To Earlier Stages

MuJoCo reuses:

- `vendor/reference/urdf/chihuahua/lists.md` for geometry and joint limits.
- `mass_model.py` for mass, COM and inertia.
- `z_common/rod_graph.py` for whole-body rod/capsule topology.
- `ik_control.py` for trajectory frames and support-leg state.

The loop is:

```text
IK control pose / command
 -> MuJoCo contact proxy / MuJoCo XML
 -> contact or simulation failure
 -> update Basic motion mass / torque
 -> update FEM structural load case
 -> update IK control control limits
 -> MuJoCo again
```

## Acceptance

The MuJoCo first-light acceptance command is:

```bash
uv run python -m unittest ci/test_mujoco_contact.py
```

The full repo test suite should also pass:

```bash
uv run python -m unittest discover -s ci
```


----


## MuJoCo: CAD And Control In MuJoCo

MuJoCo XML export、foot contact geometry、准静态支撑反力 proxy 和
FEM feedback load-case table；闭环 balance 和真实动态步态仍是后续工作。

MuJoCo 模型需要包含：

```text
link geometry
realistic mass
realistic inertia
joint axes
joint limits
actuator torque limits
actuator velocity limits
contact geometry
foot friction
battery / electronics lumped mass
controller loop
```

这一阶段验证：

```text
能否站立
能否低速移动
能否抬腿
能否转身
摔倒模式是什么
哪些关节 torque 经常饱和
哪些姿态让 COM 变危险
脚端接触是否稳定
控制是否依赖不现实的 actuator performance
```

MuJoCo 结果可能会推翻前面的设计，因此阶段 4 之后还要回到阶段 1/2/3：

```text
MuJoCo failure
 -> update load case
 -> update FEM / CAD
 -> update mass / inertia
 -> update IK / control
 -> simulate again
```