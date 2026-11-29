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
  （geom group 2，名字为 `<关节>_envelope`）。只作显示，不参与接触，不带质量。摆放规则写在
  `mujoco_contact.actuator_envelopes`：髋俯仰在髋点、轴线横向、挂在腿平面外侧；髋外展在躯干内纵向平放，位于髋与腰之间；
  膝的在大腿上，趾的在小腿上；腰的两个在各自关节上；颈偏航在前躯内，颈俯仰在颈段上；头爪是绳驱的，舵机在前躯里、颈偏航舵机的正下方，位置取自质量模型。
  绳本身目前没有建模，头爪关节仍由一个理想的力矩执行器驱动。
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

Open the default MuJoCo stand model directly in MuJoCo's native GUI:

```bash
uv run python -m src.components.b_mujoco_sim.view_mujoco
```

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