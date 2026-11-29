# a. Basic motion

给定 geometry，把当前关节几何展开成带有 mass、COM、inertia 和 torque limit 的 free-motion rigid body model，并把足端目标解成关节角。不含重力、接触、动力学。前提：减速机构采用 off-the-shelf，选厂家已经匹配并装配好的电机、减速器与轴承总成。1.5 kg 整机、每腿四个主动自由度和躯干集中驱动的目标。腰有 yaw 与 pitch 两个自由度。

input：机体描述，以及 `vendor/components/` 下的 material、joint、battery、electronics 四张清单。部件清单应包含的字段见 [components](../../../vendor/components/lists.md)。

output：质量与力矩表、足端残差、关节指令，以及逐帧可行性检查（见文末）。

| 文件                                                    | 作用                            |
| ----------------------------------------------------- | ----------------------------- |
| [`ik_control.py`](ik_control.py)                      | 足端目标 → 关节指令，并按质量与力矩模型做逐帧可行性检查 |
| [`pygame_mass_viewer.py`](pygame_mass_viewer.py)      | 骨架、质量、COM、力矩、IK 触达的交互式查看器     |
| [`z_common/mass_model.py`](../z_common/mass_model.py) | 质量模型、力矩估算、腿链求解                |
| [`z_common/tendon/`](../z_common/tendon/)             | 腱传动模块的 CAD                    |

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

膝关节有并联弹簧，经椭圆凹轮作用在膝上（[`z_common/knee_spring.py`](../z_common/knee_spring.py)），前肢、后肢各一组，参数在机体描述的 `build.knee_spring.*`。凹轮取 Dogger 的轮半径 16.5 mm 作几何平均，长短轴比后肢取 ANYmal 的 8.1 : 6.0，前肢取 2.0，因为前膝在俯身时要弯到 101°，更扁的凹轮使深弯处的力臂更小；平衡角 0.36 rad、初始角 0 取自 ANYmal；刚度按中立站姿的静态膝力矩确定（前 3132.1 N/m，后 3555.0 N/m），使弹簧在站立膝角下恰好承担该力矩。弹簧力矩计入膝关节的所需力矩：电机可能要逆着弹簧加速，所以两者相加；`joint_torque_estimate.csv` 的 `spring_torque_nm` 一列给出其中弹簧的部分。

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
