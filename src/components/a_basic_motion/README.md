# a. Basic motion

- **它是什么**：给定 geometry，把当前关节几何展开成带有 mass、COM、inertia 和 torque limit 的 free-motion rigid body model，并把足端目标解成关节角。不含重力、接触、动力学。
- **它在系统里的位置**：独立组件，不属于任何优化循环。b、c 调用它的 IK；核心计算在 [`z_common/mass_model.py`](../z_common/mass_model.py)。
- **前提**：减速机构采用 off-the-shelf，选厂家已经匹配并装配好的电机、减速器与轴承总成。1.5 kg 整机、每腿四个主动自由度和躯干集中驱动的目标。腰有 yaw 与 pitch 两个自由度。
- **输入**：机体描述，以及 `vendor/components/` 下的 material、joint、battery、electronics 四张清单。部件清单应包含的字段见 [components](../../../vendor/components/lists.md)。
- **输出**：质量与力矩表、足端残差、关节指令与安全报告。

## 文件

| 文件 | 作用 |
| --- | --- |
| [`ik_control.py`](ik_control.py) | 足端目标 → 关节指令，并按质量与力矩模型做安全检查 |
| [`pygame_mass_viewer.py`](pygame_mass_viewer.py) | 骨架、质量、COM、力矩、IK 触达的交互式查看器 |
| [`z_common/mass_model.py`](../z_common/mass_model.py) | 质量模型、力矩估算、腿链求解 |
| [`z_common/tendon/`](../z_common/tendon/) | 腱传动模块的 CAD |

## 运行

Run from the repository root.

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
uv run --with cadquery --with trimesh --with fast-simplification python -m src.components.z_common.tendon.build_cad
uv run python -m src.components.z_common.tendon.publish_view --renderer /absolute/path/to/render.py
```

The publisher requires an explicit renderer and all listed validation artifacts;
missing inputs are errors. CAD rebuild was verified with the command above;
the obsolete local CAD environment has been removed.

## 范围之外

- Gravity torque.
- Foot contact reaction.
- Static load.
- Ground collision.
- Contact dynamics, whole-body balance control.
- FEM.
- MuJoCo.
- Printable CAD validation.

## 验收

Both commands must pass:

```bash
uv run python -m unittest ci/test_basic_motion_acceptance.py
uv run python -m src.components.z_common.mass_model --out-dir /tmp/chihuahua_basic_motion_acceptance
```

相关测试：`ci/test_basic_motion_acceptance.py`、`ci/test_ik_control.py`、`ci/test_pygame_mass_viewer_ik.py`。
