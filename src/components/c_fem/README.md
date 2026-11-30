# c：有限元结构分析

**摘要** 本组件对 MuJoCo 仿真（组件 b）中选定时刻的整机受力状态进行准静态有限元分析。每段运动按关节驱动力矩峰值与接触面合力峰值各选取一个时刻，记为 snapshot。结构以整机杆系的梁单元模型表示；载荷由地面接触力与各质量的惯性载荷构成，二者组成该时刻的达朗贝尔平衡力系；关节力矩不作为载荷施加。求解采用 OpenCourant 显式求解器配合动态松弛。结构几何的唯一来源为一组 STEP 实体，质量模型（进而 MuJoCo）与本组件的截面均取自该组实体。对起跳工况，在糖槭材料与现有的 24 根实心圆杆下，最大外缘正应力为 33.8 MPa（抗弯强度的 0.31 倍），最大切应力为 7.89 MPa（顺纹抗剪强度的 0.49 倍），最大位移为 5.63 mm。现有圆杆为占位几何，上述数值不构成设计结论。

## 1. 范围与定位

顶层设计中的载荷环由三步构成：MuJoCo 给出峰值载荷；有限元分析据此确定截面与材料；更新后的质量与惯量返回 MuJoCo。本组件实现第二步。第三步由共用的几何来源实现：STEP 实体变更后，质量模型与 MuJoCo 模型随之更新（第 3.3 节）；依据应力自动修改几何的优化步骤尚未实现（第 11 节）。

```text
STEP 实体 ──▶ 质量模型 ──▶ b：MuJoCo 仿真 ──snapshot──▶ c：姿态与载荷映射 ──deck──▶ OpenCourant ──▶ 单元应力、节点位移
    └──────────────────────── 截面 ───────────────────────────▲
```

当前仅接入起跳一种运动，分析范围为整机。

## 2. 工况选取

每段运动选取至多两个时刻：

1. **关节侧驱动力矩峰值。** 取 MuJoCo `qfrc_actuator` 在全部被驱动转动关节上的分量，在所有关节与所有时刻中取绝对值最大者所在的时刻。该量包含传动关系的作用，表示执行器对关节的驱动力矩，不等于完整的关节反力。执行器处于力矩上限时多个时刻的峰值相等，此时取各关节力矩绝对值之和最大的时刻。
2. **接触面合力峰值。** 将同一接触面上各接触点的力在同一坐标系内作矢量和，在所有接触面与所有时刻中取合力模最大者所在的时刻。
3. 两个时刻重合时仅保留一个 snapshot。

选取过程仅使用 MuJoCo 的输出，不引入有限元分析之前的失效风险预测或载荷估算。上述峰值是工况的筛选准则；最大应力是否出现在这两个时刻，由后续分析检验。

snapshot 记录该时刻的节点位置与加速度、集中质量的位置与加速度、各接触面的合力以及各关节的力矩。字段定义与选取实现见 b 的 `fem_snapshot.py` 及 [b 的 README](../b_mujoco_sim/README.md) 第 6.1 节。起跳工况的两个 snapshot 如下。

| 判据 | 时刻 | 峰值 | 位置 | 接触状态 |
| --- | --- | --- | --- | --- |
| 驱动力矩峰值 | 1.402 s（蹬地起始） | 5.50 N·m，多个关节相等 | `front_left_toe_bend` | 四足着地，每足 112.6–116.7 N |
| 接触面合力峰值 | 1.742 s（落地） | 137.6 N | `rear_right_foot_contact` | 两后足着地，各 137.6 N |

蹬地起始时刻四足合力约 460 N，为体重（27.7 N）的 16.6 倍。落地峰值对模型质量的微小变化敏感：整机质量由 2.810 kg 变为 2.822 kg 时，该峰值由 130.5 N 变为 137.6 N。

## 3. 结构模型

### 3.1 杆系拓扑

整机表示为一个连通的杆系图，含 25 个节点与 24 根直杆。节点对应关节与端点，杆对应其间的连杆。该图定义于 `z_common/rod_graph.py`，MuJoCo 模型的几何由同一图生成，因此两个模型的节点一一对应。

质量分为两类：结构件质量沿所属杆件均匀分布；执行器、电池、电子件与足垫作为集中质量，各自保留质心位置，并附着于最近的节点。

杆件在关节处取刚性连接。在单一时刻，关节经由执行器、弹簧与限位传递确定的力矩，其对结构的作用与刚性连接等效（第 4.2 节）。

### 3.2 离散

每根杆划分为若干 OpenCourant `/BEAM` 梁单元（`/PROP/TYPE3`），目标单元长度默认为 8 mm，整机约 220 个单元。

### 3.3 几何与截面

结构几何由机体描述的 `build.structure_geometry` 指定，当前为 `vendor/reference/urdf/chihuahua/structure/`。该目录含 24 个 STEP 文件，每根杆一个，文件名为杆件名；每个文件含一个实体，以毫米为单位，绘制于机体的参考姿态（腰部与头部取偏置角，足端位于站立目标点）。该目录是结构几何的唯一来源，本组件不提供替代的输入途径：

- 质量模型（`z_common/mass_model.py`）由实体的体积、质心与二阶矩乘以材料密度，得到各结构件的质量、质心与转动惯量。各实体固连于其所属连杆的局部坐标系，随连杆作刚体运动；MuJoCo 模型的质量性质由此而来。
- 本组件由同一实体量取梁截面（`z_common/rod_geometry.py`）：在杆长的 10%、50%、90% 处以垂直于杆轴的平面截取，得到面积、外半径与截面二阶矩。

梁模型要求每根杆为等截面的圆或同心圆环，截面形心位于杆轴上，实体恰好自一端节点延伸至另一端节点；不满足时程序报错并指明文件。质量模型不受此限制，可接受任意形状的实体。

现有的 24 根实心圆杆为占位几何，其半径取自早先按"质量 = 密度 × 外形尺寸 × 填充率"估算的结构件质量（连接杆取名义半径），不代表实际零件。圆杆的重写命令见第 8 节。

### 3.4 材料

材料由机体描述的 `build.structural_material` 选定，参数取自 `vendor/components/material/lists.md`。当前为糖槭（`sugar_maple`），数据来自 Wood Handbook（USDA Forest Products Laboratory，FPL-GTR-282，2021）第 5 章。

| 性质 | 数值 | 出处 |
| --- | --- | --- |
| 密度 | 706 kg/m³（比重 0.63 × 1.12） | 表 5-3a |
| 顺纹弹性模量（弯曲法） | 12.6 GPa | 表 5-3a |
| 泊松比 μLR | 0.424 | 表 5-2 |
| 抗弯强度（modulus of rupture） | 109 MPa | 表 5-3a |
| 顺纹抗压强度 | 54.0 MPa | 表 5-3a |
| 顺纹抗剪强度 | 16.1 MPa | 表 5-3a |
| 横纹抗压强度 | 10.1 MPa | 表 5-3a |

上述数值为含水率 12% 下无缺陷直纹小试件的树种平均值，变异系数为 16%（抗弯强度）与 22%（弹性模量）（表 5-6），不等同于设计许用值。模型仅使用顺纹弹性模量，即假设木纹沿杆长方向；材料按各向同性处理，剪切模量由此偏高（第 11 节第 8 项）。

## 4. 载荷映射

### 4.1 载荷组成

杆系按 snapshot 的节点位置置于该时刻的姿态，并施加两类载荷：

- **地面接触力。** 作用于承力节点；足端接触作用于 `<腿>_toe_endpoint`。接触点偏离节点时，附加接触力对节点的力矩。
- **惯性载荷。** 对每个质量 m，施加 m(g − a)，其中 g 为重力加速度，a 为该质量在该时刻的加速度。杆件质量按单元分配至单元节点；集中质量的力作用于其附着节点，并附加质心偏离节点所产生的力矩。

二者构成该时刻的达朗贝尔平衡力系，合力为零。质量取杆系模型的杆件质量与集中质量，即 MuJoCo 模型的质量；杆件质量与截面出自同一组 STEP 实体（第 3.3 节）。

### 4.2 关节力矩的处理

关节力矩不作为载荷施加。在刚性连接的杆系中，第 4.1 节的载荷在关节截面上产生的弯矩即为关节向子侧传递的力矩；另行施加力矩偶将使该力矩被重复计入。

关节传递力矩定义为子侧的惯性项与偏置项之和减去地面接触的广义力，并扣除关节 armature 项。armature 为执行器转子的转动惯量，加速转子所需的力矩不经过结构。下表为蹬地起始时刻左前腿与腰部的对照。

| 关节 | 执行器力矩 | MuJoCo 关节传递力矩 | 载荷对关节轴的力矩 |
| --- | --- | --- | --- |
| 腰俯仰 | 4.82 N·m | 3.40 N·m | 3.40 N·m |
| 髋俯仰 | 5.50 N·m | 4.02 N·m | 4.02 N·m |
| 膝 | −5.50 N·m | −5.80 N·m | −5.80 N·m |
| 趾 | −5.50 N·m | −3.74 N·m | −3.74 N·m |

执行器力矩与传递力矩之差来自并联弹簧、关节阻尼与转子惯量。

### 4.3 未纳入的载荷

- **自接触。** 机器人自身部件之间的接触尚无对应的载荷映射；snapshot 含此类接触时程序报错并终止。
- **绳张力。** 腱绳对腿杆产生轴向压力。起跳时趾绳张力约 550 N，在小腿当前截面（约 140 mm²）上约合 4 MPa。

## 5. 边界条件与求解方法

### 5.1 边界条件

躯干节点 `waist_yaw` 的六个自由度全部约束，其余节点自由。由于载荷自平衡，该约束仅承受直接作用于该节点的载荷与映射残差。位移均相对该节点定义。

### 5.2 准静态求解

OpenCourant 为显式动力学求解器。载荷在 `--ramp-ms`（默认 10 ms）内线性施加，保持至 `--duration-ms`（默认 60 ms），由 `/DYREL` 动态松弛衰减动态响应，结果取末帧。静力解与质量无关，故 deck 不含集中质量，以提高最低阶固有频率、缩短松弛时间。8 mm 网格在加载结束时最大应变已进入终值的 1% 以内。

收敛判据：末段十分之一时长内最大外缘应变的相对变化不超过 1%；不满足时程序报错。

### 5.3 数值稳定性

时间步长取节点稳定极限的 0.67 倍，`/DYREL` 参数取 β = 1、周期 5 ms。该取值由下列试验确定。

| 时间步长系数 | 松弛方式 | 结果 |
| --- | --- | --- |
| 0.9 | `/KEREL` | 结构稳定后能量缓慢增长；8 mm 网格于 150 ms 前发散，16 mm 网格于 80 ms 前发散 |
| 0.67 | `/KEREL` | 发散时间推迟，仍发散 |
| 0.9 | `/DYREL` | 8 mm 网格 300 ms 内稳定 |
| 0.67 | `/DYREL`（采用） | 8 mm 与 16 mm 网格、两个 snapshot 均在 300 ms 内稳定 |

`/KEREL` 仅在动能出现峰值时将速度置零，结构静止后不再提供阻尼；`/DYREL` 的阻尼持续存在。

隐式线性静力求解（`/IMPL/LINEAR`）在该 deck 上于首步发生段错误，未采用；原因未查明。

## 6. 验证

每个算例输出四项验证量。前三项仅依赖载荷映射，第四项依赖求解器。

| 验证量 | 检验对象 | 蹬地起始 | 落地 |
| --- | --- | --- | --- |
| 载荷合力的模 | 载荷的力平衡 | 2.9e-8 N | 1.7e-8 N |
| 载荷对约束节点的合力矩的模 | 载荷的力矩平衡 | 0.0005 N·m | 0.0019 N·m |
| 21 个关节上，载荷对关节轴的力矩与 MuJoCo 关节传递力矩的最大偏差 | 姿态、加速度、质量与接触力的映射 | 0.007 N·m（后髋外展） | 0.004 N·m（后髋外展） |
| 约束反力：求解器输出与静力预期 | 求解器解得的力平衡 | 105 N 与 105 N | 35.1 N 与 35.1 N |
| 约束反力矩：求解器输出与变形后姿态的静力预期 | 求解器解得的力矩平衡 | 2.251 N·m 与 2.251 N·m | 0.187 N·m 与 0.187 N·m |

第二项的余量来自杆件质量沿杆轴按线分布，未计其绕杆轴的转动惯量。第三项中关节力矩未作为输入，其一致性表明载荷映射既无遗漏亦无重复。

约束节点承受其余节点上全部载荷的合力与合力矩：反力为 −ΣFᵢ，反力矩为 −Σrᵢ × Fᵢ，rᵢ 为载荷作用点相对约束节点的位置。反力与作用点无关。反力矩取决于力臂：求解器在变形后的位置上求平衡，载荷随节点平移而方向不变，力臂由 rᵢ 变为 rᵢ + uᵢ（uᵢ 为节点位移），反力矩相应增加 −Σuᵢ × Fᵢ。按 snapshot 的未变形姿态计算，反力矩的预期为 0.607 N·m（蹬地起始）与 0.249 N·m（落地）；计入求解所得位移后为 2.251 N·m 与 0.187 N·m，与求解器输出一致。

蹬地起始时二者之差为 1.64 N·m，与关节传递力矩（约 4～6 N·m）同量级：5.63 mm 的变形对力矩平衡的影响不可忽略，此即第 11 节第 7 项所述效应的一个度量。

求解器的 `REAC` 时间历程为反力的时间积分；反力取其在稳定段的斜率。

## 7. 结果

### 7.1 起跳工况

条件：糖槭，第 3.3 节的 24 根实心圆杆，目标单元长度 8 mm；计算日期 2026-11-29。

| 项目 | 蹬地起始（驱动力矩峰值） | 落地（接触面合力峰值） |
| --- | --- | --- |
| 求解节点数／梁单元数 | 221／220 | 221／220 |
| Engine 循环数 | 76497 | 76497 |
| 最大位移（相对约束节点） | 5.63 mm（前足端） | 1.00 mm |
| 最大外缘正应力 | 33.8 MPa（后趾） | 30.5 MPa（后趾） |
| 最大外缘应变 | 2.68e-3 | 2.42e-3 |
| 正应力其次的构件 | 前小腿 27.1 MPa；前趾 26.6 MPa；头部铰座 26.0 MPa；后躯干 25.8 MPa | 后小腿 14.9 MPa；后躯干 6.4 MPa |
| 最大切应力 | 7.89 MPa（后髋横梁） | 1.59 MPa（后趾） |
| 切应力其次的构件 | 前髋横梁 6.11 MPa；前大腿 3.21 MPa | 后小腿 0.64 MPa；后髋横梁 0.44 MPa |

截面应力由梁截面内力按圆截面（实心或空心）计算（`opencourant_results.py`），r 为外半径：

- 外缘正应力 σ = F₁/A ± √(M₂² + M₃²)·r/I，取绝对值较大者；F₁ 为轴力，M₂、M₃ 为弯矩。应变为 σ/E。
- 切应力 τ = |M₁|·r/J + k·√(F₂² + F₃²)/A，其中 M₁ 为扭矩，J = 2I，F₂、F₃ 为剪力；k 为横向剪切的峰值系数，实心圆取 4/3，薄壁圆环趋于 2。扭转切应力的峰值位于外缘，横向剪切的峰值位于中性轴，二者之和为上界。

两处峰值可由解析式核对。后趾：趾关节传递力矩 4.88 N·m，趾杆半径 5.59 mm，截面惯性矩 764 mm⁴，M·r/I = 35.7 MPa；单元值取于单元中部，略低于关节处。后髋横梁：髋俯仰关节传递力矩 4.23 N·m 沿横梁轴线，对横梁为扭矩，半径 7.00 mm，J = 3771 mm⁴，T·r/J = 7.85 MPa。

最大位移为沿传力链累加的结果：各杆自身的弯曲挠度为毫米量级，上游杆件的转角使下游整体转动。

与材料强度的对照（结果文件的 `strength` 字段）：

| 应力 | 强度 | 蹬地起始 | 落地 |
| --- | --- | --- | --- |
| 最大外缘正应力 | 顺纹抗压强度 54.0 MPa（材料表的 `yield_strength_pa`） | 0.63 | 0.56 |
| 最大外缘正应力 | 抗弯强度 109 MPa（`ultimate_strength_pa`） | 0.31 | 0.28 |
| 最大切应力 | 顺纹抗剪强度 16.1 MPa（`shear_strength_pa`） | 0.49 | 0.10 |

该对照以顺纹受力与占位几何为前提，强度为树种平均值（第 3.4 节）。

### 7.2 网格收敛

蹬地起始 snapshot 在三种目标单元长度下的结果：

| 目标单元长度 | 梁单元数 | Engine 循环数 | 最大位移 | 最大外缘应力 |
| --- | --- | --- | --- | --- |
| 16 mm | 112 | 48392 | 5.6271 mm | 30.8 MPa |
| 8 mm | 220 | 76497 | 5.6273 mm | 33.8 MPa |
| 4 mm | 427 | 127904 | 5.6274 mm | 35.2 MPa |

位移对网格不敏感。应力随网格加密趋近关节处的解析值 35.7 MPa，原因是单元值取于单元中部。

## 8. 使用方法

安装（Linux x86_64，执行一次）：

```bash
bash ci/bootstrap.sh
```

该脚本下载 `ci/external-tools.toml` 锁定的 uv、OpenCourant 与 ParaView，校验 SHA256 后解压至 `.tools/`，初始化 `reference/ai4animationpy` 子模块，并执行 `uv sync --locked`。

| 用途 | 命令 |
| --- | --- |
| 仿真起跳，对两个 snapshot 建模、求解并绘图 | `uv run python -m src.components.c_fem.opencourant_snapshot --solve` |
| 仅生成 deck | `uv run python -m src.components.c_fem.opencourant_snapshot` |
| 交互查看结果（需图形界面） | `uv run python -m src.components.c_fem.pygame_opencourant_fem_viewer` |
| 网格收敛 | `uv run python -m src.components.c_fem.mesh_convergence` |
| 导出杆系（节点、杆件、集中质量） | `uv run python -m src.components.c_fem.rod_model --out-dir artifacts/fem/rod_model` |
| 求解器冒烟算例（无载荷整机梁 deck） | `uv run python -m src.components.c_fem.opencourant_deck --solve` |
| 重写指定杆件的 STEP 圆杆（外半径，或外半径与内半径，毫米） | `uv run python -m src.components.z_common.rod_geometry --set front_left_toe=6.5 --set front_left_lower=9,7` |
| 将全部杆件重写为同一半径的实心圆杆 | `uv run python -m src.components.z_common.rod_geometry --uniform-radius-mm 8` |

首条命令在 Fedora 上对两个 snapshot 合计耗时约 100 s，运行前无须加载环境文件。后两条命令写入机体描述所指的几何目录（`--dir` 可指定其他目录）；该目录变更后，质量模型、MuJoCo 模型与本组件的截面在下一次运行时一并更新。几何亦可由 CAD 软件直接编辑 STEP 文件。

`opencourant_snapshot` 的主要选项：

| 选项 | 含义 |
| --- | --- |
| `--snapshot PATH` | 指定已有 snapshot 文件，可重复；缺省时自行仿真起跳 |
| `--criterion` | `peak_actuator_torque`、`peak_contact_force` 或 `both`（默认） |
| `--target-element-length-mm` | 目标单元长度，默认 8 |
| `--ramp-ms`、`--duration-ms` | 加载时间与求解时长，默认 10 与 60 |
| `--result-view` | `map`（默认）、`3d`、`both`、`none` |
| `--opencourant-path` | 求解器路径；缺省依次取 `OPENCOURANT_PATH` 与 `.tools/opencourant` |

每个 snapshot 对应一个输出目录：

```text
artifacts/fem/snapshot/jump_peak_actuator_torque/
artifacts/fem/snapshot/jump_peak_contact_force/
  snapshot.json                       snapshot 副本
  geometry/                           本次所用 STEP 实体的副本
  opencourant_snapshot_case.yaml      算例参数、各杆截面与质量、载荷汇总、关节力矩验证
  snapshot_nodal_loads.csv            节点载荷
  fem_snapshot_0000.rad / _0001.rad   Starter 与 Engine 输入
  starter.log / engine.log / th_to_csv.log
  fem_snapshotT01.csv                 时间历程
  opencourant_snapshot_results.yaml   稳定状态结果
  opencourant_snapshot.gif / opencourant_snapshot_poster.png
```

查看器默认读取蹬地起始算例；落地算例以 `--run-dir artifacts/fem/snapshot/jump_peak_contact_force` 指定。梁单元按外缘应变着色（白色为零，红色为大），地面力以指向承力节点的箭头表示。按键：鼠标拖动旋转，滚轮缩放，空格暂停或播放，左右键逐帧，`m` 单元，`n` 关节节点，`s` 求解节点，`t` 地面力，`g` 网格线，`p` 截图，`h` 帮助，`q` 退出。

查看器由算例目录内的 snapshot 与 STEP 副本重建算例；该副本与当前几何目录不一致时报错，须以 `uv run python -m src.components.c_fem.opencourant_snapshot --solve` 重新求解。

错误处理：求解器缺失时，程序在写出任何文件之前终止并提示安装命令；Starter、Engine 或 TH-to-CSV 任一步失败时，后续步骤不执行，错误信息指向相应日志。

## 9. 求解器

### 9.1 版本与来源

求解器为 [OpenCourant](https://opencourant.org/)，即 OpenRadioss 的社区延续项目。Siemens 于 2026-10-01 终止 OpenRadioss 并删除其官方仓库；OpenCourant 由 Rocky Enterprise Software Foundation 孵化，自最后一份公开快照继续开发，许可证为 AGPLv3。deck 格式、关键字及 T01、H3D、A-file 输出沿用 Radioss 的格式。

版本、下载地址与 SHA256 仅在 `ci/external-tools.toml` 中锁定：

```text
OpenCourant tag: latest-20261011
archive: OpenCourant_linux64.zip
sha256: 6cb419677ca36d73acb96218cc0cf5e4f7d50494d9c7812ba27935e3c0f8ec94
commit: cb760c206e346eff12161a2268b134ef9d48a4ef
platform: Linux x86_64
```

`opencourant_solver.py` 依次按 `--opencourant-path`、`OPENCOURANT_PATH`、`.tools/opencourant` 定位求解器，并在子进程中设置求解器读取的 `RAD_CFG_PATH`、`RAD_H3D_PATH` 与 `LD_LIBRARY_PATH`。手动调用求解器前需执行 `source .tools/env.sh`。

### 9.2 求解器验证

**上游冒烟算例。** OpenCourant 源码树的 `qa-tests/miniqa/SMOKE_TEST`（`TWISBEAM`，Batoz 壳扭转梁）于 2026-11-29 以 `latest-20261011` 在 Fedora 上运行，结果与源码树的参考输出一致：

```text
Starter: 0 ERROR(S), 1 WARNING(S) (/IOFLAG unsupported field)
Engine: NORMAL TERMINATION
TOTAL NUMBER OF CYCLES: 16796 (reference: 16796)
cycle 16750: I-ENERGY 0.4376E-02, K-ENERGY 0.1240E-02, EXT-WORK 0.5737E-02 (reference: identical)
```

```bash
source .tools/env.sh
base=https://raw.githubusercontent.com/OpenCourant/OpenCourant/cb760c206e346eff12161a2268b134ef9d48a4ef/qa-tests/miniqa/SMOKE_TEST/data
mkdir -p artifacts/fem/twisbeam && cd artifacts/fem/twisbeam
for f in TWISBEAM_0000.rad TWISBEAM_0001.rad TWISBEAMD0B; do curl -L --fail -O "$base/$f"; done
starter_linux64_gf -i TWISBEAM_0000.rad -np 1
engine_linux64_gf -i TWISBEAM_0001.rad
th_to_csv_linux64_gf TWISBEAMT01
```

该模型的许可证为 CC BY-NC 4.0，不属于本仓库资产，不纳入版本管理。

**求解器更替对照。** 由 OpenRadioss `latest-20260728` 更替为 OpenCourant `latest-20261011` 时，以同一份整机梁 deck（含其后已删除的力矩偶载荷）在两个求解器上各运行一次：二者均为 0 错误、3233 个循环，200 个时间步 × 2000 列的时间历程逐值相同。OpenCourant 多输出一个全局变量，`th_to_csv` 将其标为 `NO NAME`；后处理按 `/TH` 组名与单元号匹配列，不受影响。

**本仓库冒烟算例。** `opencourant_deck --solve` 生成并求解无载荷、无约束的整机梁 deck，仅验证 deck 的生成与求解器的读入；该算例同时是 `ci/test_opencourant_solver.py` 的端到端测试。

原 OpenRadioss 的 tensile-test 算例已无法获取：2026-11-29 其 wiki 附件返回 404，wiki 页面需登录，OpenCourant 源码树中亦无该算例。

### 9.3 待完成的验证

计划以具有实验对照的断裂问题检验工具链，即意大利面受弯折断及随后的断裂级联。目前仅完成调研：

- 现有代码 [`aces-research/beamit`](https://github.com/aces-research/beamit) 为 Python 实现的梁有限元求解器，采用 DG-FEM 与内聚区模型，MIT 许可证，含 `released_spaghetti_fracture.py`。其默认算例能否使整根面条断为 3、4、5 段，尚未运行验证。
- 向 OpenCourant 移植时，弹性梁动力学可建立对应模型；保留 `beamit` 的拉力—弯矩耦合起裂、软化与卸载规律需要自定义连接模型。
- `/PROP/TYPE3` 的拉伸应变失效不能直接代表受弯外缘断裂；TYPE18 可考虑截面弯曲应变，其损伤机制与 `beamit` 不同。`beamit` 的 25 MPa 为有效内聚强度，不能直接作为材料抗拉强度。
- 建议的顺序为：弯曲波、单次断裂、断裂级联；比较段数、断裂位置、时间与段长分布，并检查网格与时间步长的收敛性。但是 OpenCourant 是否适合该问题就不知道了。

## 10. 实现与测试

| 文件 | 内容 |
| --- | --- |
| `opencourant_snapshot.py` | 姿态与载荷映射（第 4 节）、边界条件与求解设置（第 5 节）、验证量（第 6 节）、稳定状态结果与强度对照（第 7 节）、命令行入口 |
| `opencourant_results.py` | 时间历程的读取；由截面内力计算正应力、切应力与应变 |
| `opencourant_plot.py` | 应力图（GIF 与末帧图）的绘制 |
| `opencourant_deck.py` | 杆系至梁 deck：离散、截面与材料（第 3 节）；无载荷冒烟 deck |
| `opencourant_solver.py` | 求解器定位，Starter、Engine、TH-to-CSV 的串联执行 |
| `rod_model.py` | 由质量模型构造杆系并导出 |
| `mesh_convergence.py` | 网格收敛（第 7.2 节） |
| `pygame_opencourant_fem_viewer.py` | 交互查看 |
| `fem_tools/opencourant_whole_body_beam_dashboard.py` | 冒烟算例的 deck 与时间历程图 |
| `z_common/structure_geometry.py` | STEP 实体的读取：体积、质心、二阶矩；圆杆截面的量取与圆杆的写出 |
| `z_common/rod_geometry.py` | 各杆件的轴线、截面读取与圆杆重写命令（第 8 节） |

本组件依赖 `z_common`（几何、质量模型、杆系）与 b（snapshot），不依赖 a。

```bash
uv run python -m unittest ci/test_opencourant_snapshot.py ci/test_opencourant_deck.py ci/test_opencourant_solver.py ci/test_rod_geometry.py ci/test_rod_model.py ci/test_pygame_opencourant_fem_viewer.py
```

`ci/test_opencourant_snapshot.py` 将第 6 节的验证量设为断言：载荷合力的模小于 1e-6 N；21 个关节的力矩偏差均小于 0.1 N·m；求解后的约束反力、约束反力矩（力臂取变形后姿态）与静力预期各相差小于 2%。截面应力的换算以单位内力的解析值检验。`ci/test_rod_geometry.py` 检验几何来源：结构件质量等于密度乘以实体体积；实体随所属连杆作刚体运动，含质心偏离杆轴的情形；非圆截面、变截面、偏离杆轴、长度不符及文件缺失或多余时报错。依赖求解器的测试在求解器未安装时跳过并给出原因；CI 先安装求解器再执行测试。

## 11. 局限与后续工作

1. **几何。** 现有的实心圆杆为占位几何（第 3.3 节）。梁模型仅接受等截面的圆或圆环杆件。质量模型已可接受任意形状的 STEP 实体；对非杆状零件，本组件需以实体单元取代梁单元，并在接口节点处与相邻零件连接，该分析路径尚未实现。多杆桁架或盒形结构将弯曲转化为拉压，且引入闭环；此时内力在各杆间的分配取决于刚度，静定关系不再足以确定内力。
2. **分析范围。** 需求允许整机、覆盖峰值所对应的完整传力路径的局部模型，或二者并用；当前仅实现整机。局部模型的截断边界须表达被截去结构的作用。
3. **几何优化。** 几何变更至载荷更新的链路已贯通：STEP 实体 → 质量、质心、惯量 → MuJoCo 载荷 → 有限元分析。由应力结果反推几何变更的步骤仍由人工完成，自动优化尚未实现。
4. **运动种类。** 仅接入起跳。站立、静步与小跑在 b 中已有仿真，尚未配置 snapshot 记录。
5. **载荷。** 自接触与绳张力未纳入（第 4.3 节）。
6. **模型无法表征的失效。** 关节座、孔与连接处的局部强度，木材的横纹与剪切强度，疲劳与蠕变。
7. **刚体假设的反馈。** MuJoCo 将连杆视为刚体；5.63 mm 的结构柔度对起跳高度的影响未作估计。
8. **剪切模量。** 材料卡为各向同性弹性（`/MAT/ELAST`），剪切模量由 G = E/[2(1 + ν)] 得 4.42 GPa。木材为正交各向异性：Wood Handbook 表 5-1 给出糖槭的 G_LR/E_L = 0.111 与 G_LT/E_L = 0.063，即 1.40 GPa 与 0.79 GPa，模型取值为其 3.2 至 5.6 倍。杆系静定，截面内力与应力不受影响；受扭杆件（髋横梁等）的扭转变形以及各杆的横向剪切变形被相应低估，故第 7.1 节的位移为下界。修正途径为对梁的扭转与剪切刚度单独采用顺纹剪切模量。

在几何可信之后，分析拟回答的问题包括：整机弯曲与扭转变形，腰部与髋部传力路径的薄弱环节，受载后关节轴线与足端的偏移，以及应力集中的位置。可用的加强措施包括：调整壁厚、增设加强筋、修改圆角、移动开孔、变更材料或木纹方向、重新布置传力路径、替换标准件、调整执行器与电池的位置。每次变更后须执行第 3 项的循环。
