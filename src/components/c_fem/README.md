# c：FEM 结构分析

b 在 MuJoCo 里仿真一段运动，算出地面反力、各部分的加速度和关节力矩。c 取其中受力最重的时刻，回答一个问题：这一刻的载荷加在结构上，结构里的应力和变形有多大。

```text
b：MuJoCo 仿真一段运动（现在只接起跳）
        │  每段运动选两个时刻，各写一个 snapshot
        ▼
c：把杆系摆成 snapshot 的姿态
        │  加上地面力和每个质量的惯性载荷
        ▼
   OpenCourant 求出静力平衡
        │
        ▼
   每个梁单元的应力、每个节点的位移
```

这是顶层设计里载荷环的一段：MuJoCo 给出峰值载荷，FEM 据此确定截面与材料，质量和惯量再回到 MuJoCo。现在做到了前两步的第一个版本，回灌这一步还没有接上（第 11 节）。

本文按这个顺序写：选哪个时刻（第 1 节），结构怎样建模（第 2 节），载荷怎样加（第 3 节），怎样求解（第 4 节），怎样知道算对了（第 5 节），结果是什么（第 6、7 节），然后是命令、求解器、代码与未完成的事。

## 1. 分析哪个时刻

一段运动有上千个仿真步，c 不逐步分析。每段运动只取两个时刻，各叫一个 snapshot：

1. **关节侧驱动力矩峰值**。读 MuJoCo 的 `qfrc_actuator` 在被驱动转动关节上的值，在所有这些关节、所有时刻里取绝对值最大的那个时刻。这个值含传动关系的作用，表示执行器对关节的驱动力矩，不等于完整的关节反力。执行器顶在力矩上限时会有许多时刻并列，这时取各关节力矩绝对值之和最大的那一刻。
2. **接触面合力峰值**。同一个接触面上各接触点的力换到同一坐标系后求矢量和，在所有接触面、所有时刻里取合力最大的那个时刻。
3. 两个时刻相同时只保留一个 snapshot。

选时刻只用 MuJoCo 的输出，不在 FEA 之前另做失效风险预测或载荷估算。这两个峰值用来快速筛出工况，它们不保证就是应力最大的时刻，也不预先指认哪个部件最容易坏；这些由随后的 FEA 检验。

一个 snapshot 保存那一刻的完整状态：杆系每个节点的位置和加速度、每个集中质量的位置和加速度、每个接触面的合力、每个关节的力矩。字段定义和选取的实现在 b 的 `fem_snapshot.py`，说明见 [b 的 README](../b_mujoco_sim/README.md) 第 6.1 节。

起跳的两个 snapshot：

| 判据 | 时刻 | 峰值 | 位置 | 着地的脚 |
| --- | --- | --- | --- | --- |
| 驱动力矩峰值 | 1.402 s，蹬地的第一步 | 5.50 N·m，多个关节并列 | `front_left_toe_bend` | 四只，每只 112.6–116.7 N |
| 接触面合力峰值 | 1.746 s，落地 | 130.5 N | `rear_right_foot_contact` | 两只后脚，各 130.5 N |

蹬地那一刻四只脚合计约 460 N，是体重 27.6 N 的 16 倍多。

## 2. 结构怎样建模

### 2.1 杆系

整只机器人抽象成一张连通的杆系图：25 个节点、24 根直杆。节点是关节和端点（腰的两个关节、前后躯干中点、每条腿的髋、膝、趾关节和足端、头部的铰点和爪尖），杆是它们之间的连杆。这张图定义在 `z_common/rod_graph.py`，MuJoCo 模型的几何和 FEM 用的是同一张图，所以两边的节点一一对应。

质量分成两种：

- 杆件自身的质量：质量模型里的结构件，沿所属的杆均匀分布。
- 集中质量：执行器、电池、电子件、足垫，各有自己的质心位置，挂在离它最近的节点上。

杆件在关节处是刚接的。真实的关节能转动，但在 snapshot 那一刻，关节靠执行器、弹簧和限位传递着确定的力矩，对结构来说这一刻它等同于一个传力的刚性连接（第 3.2 节）。

### 2.2 梁单元

每根杆切成若干个 OpenCourant 的 `/BEAM` 梁单元（`/PROP/TYPE3`），默认目标长度 8 mm，整机约 220 个单元。梁单元能承受轴力、弯矩和扭矩。

### 2.3 截面：目前是占位

每根杆的截面是一根实心圆杆，面积由这根杆的质量反推：面积 = 质量 / (密度 × 长度)。质量模型里没有质量的连接杆（如髋横梁）取各自的名义半径。

这个截面不代表真实零件。真实的躯干是盒形壳体，同样的质量做成薄壁大截面，抗弯能力比实心圆杆高一个数量级以上。所以现在的应力和位移只能当作"单杆模型"的结果，用来打通流程和比较工况，不能当作设计结论。`--uniform-radius-mm` 可以改用统一半径做对照。

### 2.4 材料

材料由机体描述的 `build.structural_material` 选定，参数从 `vendor/components/material/lists.md` 读取。现为糖槭 `sugar_maple`：

| 性质 | 数值 | 出处 |
| --- | --- | --- |
| 密度 | 706 kg/m³（比重 0.63 × 1.12） | Wood Handbook FPL-GTR-282 表 5-3a |
| 弹性模量（顺纹，弯曲测得） | 12.6 GPa | 表 5-3a |
| 泊松比 μLR | 0.424 | 表 5-2 |
| 抗弯强度 | 109 MPa | 表 5-3a |
| 顺纹抗压强度 | 54.0 MPa | 表 5-3a |
| 横纹抗压强度 | 10.1 MPa | 表 5-3a |

这些是无缺陷直纹小试件在 12% 含水率下的树种平均值，不是设计许用值。木材顺纹与横纹的性能相差一个数量级；杆系模型只用顺纹的弹性模量，等于假定木纹沿杆长方向。孔、螺钉和关节座附近的横纹与剪切强度，杆系模型看不到。

## 3. 载荷怎样加

### 3.1 两类载荷

杆系先按 snapshot 摆成那一刻的姿态，然后加两类载荷：

- **地面接触力**。加在承力的节点上；足端的接触加在 `<腿>_toe_endpoint`。接触点不在节点上时，带上接触力对节点的力矩。
- **每个质量的惯性载荷**：质量 ×（重力加速度 − 这个质量的实际加速度）。静止时它就是重力；机体被地面猛推向上时，它比重力大得多，方向与加速度相反。杆件的质量沿杆分到各单元节点上；集中质量的力加在它所挂的节点上，并带上质心偏离节点产生的力矩。

这两类载荷合在一起是那一刻的达朗贝尔平衡力系：地面力的合力等于总质量乘以质心加速度（扣除重力），所以整组载荷的合力为零。

质量取杆系自己的杆件质量和集中质量，它们就是 MuJoCo 模型的质量。因此载荷与第 2.3 节选什么截面无关，换截面不必重算载荷。

### 3.2 为什么不加关节力矩

关节力矩不作为载荷施加。杆系在关节处刚接，上面两类载荷已经在关节截面上产生了一个弯矩，它正好等于关节向子侧传递的力矩。再加一份力矩偶，会把同一个力矩算两遍。

以蹬地时刻的左前腿为例，下表右列是只由地面力和惯性载荷推出的关节截面力矩，中列是 MuJoCo 里关节实际传递的力矩：

| 关节 | 执行器力矩 | MuJoCo 的关节传递力矩 | 由 FEM 载荷对关节轴求矩 |
| --- | --- | --- | --- |
| 腰俯仰 | 4.83 N·m | 3.41 N·m | 3.41 N·m |
| 髋俯仰 | 5.50 N·m | 4.02 N·m | 4.03 N·m |
| 膝 | −5.50 N·m | −5.80 N·m | −5.80 N·m |
| 趾 | −5.50 N·m | −3.73 N·m | −3.74 N·m |

执行器力矩与传递力矩不相等，是因为两者之间还隔着并联弹簧、关节阻尼，以及加速执行器转子本身所需的力矩；转子的那一份不经过结构。

### 3.3 目前不处理的载荷

- 机器人自身部件之间的接触。snapshot 里出现这种接触时，命令报错停止。
- 绳张力。腱绳把执行器端和关节端相互拉紧，对腿杆是轴向压力；起跳时趾绳约 550 N，在小腿现用的截面（约 140 mm²）上约合 4 MPa，暂不纳入。

## 4. 怎样求解

### 4.1 固定一个节点

躯干上的 `waist_yaw` 节点六个自由度全部固定，其余节点自由。载荷本身是平衡的，这个固定点只是让求解有一个参考；它承受的只有直接加在它自己身上的那部分载荷，以及载荷映射的残差。位移都是相对这个节点而言的。

### 4.2 把动力学求解器当静力求解器用

OpenCourant 是显式动力学求解器。静力解这样得到：载荷在 `--ramp-ms`（默认 10 ms）内线性加到位，保持到 `--duration-ms`（默认 60 ms），用 `/DYREL` 动态松弛把振动衰减掉，取最后一帧。8 mm 网格在加载结束时（10 ms）最大应变就已落在最终值的 1% 以内。

静力解与质量无关，所以 deck 里不放集中质量。这样结构的最低阶频率更高，衰减得更快。

最后十分之一时长内，最大外缘应变的变化超过 1% 时，命令判定为未收敛并报错。

### 4.3 时间步长与阻尼的取法

时间步长取节点稳定极限的 0.67 倍，阻尼用 `/DYREL`（β = 1，周期 5 ms）。这两项是试出来的：

| 设置 | 现象 |
| --- | --- |
| 0.9 倍步长，`/KEREL` 动能松弛 | 结构稳定之后缓慢积累能量，8 mm 网格在 150 ms 前发散，16 mm 网格在 80 ms 前发散 |
| 0.67 倍步长，`/KEREL` | 仍然发散，只是更晚 |
| 0.9 倍步长，`/DYREL` | 8 mm 网格稳定到 300 ms |
| 0.67 倍步长，`/DYREL`（现用） | 8 mm 和 16 mm 网格、两个 snapshot 都稳定到 300 ms |

`/KEREL` 在动能出现峰值时把速度清零，结构静止后就不再提供阻尼，挡不住缓慢增长的数值不稳定；`/DYREL` 的阻尼一直存在。

OpenCourant 的隐式静力求解（`/IMPL/LINEAR`）在这个 deck 上会在第一步出现段错误，没有采用。

## 5. 怎样知道算对了

每个算例写出四项校验。前三项只检查载荷，与求解器无关；第四项检查求解器。

| 校验 | 它检查什么 | 蹬地时刻 | 落地时刻 |
| --- | --- | --- | --- |
| 载荷合力 | 全部节点载荷之和应为零 | 2.7e-8 N | 2.6e-8 N |
| 载荷对固定点的合力矩 | 应接近零；余量来自集中质量被当作质点、不带自身的转动惯量 | 0.025 N·m | 0.018 N·m |
| 关节传递力矩：FEM 载荷对关节轴求矩，对比 MuJoCo；21 个关节里的最大偏差 | 姿态、加速度、质量、接触力的映射是否都对 | 0.023 N·m（后膝，3.81 对 3.83） | 0.009 N·m（后膝） |
| 固定点反力：求解器输出，对比按静力算出的预期 | 求解器是否解出了这组载荷的平衡 | 106 N 对 106 N | 43.5 N 对 43.5 N |

第三项是最有分量的一项：关节力矩没有作为载荷输入，FEM 的载荷却能在 21 个关节上各自还原出 MuJoCo 的力矩，说明整套映射没有遗漏，也没有重复。

固定点的反力矩，求解器给出 2.21 N·m，按 snapshot 原姿态的静力预期是 0.58 N·m（蹬地时刻）。差值来自结构自身变形了几毫米，各个力的力臂随之改变。这个差值可以当作一个提示：它越大，说明变形越偏离 snapshot 的姿态。用 PLA 参数试算时结构变形 200 mm，这个差值达到 59 N·m。

求解器的 `REAC` 时间历程是反力对时间的积分，反力取它在稳定段的斜率。

## 6. 结果

2026-11-29，糖槭，占位截面，8 mm 网格：

| 项目 | 蹬地时刻（驱动力矩峰值） | 落地时刻（接触面合力峰值） |
| --- | --- | --- |
| 求解节点／梁单元 | 221／220 | 219／218 |
| Engine | 正常结束，76497 个循环 | 正常结束，76497 个循环 |
| 最大位移（相对固定点） | 5.62 mm，在前脚足端 | 2.23 mm |
| 最大外缘应力 | 33.7 MPa，后趾 | 33.8 MPa，后趾 |
| 最大外缘应变 | 2.68e-3 | 2.69e-3 |
| 其后的构件 | 前小腿 27.1 MPa，前趾 26.6 MPa，后躯干 25.6 MPa | 后小腿 19.8 MPa，后大腿 6.6 MPa |

怎样读这些数：

- **外缘应力**是梁截面最外层的应力，由梁的截面内力换算：`sigma = F1/A ± M·r/I`，`F1` 是轴力，`M` 是弯矩。应变是应力除以弹性模量。
- **位移是累加的**。5.62 mm 是前脚足端相对腰部固定点的位移。每根杆自身只弯一两毫米，但前面的杆转过一个角度，后面整条链都跟着转，越到末端越大。
- **后趾的 33.7 MPa 可以手算核对**：趾关节传递力矩 4.87 N·m，趾杆半径 5.59 mm，惯性矩 764 mm⁴，`M·r/I` 为 35.7 MPa；单元上的值取在单元中部，比关节处略低。
- **与强度比较**：33.7 MPa 低于糖槭的抗弯强度 109 MPa 和顺纹抗压强度 54 MPa。这只对顺纹受弯成立，而且截面是占位的（第 2.3、2.4 节）。

## 7. 网格收敛

同一个 snapshot（蹬地时刻）按三种单元长度各求解一次：

| 目标单元长度 | 梁单元数 | Engine 循环数 | 最大位移 | 最大外缘应力 |
| --- | --- | --- | --- | --- |
| 16 mm | 112 | 48392 | 5.6194 mm | 30.8 MPa |
| 8 mm | 220 | 76497 | 5.6197 mm | 33.7 MPa |
| 4 mm | 428 | 127905 | 5.6197 mm | 35.2 MPa |

位移对网格不敏感。应力随网格加密趋近关节处的 35.7 MPa，因为单元越短，单元中部离关节越近。

## 8. 命令

安装，只需一次（Linux x86_64）：

```bash
bash ci/bootstrap.sh
```

它下载 `ci/external-tools.toml` 锁定的 uv、OpenCourant、ParaView，逐个校验 SHA256 后解压到 `.tools/`，初始化 `reference/ai4animationpy` 子模块，执行 `uv sync --locked`。

| 做什么 | 命令 |
| --- | --- |
| 仿真起跳，对两个 snapshot 建模、求解、出图 | `uv run python -m src.components.c_fem.opencourant_snapshot --solve` |
| 只生成 deck，不求解 | `uv run python -m src.components.c_fem.opencourant_snapshot` |
| 交互查看求解结果（需要图形界面） | `uv run python -m src.components.c_fem.pygame_opencourant_fem_viewer` |
| 网格收敛（第 7 节） | `uv run python -m src.components.c_fem.mesh_convergence` |
| 只导出杆系（节点、杆件、集中质量的 CSV） | `uv run python -m src.components.c_fem.rod_model --out-dir artifacts/fem/rod_model` |
| 求解器冒烟：无载荷的整机梁 deck | `uv run python -m src.components.c_fem.opencourant_deck --solve` |

第一条命令在 Fedora 上两个 snapshot 合计约 75 秒。运行不需要先 `source` 任何环境文件。

`opencourant_snapshot` 的选项：

| 选项 | 作用 |
| --- | --- |
| `--snapshot PATH` | 用已有的 snapshot 文件，可重复；不给时自己仿真起跳 |
| `--criterion` | `peak_actuator_torque`、`peak_contact_force` 或 `both`（默认） |
| `--target-element-length-mm` | 目标单元长度，默认 8 |
| `--uniform-radius-mm` | 所有杆用同一半径，替代按质量反推的截面 |
| `--ramp-ms`、`--duration-ms` | 加载时间与求解总时长，默认 10 和 60 |
| `--result-view` | `map`（默认，侧视与俯视应力图）、`3d`、`both`、`none` |
| `--opencourant-path` | 求解器位置；默认先读 `OPENCOURANT_PATH`，再用 `.tools/opencourant` |

每个 snapshot 一个输出目录：

```text
artifacts/fem/snapshot/jump_peak_actuator_torque/
artifacts/fem/snapshot/jump_peak_contact_force/
  snapshot.json                       b 写出的 snapshot 的副本
  opencourant_snapshot_case.yaml      算例参数、载荷汇总、关节力矩校验
  snapshot_nodal_loads.csv            每个节点上的力和力矩
  fem_snapshot_0000.rad / _0001.rad   Starter 与 Engine 的输入
  starter.log / engine.log / th_to_csv.log
  fem_snapshotT01.csv                 时间历程
  opencourant_snapshot_results.yaml   稳定状态的结果
  opencourant_snapshot.gif / opencourant_snapshot_poster.png
```

viewer 默认打开蹬地时刻；看落地时刻加 `--run-dir artifacts/fem/snapshot/jump_peak_contact_force`。每个梁单元画成一条按外缘应变着色的线，白色为零，越红越大；地面力画成指向承力节点的橙色箭头。

```text
鼠标拖动：旋转      滚轮：缩放        空格：暂停／播放
左／右：逐帧        Home／End：首／末帧
m：网格单元   n：关节节点   s：求解节点   t：地面力   g：网格线
p：截图       h：帮助       q／Esc：退出
```

出错时命令直接报错停止，不带着错误继续：找不到求解器时在写出任何文件之前停下，并提示运行 `bash ci/bootstrap.sh`；Starter、Engine 或 TH-to-CSV 任一步失败，后续步骤不再执行，错误信息指向对应的日志。

## 9. 求解器

### 9.1 OpenCourant

求解器是 [OpenCourant](https://opencourant.org/)，OpenRadioss 的社区延续项目。Siemens 于 2026-10-01 终止 OpenRadioss 并删除了官方仓库；OpenCourant 由 Rocky Enterprise Software Foundation 孵化，从最后一份公开快照继续开发，许可证为 AGPLv3。deck 的格式、`/BEAM` 等关键字、T01、H3D 和 A-file 输出都沿用 Radioss 的格式。

版本、下载地址和 SHA256 只在 `ci/external-tools.toml` 一处锁定：

```text
OpenCourant tag: latest-20261011
archive: OpenCourant_linux64.zip
sha256: 6cb419677ca36d73acb96218cc0cf5e4f7d50494d9c7812ba27935e3c0f8ec94
commit: cb760c206e346eff12161a2268b134ef9d48a4ef
platform: Linux x86_64
```

`opencourant_solver.py` 按 `--opencourant-path`、环境变量 `OPENCOURANT_PATH`、`.tools/opencourant` 的顺序定位求解器，并在子进程里设置求解器二进制读取的 `RAD_CFG_PATH`、`RAD_H3D_PATH` 和 `LD_LIBRARY_PATH`。要手动调用 `starter_linux64_gf`、`engine_linux64_gf`，先 `source .tools/env.sh`。

### 9.2 求解器本身验证过什么

**上游自带的冒烟算例**。OpenCourant 源码树里的 `qa-tests/miniqa/SMOKE_TEST`（`TWISBEAM`，Batoz 壳扭转梁），2026-11-29 用 `latest-20261011` 在 Fedora 上运行，与源码树里的参考输出一致：

```text
Starter: 0 ERROR(S), 1 WARNING(S) (/IOFLAG unsupported field)
Engine: NORMAL TERMINATION
TOTAL NUMBER OF CYCLES: 16796 (reference: 16796)
cycle 16750: I-ENERGY 0.4376E-02, K-ENERGY 0.1240E-02, EXT-WORK 0.5737E-02 (reference: identical)
```

复现方式：

```bash
source .tools/env.sh
base=https://raw.githubusercontent.com/OpenCourant/OpenCourant/cb760c206e346eff12161a2268b134ef9d48a4ef/qa-tests/miniqa/SMOKE_TEST/data
mkdir -p artifacts/fem/twisbeam && cd artifacts/fem/twisbeam
for f in TWISBEAM_0000.rad TWISBEAM_0001.rad TWISBEAMD0B; do curl -L --fail -O "$base/$f"; done
starter_linux64_gf -i TWISBEAM_0000.rad -np 1
engine_linux64_gf -i TWISBEAM_0001.rad
th_to_csv_linux64_gf TWISBEAMT01
```

这个模型的文件头声明许可证为 `CC BY-NC 4.0`，不属于本仓库资产，不提交进仓库。

**从 OpenRadioss 切换时的对照**。从 OpenRadioss `latest-20260728` 换到 OpenCourant `latest-20261011` 时，用当时的同一份整机梁 deck（带着后来已删除的力矩偶载荷）在两个求解器上各运行一次：两边都是 0 错误、3233 个循环，200 个时间步 × 2000 列的时间历程逐值相同。唯一的差别是 OpenCourant 多写一个全局变量，`th_to_csv` 把它标成 `NO NAME`；后处理按 `/TH` 组名和单元号匹配列，不受影响。

**本仓库的冒烟算例**。`opencourant_deck --solve` 生成一份没有载荷、没有约束的整机梁 deck 并求解，只证明 deck 能生成、求解器能接收。它也是 `ci/test_opencourant_solver.py` 里的端到端测试。

原 OpenRadioss 的 tensile-test 入门算例已经拿不到：2026-11-29 它的 wiki 附件返回 404，wiki 页面需要登录，OpenCourant 源码树里也没有。

### 9.3 还没做的求解器验证

打算用一个有实验可对照的断裂问题检验工具链：意大利面受弯折断及其后的断裂级联。目前只做了调研：

- 找到的现成代码是 [`aces-research/beamit`](https://github.com/aces-research/beamit)，Python 写的专用梁有限元求解器，用 DG-FEM 加内聚区模型，MIT 许可证。仓库里有 `released_spaghetti_fracture.py`，模拟预弯的梁释放一端后弯曲波引发后续断裂。它的默认算例能不能让整根面条断成 3、4、5 段，没有验证过。
- 移植到 OpenCourant：弹性梁动力学可以建立对应的模型；要完整保留 `beamit` 的拉力—弯矩耦合起裂、软化和卸载规律，需要自定义连接模型。
- 已知的差异：`/PROP/TYPE3` 的拉伸应变失效不能直接代表受弯外缘断裂；TYPE18 能考虑截面弯曲应变，但损伤机制与 `beamit` 不同。`beamit` 的 25 MPa 是有效内聚强度，不能直接填成普通的材料抗拉强度。
- OpenCourant 是不是这个问题的合适工具，就不知道了。建议先用 `beamit` 建立基准，顺序是先验证弯曲波，再验证单次断裂，再验证断裂级联，同时比较段数、断裂位置、时间和段长分布，并检查网格与时间步长的收敛。

## 10. 代码与测试

| 文件 | 内容 |
| --- | --- |
| `opencourant_snapshot.py` | snapshot 到 deck 的全过程：摆姿态、载荷（第 3 节）、边界与求解设置（第 4 节）、校验（第 5 节）、结果读取与出图（第 6 节） |
| `opencourant_deck.py` | 杆系到梁 deck：切单元、截面、材料（第 2 节）；无载荷的冒烟 deck |
| `opencourant_solver.py` | 定位求解器，串联 Starter、Engine、TH-to-CSV |
| `rod_model.py` | 从质量模型构造杆系，导出 CSV |
| `mesh_convergence.py` | 网格收敛（第 7 节） |
| `pygame_opencourant_fem_viewer.py` | 交互查看 |
| `fem_tools/opencourant_whole_body_beam_dashboard.py` | 把冒烟算例的 deck 和时间历程画成一张图 |

c 依赖 `z_common`（杆系、质量模型）和 b（snapshot），不依赖 a。

```bash
uv run python -m unittest ci/test_opencourant_snapshot.py ci/test_opencourant_deck.py ci/test_opencourant_solver.py ci/test_rod_model.py ci/test_pygame_opencourant_fem_viewer.py
```

`ci/test_opencourant_snapshot.py` 把第 5 节的校验设成了断言：载荷合力小于 1e-6 N，21 个关节的力矩偏差都小于 0.1 N·m，求解后的固定点反力与预期相差不到 2%。需要求解器的测试在求解器没装时会跳过并说明原因；CI 总是先安装再测试。

## 11. 还没做的事

按离可用结论的远近排列：

1. **真实截面**。现在的实心圆杆是占位（第 2.3 节）。有了结构设计之后，截面要取真实的外形和壁厚；多杆的桁架或盒形结构把弯曲变成拉压，刚度和承载都会高得多。到那时杆系有了闭环，各杆之间怎样分力取决于刚度，才真正需要 FEM 来解。
2. **局部分析**。要求里允许三种范围：整机、覆盖峰值对应的整条传力路径的局部模型、两者都做。现在只有整机。局部模型的截断边界要能表达被截去的那部分结构的作用。
3. **质量回灌**。截面或材料改了，质量、质心和惯量跟着变，MuJoCo 的载荷也会变。这个循环还没有接上：

   ```text
   FEM 的应力与变形 → 改截面或材料 → 更新质量、质心、惯量 → MuJoCo 重算载荷 → 再做 FEM
   ```

4. **更多运动**。只接了起跳。站立、静步、小跑在 b 里已有仿真，接进来要给它们各配一个 snapshot 记录器。
5. **目前不处理的载荷**：自身部件之间的接触、绳张力（第 3.3 节）。
6. **杆系看不到的破坏**：关节座、孔和连接处的局部强度，木材的横纹与剪切，疲劳与蠕变。

有了可信的应力和变形之后，FEM 要回答的是这些问题：整机的弯曲和扭转变形、腰部和髋部的传力路径是否薄弱、关节轴线受载后偏了多少、足端受载后偏了多少、应力集中在哪里。可用的加强手段：改壁厚、加筋、改圆角、挪孔、改材料或木纹方向、重新安排传力路径、换标准件、调整执行器和电池的位置。每次加强之后都要走一遍上面第 3 条的循环。
