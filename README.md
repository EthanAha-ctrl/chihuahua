# chihuahua

https://chiwuawua.com/

This repo is trying to build a loop, co-optimize geometry, material, actuator, transmission, elastic element, controller for a single set of goals: small set of action tasks (3K tasks). With the design, we'll able to build up a quadrupedal robot。

The loop will be:

- Design level: one design vector $`d`$, actuator selection from component list + geometry + transmission + elastic element
  - Controller: design-conditioned RL control with few human-labeling, Mujoco. Retrained every round starting from the previous round's policy, reused across candidate designs within a round
  - Load loop: MuJoCo peak loads, FEM/FEA sizing of wall thickness / material / local topology, mass and inertia fed back to MuJoCo

With that we'll be able to get an quadrupedal robot that is highly optimized for `wild survival` which is defined by the 3K tasks.

![单片段跟踪回放](docs/d3_single_clip_tracking.gif)

图 1　第 500 次迭代的策略跟踪 `D1_007_KAN01_001` 的前 7 s。不透明的机体为仿真，半透明绿色的机体为参考。

To make it happen, the project comes in two phases.

## Phase 1, proof of concept

Get parts ready:

- a. Basic motion with given geometry;
- b. Mujoco sim with gravity and landing plane. The model carries an IMU on each leg and on the head (nose), and outputs their angular velocity and linear acceleration;
- c. FEM/FEA on snapshots selected from MuJoCo joint-side actuation torque and contact-surface resultant force peaks; whole-body, local load-path, or both. The assumption is that when joint torque reaches maximum, the articulation takes the max force. Each IMU enters as a lumped mass at its attachment node.
- d. Human controlled motion annotation with Scuf Omega Wireless PlayStation joystick. The IMU readings from b are part of the robot state recorded in the annotated experience.
- e. Task definition. Reward definition. RL framework. The IMU readings from b are a state input of the policy.
- f. Inference engine trial compile. Before the Hailo-8 hardware arrives, compile the image embedding backbone with the Hailo Dataflow Compiler on an x86 host, and check parser success, context count, and post-quantization accuracy. Hailo-8 exposes no low-level programming interface and does not support custom operators, so an operator the compiler rejects cannot be patched by hand; the network has to be changed or split onto the host CPU. See [inference engine selection](vendor/components/ai_board/inference_engine_selection.md).
- g. Tactile sensor. Sensor selection, placement, and its contact model in MuJoCo.
- h. E-nose sensor. Sensor selection, placement, and the odor field and sensor response model for simulation.
- i. Omnidirectional microphone array. ST BlueCoin (STEVAL-BCNKT01V1) with four digital MEMS microphones; it reports the direction of a human voice as one of four quadrants. See [electronics list](vendor/components/electronics/lists.md).
- j. CAN board bringup. mjbots pi3hat r4.5 stacked on the 40-pin header of the Radxa Dragon Q8B, whose two SPI buses sit on the pins the pi3hat uses. The pi3hat host library drives Broadcom registers directly; port its hardware layer to the kernel `spidev` and GPIO character device interfaces, check the logic level and the 5 V pins of the header, then verify the SPI timing with a logic analyzer and measure the CAN cycle time and jitter. See [AI board list](vendor/components/ai_board/lists.md).
- k. Stereo camera bringup. A custom stereo camera board on the 50-pin board-to-board connector of the Q8B, which carries one 4-lane CSI-2 port. The board holds two Sony IMX577 on a shared clock with XVS and XHS tied together, a Lattice CrossLink-NX FPGA that aggregates the two CSI-2 streams into one by virtual channel, and a Bosch IMU. Develop the FPGA bitstream from the Lattice virtual channel aggregation reference design on the LIFCL-40-EVN evaluation board and fix the pin assignment before the board is laid out; bring up the IMX577 sensor driver, write the device tree overlay, split the two virtual channels in the camera subsystem of the SC8280XP, run the libcamera software ISP, and calibrate the stereo pair with the IMU. Until the board exists, bring up with two off-the-shelf USB 3 Bayer raw cameras. See [camera selection](vendor/components/electronics/camera_selection.md).
- l. TPU training. Study training on Google TPUs (Tensor Processing Units): whether the training workloads of this project can run on them, and at what cost and speed compared with GPUs.
- m. Ultra low latency video transmission. See [video transmission list](vendor/components/video_transmission/lists.md).
- n. Hardware HEIC encoding. Encode every frame of the video stream as a HEIC image, that is an intra-only HEVC frame at constant quality, with the hardware video encoder of the Snapdragon 8cx Gen 3 on the Q8B. The mainline Venus driver exposes this as the constant-quality bitrate mode of its HEVC encoder. Whether the kernel of the Q8B provides this path has not been checked.
- o. Language models on the Hexagon NPU. Run small language models (Gemma 3 270M, LFM2.5-230M and Qwen2.5-0.5B) and an audio encoder on the Hexagon v68 NPU of a Qualcomm board through QNN, while leaving the CPU to the cerebellum MLP. Six parts: o1 profiling of tokens per second and time to first token, o2 moving the CPU load to the Adreno GPU, o3 an audio feature extractor such as the Whisper encoder, o4 a PyTorch or ONNX replica of the deployed model for quantization-aware training, o5 pretraining the models again on that replica, o6 two models of about 200M parameters deployed together. See [component o](src/components/o_hexagon_llm_profiling/README.md).
- p. Integer replica of the image embedding backbone, a modified `regnetx_1.6gf`, as it runs on the Hailo-8. Reimplement the quantized integer model that the Hailo-8 executes, with exactly the same structure, in PyTorch, `torch.fx` or ONNX, whichever form fits, so that it runs on an NVIDIA GPU. The replica is then trained with our own parameters while the structure stays unchanged, so that the trained model deploys to the Hailo-8. The method was established on `fastvit_sa12`, whose compiled model comes from f.

Hardware on order, as of 2026-12-06. Selection and open items are in the [AI board list](vendor/components/ai_board/lists.md):

| 部件 | 数量 | 状态 |
| --- | --- | --- |
| Radxa Dragon Q8B | 1 | 已下单 |
| Hailo-8 M.2 模组 HM218B1C2LAE | 2 | 已下单 |
| mjbots pi3hat r4.5 | 1 | 已下单 |

## Phase 2, the loop

### 2.1 Design vector

Actuator 与 geometry 位于同一个设计层. 设计向量 $`d`$ 取 [docs/reference](docs/reference) 中各论文所优化硬件变量的并集:

| 变量组 | 内容 | 类型 | 来源 |
| --- | --- | --- | --- |
| Actuator 选型 | 13 个槽位各从 Actuator List 选一个总成型号, 减速比随型号确定. 前肢 `hip_ab` / `hip_pitch` / `knee_bend` / `toe_bend`; 后肢同四个; 躯干 `waist_yaw` / `waist_pitch` / `neck_yaw` / `neck_pitch` / `head_claw` | 离散, 目录 | Dinev, Meta-RL |
| 腿部几何 | 前肢, 后肢各三段长度 (upper, lower, 趾段); 腿安装点位置 | 连续 | Dinev, Ha 2018, Schaff, David Ha, Meta-RL, Dogger |
| 躯干与布局 | 前后躯干长度, 宽度; 腰关节间距; 颈长; 头爪尺寸; 电池与电子部件位置 | 连续 | Dinev |
| 传动 | 执行器安装点, 力臂, 连杆机构尺寸 | 连续 | Ha 2018 |
| 并联弹性元件 | 装在 `knee_bend`, 与电机并联, 沿用 ANYmal PEA 的布置; 前肢, 后肢各一组. 弹簧刚度, 平衡位置, engagement offset | 连续 | ANYmal PEA, Dogger |
| 椭圆变矩凹轮 | 装在 `knee_bend`, 弹簧经钢丝绕过凹轮, 沿用 ANYmal PEA 的布置; 前肢, 后肢各一组. 长短轴 $`a, b`$, 初始角 $`\phi_0`$ | 连续 | ANYmal PEA |
| 关节属性 | 关节角度限位 | 连续 | DERL |

对称性: 左右一致, 前后肢分开. 腿部各变量组在前肢, 后肢各有一份独立取值; 躯干关节 (腰, 颈, 头爪) 各一份. 整机 21 个执行器: 每腿 4 个, 躯干 5 个.

并集中有两类变量不进入 $`d`$:

- 身体拓扑 (肢体数量, 关节数量; Sims, DERL): 固定为四足. 设计条件 controller 要求所有候选设计共享同一状态空间与动作空间.
- 结构拓扑与材料分配 (COSMIC): 归入载荷回路的结构变量 $`s`$, 包括壁厚, 材料, 局部拓扑. 它们只通过质量和惯量影响 controller.

目录选型不做连续松弛. 每个 actuator 型号由其物理参数表示 (质量, 转子惯量, 减速比, 力矩上限, 转速上限, 电机常数), Actuator List 中的型号是该参数空间里的真实点. 设计域 $`\mathcal{D}`$ 覆盖整个 Actuator List 的参数范围, 设计层直接评价真实型号, 混合执行器不出现在任何评价中.

### 2.2 Construct the loop

```mermaid
flowchart TD
    TASK["e. Task, Reward. RL."]
    LIST["Actuator List"]
    DOMAIN["设计域 D<br/>覆盖 Actuator List 的物理参数范围"]

    subgraph POLICY["Controller: 设计条件策略, 每轮训练一次"]
        PRIOR["Motion prior: 上一轮的策略权重<br/>第零轮从零训练"]
        HUMAN["d. Scuf Omega<br/>人工控制与动作标注"]
        SAMPLE["从整个 D 采样设计 d"]
        TRAIN["e. RL 训练 π(a | s, d)"]
        RUNA["b. MuJoCo 执行任务"]
        REWARD["e. 计算 Reward"]
        SAMPLE --> TRAIN --> RUNA --> REWARD --> TRAIN
        HUMAN --> TRAIN
        PRIOR --> TRAIN
    end

    subgraph DESIGN["设计层: Gradient-free search"]
        A["AI coding agent 提出候选设计 d<br/>actuator 型号 + geometry + 传动 + 弹性元件"]

        subgraph LOAD["载荷回路: 不动点迭代, 不重训 RL"]
            SIM["b. 构建 MuJoCo 模型<br/>重力 + 地面 + 执行器参数 + 凹轮传动 + 弹簧"]
            RUN["b. π 执行任务集"]
            SNAP["episode 全局绝对力矩峰值 + 接触面合力峰值<br/>相同时刻去重"]
            FEM["c. FEM / FEA 定径<br/>整机 / 局部整条传力路径 / 两者"]
            MASS["更新质量 / 惯量"]
            SIM --> RUN --> SNAP --> FEM --> MASS
            MASS -->|"质量未收敛"| SIM
        end

        EVAL["评价候选设计<br/>任务表现 + 结构可行性"]
        COMPARE["比较候选设计"]
        A --> SIM
        MASS -->|"质量收敛"| EVAL --> COMPARE
        COMPARE -->|"下一组候选"| A
    end

    RETRAIN["固定选定设计<br/>以最后一轮策略为起点, 训练 controller 并验证"]
    FINAL["输出选定设计与 controller"]

    LIST --> DOMAIN --> SAMPLE
    LIST --> A
    TASK --> TRAIN
    TASK --> EVAL
    TRAIN -->|"冻结策略"| RUN
    COMPARE -->|"本轮结束, 进入下一轮"| PRIOR
    COMPARE -->|"达到停止条件"| RETRAIN --> FINAL
```

整个流程按轮进行. 一轮包含: 以上一轮的权重为起点训练设计条件策略, 冻结策略, 搜索设计. 用 $`k`$ 表示轮次, $`d`$ 表示设计向量, $`s`$ 表示结构变量, $`\theta`$ 表示 controller 参数, $`m(s)`$ 表示由结构得到的质量与惯量:

```math
\begin{aligned}
\theta_u^{(k)} &= \arg\min_{\theta}\ \mathbb{E}_{d\sim\mathcal{D}}\, L_{\mathrm{RL}}\big(d,\theta\big), \quad \theta \text{ 以 } \theta_u^{(k-1)} \text{ 为起点} \\
s^*(d) &= \arg\min_{s}\ \mathrm{mass}(s) \quad \text{s.t.}\quad g_{\mathrm{FEM}}\big(s;\ \mathrm{loads}(d, m(s), \theta_u^{(k)})\big)\le 0 \\
F^{(k)}(d) &= L_{\mathrm{task}}\big(d,\ m(s^*(d)),\ \pi_{\theta_u^{(k)}}(\cdot\mid\cdot,d)\big) \\
d^{(k)} &= \arg\min_{d\in\mathcal{D}}\ F^{(k)}(d) \quad \text{s.t.}\quad c(d)\ge 0
\end{aligned}
```

- Motion prior 是上一轮的策略: $`\theta_u^{(k)}`$ 的训练以 $`\theta_u^{(k-1)}`$ 为初始化, 以提高 RL 的收敛速度与 sampling efficiency. 第零轮没有上一轮, 从零训练, 这一轮最慢.
- 每一轮都从整个设计域 $`\mathcal{D}`$ 采样设计. 继承的只有权重, 采样范围不随上一轮的搜索结果收窄.
- $`\pi_{\theta_u^{(k)}}(a\mid s,d)`$ 的输入包含设计参数, 它是每个设计各自最优 controller $`\theta^*(d)`$ 的摊销近似. 改变设计后 controller 的适应, 由策略对输入 $`d`$ 的依赖承担.
- $`s^*(d)`$ 是载荷回路的不动点: 载荷决定结构, 结构决定质量与惯量, 质量与惯量又改变载荷.
- $`L_{\mathrm{task}}`$ 是一套硬件在 3K 任务上的聚合目标, 取所有任务的平均: $`L_{\mathrm{task}}=\frac{1}{N}\sum_{i=1}^{N} L_i`$. $`L_i`$ 只衡量第 $`i`$ 个任务是否成功; 能耗不进入 $`F(d)`$.
- $`c(d)\ge 0`$ 是设计约束: 部件不干涉, 部件位于躯干范围内, 型号属于 Actuator List.

设计层由 AI coding agent 驱动: review 已评价候选的结果, 判定下一组 searching candidates. 一轮之内策略冻结, 随机化抽样固定, $`F^{(k)}(d)`$ 对连续变量是确定性函数, 需要梯度时可按 Dinev 的做法取有限差分: 每个连续分量扰动一次, 重跑载荷回路, 共 $`\dim(d_{\mathrm{cont}})+1`$ 次评价, 可并行.

最后一轮选定 $`d^*`$ 后, 固定设计, 以最后一轮的策略为起点, 针对该设计训练 controller 并验证. 搜索期间的评价来自跨设计共享的策略, 它对各候选设计的覆盖程度会影响排序.

### 2.3 Decisions

以下决定来自[综述](docs/reference/机器人设计参数与运动轨迹协同优化综述.md)的合并冲突表, 编号沿用该表. 2.1 与 2.2 已体现的决定 (#1–#7, #11–#14, #18–#20) 不在此重复.

| # | 项 | 决定 |
| --- | --- | --- |
| 8, 9 | Reward | Reward 是独立的: 只由 task 定义, 与设计目标, 设计变量无关. 不为设计评价而增删奖励项. |
| 10 | 能耗 | 能耗不进入设计评价. 设计评价只看任务成功. |
| — | 力矩限制 | 仿真中对每个执行器同时执行两条限制. 瞬时力矩不超过该型号的峰值扭矩. 持续力矩由双时间常数热模型判定: 归一化温升 $`\vartheta=a\,\vartheta_f+(1-a)\,\vartheta_s`$, 其中 $`t_f\,\dot\vartheta_f=(\tau/\tau_{\mathrm{rated}})^2-\vartheta_f`$, $`t_s\,\dot\vartheta_s=(\tau/\tau_{\mathrm{rated}})^2-\vartheta_s`$, 要求 $`\vartheta\le 1`$. $`\vartheta=1`$ 对应以额定扭矩长期运行时的稳态温升. 峰值与额定扭矩取自 [joint list](vendor/components/joint/lists.md); 每个型号的 $`t_f, t_s, a`$ 由厂家温升曲线拟合, 见 [temperature rise](vendor/components/joint/temperature_rise.md). CubeMars AKE40-6 与 AKE50-8 有厂家曲线; AKE60-8 按 CubeMars 系列内外推; SteadyWin 与 DAMIAO 没有同品牌的温升曲线, 这三个型号由 CubeMars 的拟合结果跨品牌外推, 并在参数表中标明. 并联弹簧与凹轮替电机分担力矩, 它们对任务成功的作用经由这两条限制进入评价. |
| 15 | 候选评价 | 设计选择阶段做 domain randomization. 所有候选共用同一组随机化抽样, 每个候选在这组抽样上多次 rollout 取平均. |
| 16 | 部署 | 部署不在设计范围内. 涉及时取 student 策略: 不读取设计参数, 由历史观测推断. |
| 17 | 弹簧补偿 | 由策略自行学习, 弹簧与凹轮参数作为策略输入. 不加解析前馈. |
| 21 | Controller 规模 | 4 × 128 MLP. |
| 22 | 搜索中的保留策略 | 精英保留. 带入下一轮的精英在新一轮的策略下重新评价, 不沿用旧分数. 所有评价过的候选留档, 作为搜索的数据. |
| 23 | 复现 | 取用某篇论文的方法之前, 先把它移植到 MuJoCo, 复现并验证其结果, 再并入本流程. |

## phase 3, the structure

这个phase 来做真的cad design, 静态design, 通过真的, 复杂的结构替换掉 single rod model

## phase 4, sim to real, online RL, model plasticity

这个phase, model 是要deploy 到cnc真机. 我们需要通过 model plasticity 来 absorb sim2real gap, 通过online RL 做 back propagation. 但reward signal 是蛮难的, 是know-now 😉

## Appendix: chip connections

Chips and modules connected to the Qualcomm Snapdragon 8cx Gen 3 (SC8280XP) of the Radxa Dragon Q8B under plan C. Parts marked 未定 or 未选定 are not yet selected. Sources: [AI board list](vendor/components/ai_board/lists.md), [electronics list](vendor/components/electronics/lists.md), [camera selection](vendor/components/electronics/camera_selection.md).

![chip connections](vendor/components/electronics/chip_connections.svg)

| 从哪里出 | 接口 | 连到 | 来源 |
| --- | --- | --- | --- |
| SC8280XP | PCIe 3.0 ×4（M.2 M Key 槽） | Hailo-8 | ai_board list |
| SC8280XP | PCIe 3.0 ×2（M.2 M Key 槽） | Hailo-8 | ai_board list |
| SC8280XP | PCIe 3.0 | QPS615 交换芯片，其下为 2.5GbE 以太网与 50 针接口上的 PCIe ×2 | Radxa 原理图 |
| SC8280XP | PCIe 3.0 ×1（M.2 E Key 槽） | Wi-Fi 模组（未选定） | Radxa 官方 |
| SC8280XP | MIPI CSI-2，4 lane（50 针板对板接口） | 相机板（自研）上的 Lattice CrossLink-NX FPGA，其下两颗 Sony IMX577，各走 2 lane，以 virtual channel 聚合；两颗 sensor 共用时钟并有 XVS 同步线；同板有一颗 Bosch IMU（型号未定） | camera selection |
| SC8280XP | 40 针排针上的 SPI4 与 SPI20 | pi3hat r4.5 的三颗 STM32G4：两颗各带两路 CAN-FD，第三颗带板载 IMU 和低速 CAN | ai_board list，mjbots 资料 |
| pi3hat | 四路高速 CAN-FD | 14 块 AK48-2405-2D-A2 驱动板，各驱动一个 AKE40-6 | ai_board list |
| SC8280XP | 内存总线、UFS、SD | LPDDR4X、UFS 模组或 microSD | Radxa 官方 |
| SC8280XP | USB 或 UART，未定 | 串口适配板（未选定），其下 7 个 STS3215 走半双工 TTL 总线 | ai_board list |
| Q8B | 载板与链路未定 | BlueCoin 核心板：STM32F446 加四颗 MP34DT06J 麦克风 | electronics list |

## Appendix: stereo camera board

Decisions for the stereo camera, as of 2026-12-09. Nothing here has been verified on hardware. Details, rejected options and open items: [camera selection](vendor/components/electronics/camera_selection.md).

| 项 | 决定 |
| --- | --- |
| 主机接口 | Radxa Dragon Q8B 的 50 针板对板座 J16，只引出 CSI3 一路 4 lane；SoC 的其余三路 CSI 悬空 |
| Sensor | 两颗 Sony IMX577，在同一块自研相机板上 |
| 读出规格 | 每颗 1520 × 1520，RAW10，60 fps，取自 2×2 binning 后的中心方形窗口；每路含消隐约 1.6 Gbps |
| 合并器件 | Lattice CrossLink-NX FPGA，放在相机板上；首选 LIFCL-40（121 csfBGA，6 × 6 mm） |
| 合并方式 | virtual channel 聚合；sensor 到 FPGA 各 2 lane，FPGA 到主机 4 lane，每 lane 约 0.8 Gbps |
| 同步 | 两颗 sensor 共用晶振，XVS 与 XHS 互连 |
| IMU | Bosch，板载，与相机刚性固连；型号在 BMI088、BMI330、BMI323、BMI270 中按库存确定 |
| 基线 | 由本仓库的几何优化给出 |
| Bitstream | 自行开发，基于 Lattice 的 virtual channel 聚合参考设计 |
| 板的硬件设计 | 委托 design house |

Open items:

- LIFCL-17（72 WLCSP，3.7 × 4.1 mm）是否够用：行缓冲所需的存储与该封装的高速差分对数量没有核实。
- SC8280XP 的相机子系统能否按 virtual channel 把一路 CSI 拆成两路图像，没有查证。
- IMU 走相机座上的 I²C 还是另从 40 针排针引 SPI，没有定。

## Appendix: video dataflow

Dataflow of the low latency video path and the inference branch on the Radxa Dragon Q8B, colour coded by chip. The rates on the arrows are placeholders. Diagram: [dataflow.canvas](vendor/components/video_transmission/dataflow.canvas). Sources: [video transmission list](vendor/components/video_transmission/lists.md).

![video dataflow](vendor/components/video_transmission/dataflow.png)

## Appendix: AI models and compute allocation

AI models and processing tasks on the Radxa Dragon Q8B (Snapdragon 8cx Gen 3: four Cortex-X1 and four Cortex-A78 cores, Hexagon HTP, Adreno GPU, hardware video encoder) with two Hailo-8 modules, and the compute unit each one is assigned to. Sources: components [f](src/components/f_inference_engine_trial_compile/README.md), [n](src/components/n_hardware_heic_encoding/README.md), [o](src/components/o_hexagon_llm_profiling/README.md), [p](src/components/p_regnetx_integer_replica/README.md).

| # | 模型或任务 | 算力单元 | 负载规格 | 现有依据 |
| --- | --- | --- | --- | --- |
| 1 | 图像 embedding 骨干，魔改的 `regnetx_1.6gf`（去掉分类头，stage 4 步长改为 1，其后接 912 → 1280 的 1×1 卷积） | 两块 Hailo-8 | 输入为当前帧与 1 帧历史按通道拼接的 6 通道；2 相机 × 2 个 view，60 fps，即每秒 240 幅。768×768 的 view 供 VLM，输出 48×48×1280；384×384 的 view 供小脑，输出 24×24×1280；两者共用一套权重。输出对半切为增量 g 与门的 logit a，各 640 维，潜变量由主机递推得到（第 5、6 项） | [组件 p](src/components/p_regnetx_integer_replica/README.md) 第 5 节：均为单 context。768×768×6 加 1280 的头，单卡 209.5 FPS（含主机传输 208.6 FPS），硬件时延 10.14 ms，4.42 W；384×384×6 输出 24×24×912 时单卡 1087.2 FPS（含主机传输 949.8 FPS），硬件时延 3.21 ms，4.76 W。384×384 加 1280 的头、两种分辨率同处一块卡、含 PCIe 往返的单拍时延与量化质量未测 |
| 2 | 语言模型，230M、270M、500M 三个候选 | Hexagon HTP | 每块 128 token 的 prefill 为 64–101 ms | 组件 o1（在 QCS6490 上测得） |
| 3 | Moonshine 音频模型 | 单个 Cortex-A78 核，fp32 | 16 kHz 波形，输出 50 Hz、320 维 | 另一台工作站上的实测结论，记录未入库 |
| 4 | 运动控制小脑 MLP | 单个 Cortex-X1 核，fp32 | 4 层、hidden 128；接入 128 维的视觉向量后约 5.6 万次乘加；几百至一千 Hz | 估算：每次 15–25 µs |
| 5 | 小脑一路的视觉后处理：门控递推、逐 token 的 640 → 8 投影、4608 → 128 的全连接 | 单个 Cortex-A78 核，专用，fp32 | 384×384 的 view，2 相机串行，按 60 Hz 运行；每帧约 782 万次乘加，输出 128 维向量 | [组件 p](src/components/p_regnetx_integer_replica/README.md)「小脑一路」，估算：两个相机串行时每帧约 2 至 3 ms |
| 6 | 768×768 一路的门控递推 | Cortex-A78 核，与第 5 项合用或另占一核，未定 | 48×48×640，2 相机，60 Hz；每帧约 294 万个元素 | 无 |
| 7 | 电子防抖（EIS） | Adreno GPU | 未定 | 无 |
| 8 | HEIC 编码 | 硬件视频编码器 | 每帧一幅 intra-only HEVC | 组件 n |

## Appendix: representation of the pretrained encoder

「Appendix: AI models and compute allocation」第 1 项的骨干以 Slow SVReg 在视频上预训练（[组件 p](src/components/p_regnetx_integer_replica/README.md)）。本节的检查点取自第 45 轮（`run_rounds.sh 45` 的 `d8_s96_directed`），与此前各版相比有三处不同：潜变量的宽度 D 由 256 降为 8；stage 4 的通道数由 912 降为 96，骨干按 408 → 96 → 16 逐级收窄（g 与门的 logit 各 8 维）；cross-view 两项取单向形式，局部 view 经一个预测器回归全局 view 的潜变量，全局一侧不接收这两项的梯度。其余同前：EPIC-Kitchens-100 与 Walking Tours 上从零训练 12000 步，学习率 4e-3，γ_max = 0.97。留出片段上 flow matching 一项为 1.02（EPIC-Kitchens-100）与 1.05（Walking Tours）；单向形式下 cross-view 两项是预测器的回归误差，D 不同时各项的尺度也不同，留出目标与此前各版不可比，本节只用与预测器无关的读数。图 2 与图 3 给出该检查点在两段留出视频上的潜变量轨迹：每帧的 z 在 24×24 个位置上取平均，再投影到该段视频自身的前三个主成分。

[![Chongqing 留出片段上的潜变量轨迹](docs/p_latent_trajectory_chongqing.gif)](docs/p_latent_trajectory_chongqing.mp4)

图 2　留出视频 Chongqing 的 50–65 s。左：编码器的输入；中：池化潜变量的 PC1 与 PC2；右：PC1 至 PC3。颜色表示时间，黑线为最近 2 s 的轨迹。该 60 s 片段上轨迹的锯齿度 J 为 2.10，同结构、随机初始化的编码器为 2.24（J 定义见 Ren et al., 2026，平滑路径的 J 接近 1）。点击动图可打开完整的 60 s 视频。

[![Ipoh 留出片段上的潜变量轨迹](docs/p_latent_trajectory_ipoh.gif)](docs/p_latent_trajectory_ipoh.mp4)

图 3　留出视频 Ipoh 的 50–65 s，版式同图 2。该 60 s 片段上 J 为 1.45，随机初始化的编码器为 1.50。

同一检查点的静态内容与四个参照编码器比较：同结构、随机初始化的编码器，以 ImageNet 标签训练的 RegNetX-1.6GF，V-JEPA 2.1 ViT-B（arXiv:2603.14482），以及 DINOv3 ViT-S（arXiv:2508.10104）。图像集有两组：Imagenette 验证集的 500 幅图（10 类各 50 幅），以及 81 段留出视频（Egocentric-100K、EPIC-Kitchens-100、Walking Tours）上均匀抽取的 500 帧，其中 Egocentric-100K 未用于本检查点的训练。每幅图以 384×384 输入，取 g 为潜变量。本编码器读两帧：Imagenette 的静止图以两帧相同的方式输入，留出视频帧与它在视频中的前一帧一同输入；V-JEPA 2.1 以同样的两帧为一个 tubelet，单幅图像的编码器只读当前帧。

![五个编码器在 Imagenette 上的稠密潜变量](docs/p_compare_encoders_pca_imagenette.png)

图 4　稠密潜变量（24×24）的前三个主成分，分别显示为红、绿、蓝；主成分按编码器在 64 幅图的全部位置上拟合。自左至右：输入，本检查点，随机初始化，RegNetX-1.6GF，V-JEPA 2.1 ViT-B，DINOv3 ViT-S。

![五个编码器在 Imagenette 上的成对相似度](docs/p_compare_encoders_similarity_imagenette.png)

图 5　池化并中心化的潜变量在 500 幅图两两之间的余弦相似度，图按类别排列。

Imagenette 上各编码器的类别结构。前六行为本组件的编码器，均为 12000 步；「对称」指 cross-view 两项为两侧都接收梯度的平方差，即此前各版的形式：

| 编码器 | 10 近邻准确率（留一法，随机水平 0.100） | 类内相似度 | 类间相似度 |
| --- | --- | --- | --- |
| 本检查点：D = 8，stage 4 = 96，单向 | 0.282 | 0.127 | 0.000 |
| D = 8，stage 4 = 96，对称 | 0.164 | 0.077 | −0.006 |
| D = 8，stage 4 = 96，随机初始化 | 0.190 | 0.060 | 0.001 |
| D = 256，stage 4 = 912，对称，种子 0 | 0.246 | 0.058 | −0.004 |
| D = 256，stage 4 = 912，对称，种子 1 | 0.282 | 0.128 | −0.009 |
| D = 256，stage 4 = 912，随机初始化（种子 0 与 1） | 0.214 与 0.214 | 0.087 与 0.109 | 0.010 与 0.020 |
| RegNetX-1.6GF，ImageNet 标签 | 0.980 | 0.390 | −0.043 |
| V-JEPA 2.1 ViT-B | 0.844 | 0.245 | −0.027 |
| DINOv3 ViT-S | 0.952 | 0.308 | −0.035 |

池化潜变量之间的线性 CKA，Imagenette：

| | 本检查点 | 随机初始化 | RegNetX-1.6GF | V-JEPA 2.1 | DINOv3 |
| --- | --- | --- | --- | --- | --- |
| 本检查点 | 1.000 | 0.080 | 0.081 | 0.122 | 0.097 |
| 随机初始化 | 0.080 | 1.000 | 0.081 | 0.155 | 0.140 |
| RegNetX-1.6GF | 0.081 | 0.081 | 1.000 | 0.562 | 0.745 |
| V-JEPA 2.1 | 0.122 | 0.155 | 0.562 | 1.000 | 0.745 |
| DINOv3 | 0.097 | 0.140 | 0.745 | 0.745 | 1.000 |

池化潜变量之间的线性 CKA，留出视频帧：

| | 本检查点 | 随机初始化 | RegNetX-1.6GF | V-JEPA 2.1 | DINOv3 |
| --- | --- | --- | --- | --- | --- |
| 本检查点 | 1.000 | 0.067 | 0.167 | 0.153 | 0.146 |
| 随机初始化 | 0.067 | 1.000 | 0.221 | 0.281 | 0.259 |
| RegNetX-1.6GF | 0.167 | 0.221 | 1.000 | 0.673 | 0.728 |
| V-JEPA 2.1 | 0.153 | 0.281 | 0.673 | 1.000 | 0.758 |
| DINOv3 | 0.146 | 0.259 | 0.728 | 0.758 | 1.000 |

D = 8 时两种形式相差明显：单向形式的 10 近邻准确率为 0.282，对称形式为 0.164，后者低于同结构随机初始化的 0.190。留出片段上，片段之间的方差占潜变量方差的份额在单向形式下为 0.13（EPIC-Kitchens-100）与 0.06（Walking Tours），对称形式下为 0.02 与 0.003；8 维中的有效秩分别为 6.4 至 6.6 与 7.3 至 7.5。与 D = 256 的对称形式相比，本检查点的 0.282 等于其种子 1 的读数，高于种子 0 的 0.246；两个种子之间相差 0.036，大于 500 幅图上该准确率约 0.02 的抽样标准差。池化后的 8 维因此读出了与 256 维相当的类别结构，但是超过 256 维的证据就没有了。

RegNetX-1.6GF、V-JEPA 2.1 与 DINOv3 的训练目标与结构各不相同，三者的相似度结构彼此一致（线性 CKA 0.56–0.76），图 5 中均呈现按类别的分块。本检查点与三者的 CKA 在 Imagenette 上为 0.08–0.12，随机初始化为 0.08–0.16；在留出视频帧上为 0.15–0.17，低于随机初始化的 0.22–0.28。近邻准确率高于随机初始化，与参照编码器共有的结构则没有增加。图 4 中本检查点的稠密潜变量以成片的区域为主，逐格的高频变化叠在其上，沿边缘走向的条纹少于此前 D = 256 的各版；三个参照编码器的分块与物体的轮廓更一致。

时间平滑性在本检查点上没有形成：J 为 2.10 与 1.45，与随机初始化的 2.24 与 1.50 相近；D = 256、对称形式、24000 步的检查点为 1.25 与 1.19。留出片段上潜变量整体的标准差为 36.8，双重中心化之后的残差为 1.3；对称形式的 D = 8 为 5.3 与 1.0。单向形式下全局一侧不受 cross-view 两项约束，潜变量中各位置共有的分量的幅度没有上界，但是这一分量与平滑性的消失有没有关系就不知道了。留出视频帧改以两帧相同的方式输入时，本检查点的池化潜变量与相邻两帧输入下的线性 CKA 为 0.999，Imagenette 一组以两帧相同输入所得的读数因此可与留出视频帧一组对照。
