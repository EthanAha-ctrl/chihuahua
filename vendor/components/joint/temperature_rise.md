# Actuator temperature rise

厂家公布的温升曲线，以及由它拟合出的热模型参数。原始数据点在 [temperature_rise.csv](temperature_rise.csv)。

## 来源

| 型号 | 来源 | 取得日期 | 取得方式 |
| --- | --- | --- | --- |
| CubeMars AKE50-8 | [官方产品页](https://www.cubemars.com/product/ake50-8-kv110-quasi-direct-drive-actuator.html) 的 Temperature Rise Curve | 2026-11-28 | 读取页面图表的数据序列，未经图像识别 |
| CubeMars AKE40-6 | [官方产品页](https://www.cubemars.com/product/ake40-6-kv90-quasi-direct-drive-actuator.html) 的 Temperature Rise Curve | 2026-11-28 | 同上 |

CSV 各列：型号、输出力矩 N·m、转速 rpm、母线电流 A、时间 s、温度 ℃。前四列来自图表的序列名，后两列是序列的数据点。页面以分钟给出时间，换算为秒后均为整数。

厂家页面没有说明的事项：测温点是绕组还是外壳；测试时的安装方式与散热条件；额定扭矩所依据的温度上限。

## 覆盖情况

| 型号 | 温升曲线 | 厂家资料中的其他热信息 |
| --- | --- | --- |
| CubeMars AKE40-6 | 有，三个工况 | 绝缘等级 F |
| CubeMars AKE50-8 | 有，三个工况 | 绝缘等级 F |
| CubeMars AKE60-8 | 无。官方产品页与厂家参数表 PDF（img.cubemars.com/products/cubemars-product-parameter/AKE60-8-KV80.pdf）均已读；参数表中的运行分析图是输出功率、效率、电流、转速随力矩的变化 | 绝缘等级 F |
| SteadyWin GIM3505-8 V1.1+GDZ34 | 无。官方产品页、规格表与 GIM 系列产品手册（GDZ 驱动版，28 页）均已读；手册中每个型号只有 TN 曲线与特性曲线，文字部分的热信息只有工作温度范围。手册的曲线图为图片，未逐张查看 | 工作温度 −20 至 80 ℃ |
| SteadyWin GIM4305-10 V1.1+GDZ34 | 无。同上 | 工作温度 −20 至 80 ℃ |
| DAMIAO DM-J3507-2EC (24 V) | 官方产品页与参数图无；官网无下载区，未找到该型号的说明书 | 驱动过温保护 120 ℃；电机过温保护建议不超过 100 ℃ |

## 拟合

模型：归一化温升 $\vartheta$（稳态为 1）由快、慢两个模态组成，

$$ \vartheta(t)=a\left(1-e^{-(t-t_0)/t_f}\right)+(1-a)\left(1-e^{-(t-t_0)/t_s}\right),\quad t>t_0. $$

$t_f$、$t_s$、$a$ 在同一型号的三条曲线间共用，延迟 $t_0$ 每条曲线各自拟合。重新生成下表：

```bash
uv run python -m src.components.z_common.fit_actuator_thermal
```

| 型号 | 快时间常数 s | 慢时间常数 s | 快模态占比 | 工况 N·m | 稳态温升 K | 温升/力矩² K/(N·m)² | 延迟 s | 拟合误差 K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CubeMars AKE40-6 | 42 | 1140 | 0.85 | 1.5 | 20.5 | 9.11 | 68 | 0.46 |
| CubeMars AKE40-6 | 42 | 1140 | 0.85 | 2 | 40.9 | 10.23 | 22 | 1.48 |
| CubeMars AKE40-6 | 42 | 1140 | 0.85 | 2.5 | 65.1 | 10.42 | 34 | 2.37 |
| CubeMars AKE50-8 | 58 | 540 | 0.85 | 2 | 17.8 | 4.45 | 18 | 0.29 |
| CubeMars AKE50-8 | 58 | 540 | 0.85 | 2.5 | 27.7 | 4.43 | 60 | 0.51 |
| CubeMars AKE50-8 | 58 | 540 | 0.85 | 3 | 37.3 | 4.14 | 14 | 0.40 |

- 稳态温升近似与力矩平方成正比：同一型号内，温升与力矩平方之比的变化在 15% 以内。
- 额定扭矩对应约 30 K 的稳态温升：AKE50-8 在额定 2.5 N·m 下实测 27.7 K。
- 拟合为网格搜索，快时间常数步长 2 s，慢时间常数步长 60 s，占比步长 0.05。

## 各型号的热模型参数

没有厂家曲线的型号由已拟合的型号外推。规则：快时间常数与执行器质量成正比（过原点最小二乘），慢时间常数取已拟合值的几何平均，快模态占比取算术平均。同品牌已拟合型号不少于两个时，只用同品牌的数据；否则用全部已拟合型号，并在来源一列标明为跨品牌。下表与上表由同一条命令生成。

快时间常数 = 0.3034 s/g × 质量。目前已拟合的型号都是 CubeMars，系列内与跨品牌用的是同一组数据。

| 型号 | 质量 g | 快时间常数 s | 慢时间常数 s | 快模态占比 | 来源 |
| --- | --- | --- | --- | --- | --- |
| CubeMars AKE40-6 | 140 | 42 | 1140 | 0.85 | 厂家曲线拟合 |
| CubeMars AKE50-8 | 190 | 58 | 540 | 0.85 | 厂家曲线拟合 |
| CubeMars AKE60-8 | 260 | 79 | 780 | 0.85 | CubeMars 系列内外推 |
| SteadyWin GIM3505-8 V1.1+GDZ34 | 97 | 29 | 780 | 0.85 | 跨品牌外推，依据 CubeMars |
| SteadyWin GIM4305-10 V1.1+GDZ34 | 150 | 46 | 780 | 0.85 | 跨品牌外推，依据 CubeMars |
| DAMIAO DM-J3507-2EC (24 V) | 150 | 46 | 780 | 0.85 | 跨品牌外推，依据 CubeMars |
| Feetech STS3215 (7.4 V) | 55 | 17 | 780 | 0.85 | 跨品牌外推，依据 CubeMars |
| Feetech STS3215 (12 V) | 55 | 17 | 780 | 0.85 | 跨品牌外推，依据 CubeMars |
| Feetech STS3032 (6 V) | 20.6 | 6 | 780 | 0.85 | 跨品牌外推，依据 CubeMars |
| Feetech SCS0009 (6 V) | 13.2 | 4 | 780 | 0.85 | 跨品牌外推，依据 CubeMars |
| ROBOTIS DYNAMIXEL XL330-M288-T (5 V) | 18 | 5 | 780 | 0.85 | 跨品牌外推，依据 CubeMars |
| ROBOTIS DYNAMIXEL XC330-T288-T (11.1 V) | 23 | 7 | 780 | 0.85 | 跨品牌外推，依据 CubeMars |
| ROBOTIS DYNAMIXEL XL430-W250-T (11.1 V) | 57.2 | 17 | 780 | 0.85 | 跨品牌外推，依据 CubeMars |
| Hiwonder LX-16A (7.4 V) | 54 | 16 | 780 | 0.85 | 跨品牌外推，依据 CubeMars |
| Hiwonder HTD-45H (11.1 V) | 64 | 19 | 780 | 0.85 | 跨品牌外推，依据 CubeMars |
| TowerPro MG90S (4.8 V) | 13.4 | 4 | 780 | 0.85 | 跨品牌外推，依据 CubeMars |

- AKE60-8（260 g）与 GIM3505-8（97 g）的质量在两个已拟合型号（140 g、190 g）之外，属于外推；GIM4305-10 与 DM-J3507-2EC（150 g）在其间。AKE 系列中 AKE80-8 与 AKE90-8 的官方页没有温升曲线。
- 两个已拟合型号的慢时间常数随质量减小（1140 s 对 540 s），没有可用的质量规律，故取几何平均。两次测试的时长不同（AKE40-6 最长 77 分钟，AKE50-8 最长 35 分钟），慢模态只占温升的 15%。
- 跨品牌外推假定 SteadyWin 与 DAMIAO 的额定扭矩同 CubeMars 一样对应稳态温升上限，且散热结构相近。这两点没有厂家数据支持。
- Feetech、DYNAMIXEL、Hiwonder、TowerPro 共十个型号是带高减速比齿轮箱的小型舵机，质量为 13 至 55 g，远在已拟合型号的 140 至 190 g 之外，结构也与准直驱执行器不同。它们的参数同样由 CubeMars 外推而来，可信度最低。其中 DYNAMIXEL、Hiwonder、TowerPro 六个型号的额定扭矩本身是堵转扭矩 1/5 的约定值，热模型以它作归一化基准。Feetech 规格书给出的过热保护阈值为 70 ℃。
