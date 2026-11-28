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
| CubeMars AKE60-8 | 无 | 绝缘等级 F |
| SteadyWin GIM3505-8 V1.1+GDZ34 | 无 | 工作温度 −20 至 80 ℃ |
| SteadyWin GIM4305-10 V1.1+GDZ34 | 官方页未查 | 未查 |
| DAMIAO DM-J3507-2EC (24 V) | 无 | 驱动过温保护 120 ℃；电机过温保护建议不超过 100 ℃ |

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
