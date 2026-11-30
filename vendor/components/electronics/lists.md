| ID | mass_kg | dimensions_m.x | dimensions_m.y | dimensions_m.z | Status | Sources | power_w |
| --- | --- | --- | --- | --- | --- | --- | --- |
| controller | 0.045 | 0.1 | 0.075 | 0.03 | Radxa Dragon Q8B: board 100 x 75 mm from the vendor; 30 mm height with heatsink and the mass are estimates, unverified |  | 20 |
| power_distribution | 0.025 | 0.045 | 0.03 | 0.014 | Prototype estimate; unverified |  | — |
| wire_harness | 0.06 |  |  |  | Prototype estimate; unverified |  | — |
| connectors | 0.025 |  |  |  | Prototype estimate; unverified |  | — |

`power_w`：工作时的电功率，用于电池定容。`controller` 一行按 [Radxa Dragon Q8B](https://radxa.com/products/dragon/q8b/) 取 20 W：厂家产品页没有给功耗，这个数来自评测里的整板实测，空载约 5 W，持续 CPU 负载 20–25 W，跑满时 33–50 W（[Jeff Geerling 的测试记录](https://github.com/geerlingguy/sbc-reviews/issues/108)、[sbc.compare](https://sbc.compare/radxa-dragon-q8b)）。同一行的板面尺寸 100 × 75 mm 取自厂家；高度 30 mm（含散热器）与质量 45 g 是估算值，厂家页面上没有查到。"—"表示没有数据。
