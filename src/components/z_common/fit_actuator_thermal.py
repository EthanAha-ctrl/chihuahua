"""Fit a two-mode thermal model to vendor temperature-rise curves.

Model, per actuator, with normalized temperature rise theta (1.0 = steady state):

    theta(t) = a * (1 - exp(-(t - t0) / t_fast)) + (1 - a) * (1 - exp(-(t - t0) / t_slow)),  t > t0

`t_fast`, `t_slow` and `a` are shared by all curves of one actuator; the delay
`t0` is fitted per curve. Missing or malformed input is an error.
"""
from pathlib import Path
import argparse
import csv

import numpy as np

DEFAULT_CSV = Path(__file__).resolve().parents[3] / "vendor/components/joint/temperature_rise.csv"
COLUMNS = ["model", "torque_nm", "speed_rpm", "bus_current_a", "time_s", "temperature_c"]
SAMPLES = 300
T_FAST_S = np.arange(20.0, 122.0, 2.0)
T_SLOW_S = np.arange(180.0, 2460.0, 60.0)
FAST_FRACTION = np.arange(0.50, 0.96, 0.05)
DELAY_S = np.arange(0.0, 92.0, 2.0)


def read_curves(path):
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"{path}: expected columns {COLUMNS}, found {reader.fieldnames}")
        curves = {}
        for row in reader:
            key = (row["model"], float(row["torque_nm"]))
            curves.setdefault(key, []).append((float(row["time_s"]), float(row["temperature_c"])))
    if not curves:
        raise ValueError(f"{path}: no curves found")
    for key, points in curves.items():
        times = [t for t, _ in points]
        if len(points) < 5 or times != sorted(set(times)) or times[0] != 0.0:
            raise ValueError(f"{path}: curve {key} needs >= 5 strictly increasing samples starting at 0 s")
    return curves


def normalized(points):
    """Resample uniformly in time; return (time_s, theta, rise_K)."""
    times = np.array([t for t, _ in points])
    temps = np.array([c for _, c in points])
    rise = temps[-1] - temps[0]
    if rise <= 0:
        raise ValueError("curve has no temperature rise")
    grid = np.linspace(0.0, times[-1], SAMPLES + 1)
    return grid, (np.interp(grid, times, temps) - temps[0]) / rise, float(rise)


def model_theta(grid, delay, t_fast, t_slow, fraction):
    dt = np.clip(grid - delay, 0.0, None)
    return fraction * (1.0 - np.exp(-dt / t_fast)) + (1.0 - fraction) * (1.0 - np.exp(-dt / t_slow))


def fit_actuator(curves):
    """Return shared (t_fast, t_slow, fraction) and per-curve (delay, rmse_K)."""
    data = [normalized(points) for points in curves]
    best = None
    for t_fast in T_FAST_S:
        for t_slow in T_SLOW_S:
            for fraction in FAST_FRACTION:
                total, per_curve = 0.0, []
                for grid, theta, rise in data:
                    errors = [float(np.mean((model_theta(grid, d, t_fast, t_slow, fraction) - theta) ** 2))
                              for d in DELAY_S]
                    index = int(np.argmin(errors))
                    total += errors[index]
                    per_curve.append((float(DELAY_S[index]), rise * errors[index] ** 0.5))
                if best is None or total < best[0]:
                    best = (total, float(t_fast), float(t_slow), float(fraction), per_curve)
    return best[1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()
    curves = read_curves(args.csv)
    models = sorted({model for model, _ in curves})
    print("| 型号 | 快时间常数 s | 慢时间常数 s | 快模态占比 | 工况 N·m | 稳态温升 K | 温升/力矩² K/(N·m)² | 延迟 s | 拟合误差 K |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for model in models:
        torques = sorted(torque for name, torque in curves if name == model)
        t_fast, t_slow, fraction, per_curve = fit_actuator([curves[(model, torque)] for torque in torques])
        for torque, (delay, rmse) in zip(torques, per_curve):
            rise = normalized(curves[(model, torque)])[2]
            print(f"| {model} | {t_fast:.0f} | {t_slow:.0f} | {fraction:.2f} | {torque:g} | {rise:.1f} "
                  f"| {rise / torque ** 2:.2f} | {delay:.0f} | {rmse:.2f} |")


if __name__ == "__main__":
    main()
