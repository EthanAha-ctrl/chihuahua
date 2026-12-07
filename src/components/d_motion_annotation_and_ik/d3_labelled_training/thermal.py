"""Thermal parameters of each joint's actuator, for the two-time-constant model of the top-level
README ("力矩限制"):

    t_f dθ_f/dt = (τ/τ_rated)² − θ_f,   t_s dθ_s/dt = (τ/τ_rated)² − θ_s,   θ = a θ_f + (1 − a) θ_s ≤ 1.

t_f, t_s and a come from `z_common.fit_actuator_thermal`, which fits the vendor temperature-rise
curves and extrapolates to actuators without one. The fit is a grid search of about two minutes;
its result is kept in artifacts/d3/thermal_parameters.json together with a digest of the two
input files, and recomputed when either changes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from ...z_common import fit_actuator_thermal, mass_model
from ...z_common.dog_description import DEFAULT_DESCRIPTION_PATH, load_dog_description

REPO_ROOT = Path(__file__).resolve().parents[4]
CACHE = REPO_ROOT / "artifacts/d3/thermal_parameters.json"


@dataclass(frozen=True)
class ActuatorThermal:
    actuator: str  # vendor model
    rated_torque_nm: float  # continuous torque at the motor output
    max_torque_nm: float  # peak torque at the motor output
    t_fast_s: float
    t_slow_s: float
    fast_fraction: float
    source: str  # how the time constants were obtained


def _digest(*paths: Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def fitted_time_constants() -> dict[str, tuple[float, float, float, str]]:
    """{vendor model: (t_fast, t_slow, fast fraction, source)} for every actuator in the list."""
    csv_path, list_path = fit_actuator_thermal.DEFAULT_CSV, fit_actuator_thermal.DEFAULT_ACTUATORS
    digest = _digest(csv_path, list_path)
    if CACHE.exists():
        cached = json.loads(CACHE.read_text(encoding="utf-8"))
        if cached.get("digest") == digest:
            return {model: tuple(values) for model, values in cached["actuators"].items()}
    curves = fit_actuator_thermal.read_curves(csv_path)
    fitted = {}
    for model in sorted({name for name, _ in curves}):
        torques = sorted(torque for name, torque in curves if name == model)
        fitted[model] = fit_actuator_thermal.fit_actuator([curves[(model, torque)] for torque in torques])[:3]
    table, _slopes = fit_actuator_thermal.extrapolate(fitted, fit_actuator_thermal.read_masses(list_path))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({"digest": digest, "actuators": table}, ensure_ascii=False, indent=1),
                     encoding="utf-8")
    return table


def joint_thermal(joints: list[str] | tuple[str, ...]) -> dict[str, ActuatorThermal]:
    """The actuator of each joint, as the body description assigns it, with its thermal model."""
    selection = load_dog_description(DEFAULT_DESCRIPTION_PATH).catalog_selection()
    catalog = mass_model.load_catalog(mass_model.DEFAULT_MATERIALS_PATH, mass_model.DEFAULT_ACTUATORS_PATH,
                                      mass_model.DEFAULT_BATTERIES_PATH, **selection)
    constants = fitted_time_constants()
    out = {}
    for joint in joints:
        actuator = mass_model.actuator_for_joint(catalog, joint)
        if actuator.name not in constants:
            raise ValueError(f"{joint}: actuator {actuator.name!r} has no thermal parameters")
        t_fast, t_slow, fraction, source = constants[actuator.name]
        out[joint] = ActuatorThermal(actuator.name, float(actuator.continuous_torque_nm),
                                     float(actuator.max_torque_nm), float(t_fast), float(t_slow),
                                     float(fraction), str(source))
    return out
