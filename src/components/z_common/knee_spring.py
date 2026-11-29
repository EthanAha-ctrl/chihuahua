"""Parallel knee spring acting through an elliptical cam.

A linear spring pulls a wire that wraps an elliptical cam fixed to the shank, as
in the ANYmal parallel-elastic knee. The wire is assumed to leave the cam in a
fixed direction in the thigh frame (the spring anchor is far from the cam), so
the moment arm is the support function of the rotated ellipse:

    r(q) = sqrt(a^2 cos^2(phi0 + q) + b^2 sin^2(phi0 + q))

with `q` the knee bend angle (0 = straight leg), `a`, `b` the cam semi-axes and
`phi0` the cam angle at q = 0. The wire pays out by dl = r dq, so

    torque(q) = max(k * (integral_{q_eq}^{q} r dq' + offset) * r(q), 0)

The spring only pulls: the torque is never negative. With a = b = R this is the
circular-wheel model of Dogger, torque = k R^2 (q - q_eq) + k R offset.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import numpy as np

FIELDS = ("stiffness_n_per_m", "equilibrium_deg", "offset_m", "cam_a_m", "cam_b_m", "cam_phi0_deg")
INTEGRATION_INTERVALS = 256


@dataclass(frozen=True)
class KneeSpring:
    stiffness_n_per_m: float
    equilibrium_deg: float
    offset_m: float
    cam_a_m: float
    cam_b_m: float
    cam_phi0_deg: float

    def __post_init__(self) -> None:
        if self.stiffness_n_per_m < 0:
            raise ValueError("knee spring stiffness must be >= 0")
        if self.cam_a_m <= 0 or self.cam_b_m <= 0:
            raise ValueError("knee spring cam semi-axes must be > 0")
        if self.offset_m < 0:
            raise ValueError("knee spring offset must be >= 0")

    def moment_arm_m(self, bend_rad: float) -> float:
        angle = math.radians(self.cam_phi0_deg) + bend_rad
        return math.hypot(self.cam_a_m * math.cos(angle), self.cam_b_m * math.sin(angle))

    def wire_travel_m(self, bend_rad: float) -> float:
        """Wire paid out between the equilibrium angle and `bend_rad` (signed)."""
        start = math.radians(self.equilibrium_deg)
        phi0 = math.radians(self.cam_phi0_deg)
        angles = np.linspace(start, bend_rad, INTEGRATION_INTERVALS + 1) + phi0
        arms = np.hypot(self.cam_a_m * np.cos(angles), self.cam_b_m * np.sin(angles))
        step = (bend_rad - start) / INTEGRATION_INTERVALS
        weights = np.ones(INTEGRATION_INTERVALS + 1)
        weights[1:-1:2] = 4.0
        weights[2:-1:2] = 2.0
        return float(step / 3.0 * np.dot(weights, arms))

    def torque_nm(self, bend_rad: float) -> float:
        """Extension torque on the knee; zero while the spring is slack."""
        stretch = self.wire_travel_m(bend_rad) + self.offset_m
        return max(self.stiffness_n_per_m * stretch * self.moment_arm_m(bend_rad), 0.0)

    def stiffness_for_torque(self, bend_rad: float, torque_nm: float) -> float:
        """Stiffness that gives `torque_nm` at `bend_rad` with this cam, equilibrium and offset."""
        lever = (self.wire_travel_m(bend_rad) + self.offset_m) * self.moment_arm_m(bend_rad)
        if lever <= 0:
            raise ValueError("spring is slack at the requested angle; no stiffness can produce the torque")
        return torque_nm / lever


def knee_spring_from_mapping(raw: Mapping[str, Any], label: str) -> KneeSpring:
    missing = [name for name in FIELDS if name not in raw]
    if missing:
        raise ValueError(f"{label}: missing knee spring fields: {', '.join(missing)}")
    try:
        return KneeSpring(**{name: float(raw[name]) for name in FIELDS})
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: {exc}") from exc


def knee_bend_rad(hip: np.ndarray, knee: np.ndarray, toe_joint: np.ndarray) -> float:
    """Knee bend angle from the chain points: 0 for a straight leg."""
    upper = np.asarray(hip, float) - np.asarray(knee, float)
    lower = np.asarray(toe_joint, float) - np.asarray(knee, float)
    cosine = float(upper @ lower) / (float(np.linalg.norm(upper)) * float(np.linalg.norm(lower)))
    return math.pi - math.acos(max(-1.0, min(1.0, cosine)))
