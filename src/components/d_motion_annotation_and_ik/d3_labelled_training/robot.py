"""The robot as an mjlab entity: b's model with batched actuators.

b describes the actuators as torque motors and applies three laws in Python at every step: a
joint-space PD law, the torque-speed line of each motor, and the parallel knee springs. The
parallel simulation cannot call Python per world, so the same laws are evaluated here on
tensors. `ci/test_d3_robot.py` checks that both give the same joint torques.

b itself is not modified: its MJCF text is read, and the edits below are made on a copy.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache

import mujoco
import numpy as np
import torch
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.dc_actuator import DcMotorActuator, DcMotorActuatorCfg
from mjlab.actuator.pd_actuator import pd_torque
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec import create_motor_actuator

from ...b_mujoco_sim import mujoco_contact
from ..d2_retarget.retarget import robot_mjcf
from . import thermal

LEGS = ("front_left", "front_right", "rear_left", "rear_right")
ROOT_BODY = "robot_free_root"
FRONT_BODY = "waist_pitch_body"
HEAD_BODY = "head_hinge_body"
FOOT_GEOMS = tuple(f"{leg}_foot_contact" for leg in LEGS)
IMU_SITE = "imu"

# b's standing hold. Joint torque per radian and per radian per second.
STIFFNESS = mujoco_contact.DEFAULT_HOLD_KP_NM_PER_RAD
DAMPING = mujoco_contact.DEFAULT_HOLD_KD_NM_S_PER_RAD
# mjlab's rule for its Unitree robots: the joint, with its reflected inertia, is a second-order
# system of 10 Hz natural frequency and damping ratio 2.
NATURAL_FREQUENCY_HZ = 10.0
DAMPING_RATIO = 2.0
# One unit of action moves a joint target by this many radians from the standing pose.
ACTION_SCALE = 0.3
SPRING_TABLE_SIZE = 513


def natural_gains(armature: float) -> tuple[float, float]:
    omega = 2.0 * np.pi * NATURAL_FREQUENCY_HZ
    return armature * omega**2, 2.0 * DAMPING_RATIO * armature * omega


def gains_for(mode: str, robot: "RobotModel") -> tuple[float, float]:
    """(stiffness, damping) of every joint: 'hold' is b's, 'natural' mjlab's rule."""
    if mode == "hold":
        return STIFFNESS, DAMPING
    if mode == "natural":
        return natural_gains(robot.armature)
    raise ValueError(f"unknown gains {mode!r}; expected 'hold' or 'natural'")


def action_scales(robot: "RobotModel", stiffness: float, scale: float | str) -> float | dict[str, float]:
    """A number of radians per unit action, or 'quarter_stall': one unit of action asks a
    quarter of the joint's stall torque, mjlab's rule for its Unitree robots."""
    if scale == "quarter_stall":
        return {drive.joint: 0.25 * drive.stall_torque_nm / stiffness for drive in robot.drives}
    if isinstance(scale, str):
        raise ValueError(f"unknown action scale {scale!r}; expected a number or 'quarter_stall'")
    return float(scale)


@dataclass(frozen=True)
class JointDrive:
    """One actuated joint, in joint space: what the motor gives after its transmission."""

    joint: str
    stall_torque_nm: float
    no_load_speed_rad_s: float
    rated_torque_nm: float  # continuous torque, the unit of the thermal model
    t_fast_s: float
    t_slow_s: float
    fast_fraction: float
    actuator: str  # vendor model
    # Generalized force of the parallel spring over the joint range; empty when there is none.
    spring_angle_rad: tuple[float, ...] = ()
    spring_torque_nm: tuple[float, ...] = ()


@dataclass(frozen=True)
class RobotModel:
    """What d3 needs from b's model, read once."""

    mjcf: str
    geometry_stamp: str
    drives: tuple[JointDrive, ...]
    joint_names: tuple[str, ...]  # hinges, in model order
    body_names: tuple[str, ...]  # all bodies but the world, in model order
    root_height_m: float  # of the floating base above the ground, standing
    ground_height_m: float  # of the ground plane in b's frame
    total_mass_kg: float
    armature: float  # reflected inertia, the same on every hinge in b's model
    # Contact properties of b's ground, given to the training scene's ground.
    ground_contact: tuple[tuple[str, tuple[float, ...]], ...]

    def apply_ground_contact(self, geom: mujoco.MjsGeom) -> None:
        for name, value in self.ground_contact:
            setattr(geom, name, value[0] if len(value) == 1 else value)


def _spring_tables(model: mujoco.MjModel) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per knee joint: (angles, generalized spring force), from b's own spring field."""
    field = mujoco_contact.KneeSpringField(model)
    data = mujoco.MjData(model)
    tables = {}
    for leg, _spring, dof, _hip, _knee, _toe, _slope in field.legs:
        joint_id = int(model.dof_jntid[dof])
        qpos_adr = int(model.jnt_qposadr[joint_id])
        low, high = model.jnt_range[joint_id]
        angles = np.linspace(low, high, SPRING_TABLE_SIZE)
        torques = np.zeros_like(angles)
        for index, angle in enumerate(angles):
            mujoco.mj_resetData(model, data)
            data.qpos[qpos_adr] = angle
            mujoco.mj_kinematics(model, data)
            data.qfrc_applied[:] = 0.0
            field.apply(data)
            torques[index] = data.qfrc_applied[dof]
        tables[f"{leg}_knee_bend"] = (angles, torques)
    return tables


@lru_cache(maxsize=4)
def load_robot_model(mjcf: str | None = None) -> RobotModel:
    """Read b's model; built afresh from b when no MJCF text is given."""
    text = robot_mjcf() if mjcf is None else mjcf
    model = mujoco.MjModel.from_xml_string(text)
    if model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE or (model.jnt_type[1:] != mujoco.mjtJoint.mjJNT_HINGE).any():
        raise ValueError("the robot model must be a floating base followed by hinge joints")
    for name in ("tendon_damping", "tendon_stiffness", "tendon_frictionloss", "tendon_armature"):
        if np.any(getattr(model, name) != 0.0):
            raise ValueError(f"cable tendons carry {name}; a joint-space motor would not reproduce it")

    joint_ids, torque_per_ctrl = mujoco_contact.actuator_transmissions(model)
    if np.any(torque_per_ctrl <= 0.0):
        raise ValueError("every transmission is expected to have a positive ratio")
    if not np.allclose(model.actuator_ctrlrange[:, 0], -model.actuator_ctrlrange[:, 1]):
        raise ValueError("actuator control ranges are expected to be symmetric")
    springs = _spring_tables(model)
    joints = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(j)) for j in joint_ids]
    heat = thermal.joint_thermal(joints)
    drives = []
    for index, joint in enumerate(joints):
        angles, torques = springs.pop(joint, (np.zeros(0), np.zeros(0)))
        ratio = float(torque_per_ctrl[index])
        if not np.isclose(model.actuator_ctrlrange[index, 1], heat[joint].max_torque_nm):
            raise ValueError(f"{joint}: the model's torque limit {model.actuator_ctrlrange[index, 1]} differs from "
                             f"the peak torque {heat[joint].max_torque_nm} of {heat[joint].actuator}")
        drives.append(JointDrive(
            joint=joint,
            stall_torque_nm=float(model.actuator_ctrlrange[index, 1]) * ratio,
            no_load_speed_rad_s=float(model.actuator_user[index, 0]) / ratio,
            rated_torque_nm=heat[joint].rated_torque_nm * ratio,
            t_fast_s=heat[joint].t_fast_s,
            t_slow_s=heat[joint].t_slow_s,
            fast_fraction=heat[joint].fast_fraction,
            actuator=heat[joint].actuator,
            spring_angle_rad=tuple(float(v) for v in angles),
            spring_torque_nm=tuple(float(v) for v in torques),
        ))
    if springs:
        raise ValueError(f"knee springs on joints without a motor: {sorted(springs)}")

    ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
    if ground < 0:
        raise ValueError("the robot model has no geom named 'ground'")
    ground_height = float(model.geom_pos[ground, 2])
    ground_contact = (
        ("friction", tuple(float(v) for v in model.geom_friction[ground])),
        ("solref", tuple(float(v) for v in model.geom_solref[ground])),
        ("solimp", tuple(float(v) for v in model.geom_solimp[ground])),
        ("solmix", (float(model.geom_solmix[ground]),)),
        ("condim", (int(model.geom_condim[ground]),)),
        ("priority", (int(model.geom_priority[ground]),)),
        ("margin", (float(model.geom_margin[ground]),)),
        ("gap", (float(model.geom_gap[ground]),)),
    )
    armature = np.unique(model.dof_armature[6:])
    if len(armature) != 1:
        raise ValueError(f"hinges with different armature {armature}; per-joint gains are not implemented")
    return RobotModel(
        mjcf=text,
        armature=float(armature[0]),
        geometry_stamp=hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        drives=tuple(drives),
        joint_names=tuple(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, model.njnt)),
        body_names=tuple(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, model.nbody)),
        root_height_m=float(model.qpos0[2]) - ground_height,
        ground_height_m=ground_height,
        total_mass_kg=float(model.body_mass.sum()),
        ground_contact=ground_contact,
    )


def robot_spec(mjcf: str | None = None) -> mujoco.MjSpec:
    """b's model as an editable spec for the parallel simulation.

    The ground, the torque motors and their cable tendons are removed: the scene supplies the
    ground, and the entity's actuators act on the joints with the transmission folded into
    their limits. An IMU site with a gyro and a velocimeter is added on the floating base.
    """
    spec = mujoco.MjSpec.from_string(load_robot_model(mjcf).mjcf)
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for tendon in list(spec.tendons):
        spec.delete(tendon)
    spec.delete(spec.geom("ground"))
    root = spec.body(ROOT_BODY)
    root.add_site(name=IMU_SITE, pos=(0.0, 0.0, 0.0), group=5)
    spec.add_sensor(name="imu_ang_vel", type=mujoco.mjtSensor.mjSENS_GYRO,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname=IMU_SITE)
    spec.add_sensor(name="imu_lin_vel", type=mujoco.mjtSensor.mjSENS_VELOCIMETER,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname=IMU_SITE)
    return spec


@dataclass(kw_only=True)
class SpringDcMotorActuatorCfg(DcMotorActuatorCfg):
    """A PD-controlled DC motor with an optional parallel spring on the joint.

    The motor torque follows b: a PD law clipped to the torque-speed line and to the stall
    torque. The spring is passive, so it is added after the clip. The motor's normalized
    temperature rise is integrated alongside; it is recorded and does not limit the torque.
    """

    spring_angle_rad: tuple[float, ...] = ()
    spring_torque_nm: tuple[float, ...] = ()
    rated_torque_nm: float
    t_fast_s: float
    t_slow_s: float
    fast_fraction: float

    def build(self, entity, target_ids, target_names):
        return SpringDcMotorActuator(self, entity, target_ids, target_names)


class SpringDcMotorActuator(DcMotorActuator[SpringDcMotorActuatorCfg]):
    def __init__(self, cfg, entity, target_ids, target_names):
        super().__init__(cfg, entity, target_ids, target_names)
        self._spring_torque: torch.Tensor | None = None
        self.motor_torque: torch.Tensor | None = None
        self.saturated: torch.Tensor | None = None
        self.theta_fast: torch.Tensor | None = None
        self.theta_slow: torch.Tensor | None = None

    @property
    def theta(self) -> torch.Tensor:
        """Normalized temperature rise: 1 is the steady state at the rated torque."""
        a = self.cfg.fast_fraction
        return a * self.theta_fast + (1.0 - a) * self.theta_slow

    def update(self, dt: float) -> None:
        super().update(dt)
        if self.motor_torque is None:
            return
        load = torch.square(self.motor_torque / self.cfg.rated_torque_nm)
        # Exact for a load held over the step.
        self.theta_fast = load + (self.theta_fast - load) * float(np.exp(-dt / self.cfg.t_fast_s))
        self.theta_slow = load + (self.theta_slow - load) * float(np.exp(-dt / self.cfg.t_slow_s))

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if self.theta_fast is not None:
            index = slice(None) if env_ids is None else env_ids
            self.theta_fast[index] = 0.0
            self.theta_slow[index] = 0.0

    def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
        # The simulator's own limit must admit the motor at stall plus the spring.
        spring_peak = max((abs(v) for v in self.cfg.spring_torque_nm), default=0.0)
        for target_name in target_names:
            self._mjs_actuators.append(create_motor_actuator(
                spec,
                target_name,
                effort_limit=self.cfg.effort_limit + spring_peak,
                armature=self.cfg.armature,
                frictionloss=self.cfg.frictionloss,
                viscous_damping=self.cfg.viscous_damping,
                transmission_type=self.cfg.transmission_type,
            ))

    def initialize(self, mj_model, model, data, device) -> None:
        super().initialize(mj_model, model, data, device)
        shape = (data.nworld, len(self._target_names))
        self.theta_fast = torch.zeros(shape, device=device)
        self.theta_slow = torch.zeros(shape, device=device)
        self.saturated = torch.zeros(shape, dtype=torch.bool, device=device)
        if self.cfg.spring_angle_rad:
            angles = self.cfg.spring_angle_rad
            if len(angles) != len(self.cfg.spring_torque_nm) or len(angles) < 2:
                raise ValueError("spring table: angles and torques must have the same length, at least 2")
            self._spring_low = angles[0]
            self._spring_step = (angles[-1] - angles[0]) / (len(angles) - 1)
            self._spring_torque = torch.tensor(self.cfg.spring_torque_nm, dtype=torch.float, device=device)

    def spring_torque(self, pos: torch.Tensor) -> torch.Tensor:
        """Generalized spring force at joint angle `pos`, by linear interpolation of the table."""
        if self._spring_torque is None:
            return torch.zeros_like(pos)
        last = self._spring_torque.numel() - 1
        cell = ((pos - self._spring_low) / self._spring_step).clamp(0.0, float(last))
        lower = cell.floor().long().clamp(max=last - 1)
        weight = cell - lower
        return torch.lerp(self._spring_torque[lower], self._spring_torque[lower + 1], weight)

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        self.motor_torque = super().compute(cmd)
        self.saturated = self.motor_torque != pd_torque(self.stiffness, self.damping, cmd)
        return self.motor_torque + self.spring_torque(cmd.pos)


def actuator_cfgs(robot: RobotModel, stiffness: float = STIFFNESS, damping: float = DAMPING,
                  ) -> tuple[SpringDcMotorActuatorCfg, ...]:
    """One actuator per driven joint, in b's actuator order."""
    return tuple(
        SpringDcMotorActuatorCfg(
            target_names_expr=(drive.joint,),
            stiffness=stiffness,
            damping=damping,
            effort_limit=drive.stall_torque_nm,
            saturation_effort=drive.stall_torque_nm,
            velocity_limit=drive.no_load_speed_rad_s,
            spring_angle_rad=drive.spring_angle_rad,
            spring_torque_nm=drive.spring_torque_nm,
            rated_torque_nm=drive.rated_torque_nm,
            t_fast_s=drive.t_fast_s,
            t_slow_s=drive.t_slow_s,
            fast_fraction=drive.fast_fraction,
        )
        for drive in robot.drives
    )


def drive_actuators(entity) -> list[SpringDcMotorActuator]:
    actuators = [a for a in entity.actuators if isinstance(a, SpringDcMotorActuator)]
    if len(actuators) != len(entity.actuators):
        raise ValueError("the robot has actuators that are not d3's spring DC motors")
    return actuators


def robot_entity_cfg(mjcf: str | None = None, stiffness: float = STIFFNESS, damping: float = DAMPING) -> EntityCfg:
    """The robot standing at the origin of its environment."""
    robot = load_robot_model(mjcf)
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, robot.root_height_m),
            joint_pos={".*": 0.0},
            joint_vel={".*": 0.0},
        ),
        spec_fn=lambda: robot_spec(robot.mjcf),
        articulation=EntityArticulationInfoCfg(
            actuators=actuator_cfgs(robot, stiffness, damping),
            soft_joint_pos_limit_factor=1.0,
        ),
    )
