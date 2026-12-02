#!/usr/bin/env -S uv run python
"""One-click MuJoCo viewer launcher.

Run `python -m src.components.b_mujoco_sim.view_mujoco`. It refreshes the default MuJoCo stand model and opens
MuJoCo's native GUI with every joint held at the exported pose, so the body stands under gravity.
Pass `--no-hold` for the raw torque-slider model.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from src.components.z_common.dog_description import DEFAULT_DESCRIPTION_PATH, load_dog_description
from src.components.z_common import mass_model as basic_motion
from src.components.a_basic_motion import ik_control as ik
from src.components.b_mujoco_sim import mujoco_contact as mujoco
OUT_DIR = Path("artifacts/mujoco/mujoco_viewer")


def build_default_case(cable_speedup: float = 1.0) -> mujoco.MujocoCase:
    """The default model. `cable_speedup` is a what-if that leaves the body description alone:
    the knee and toe spools are made that many times larger than their joint pulleys, so those
    joints turn that many times faster and give that many times less torque."""
    if cable_speedup <= 0.0:
        raise ValueError("cable_speedup must be > 0")
    description = load_dog_description(DEFAULT_DESCRIPTION_PATH)
    selection = description.catalog_selection()
    if cable_speedup != 1.0:
        for joint_type in ("knee_bend", "toe_bend"):
            cable = selection["tendons"][joint_type]
            cable["spool_radius_m"] = float(cable["joint_pulley_radius_m"]) * cable_speedup
    catalog = basic_motion.load_catalog(
        basic_motion.DEFAULT_MATERIALS_PATH,
        basic_motion.DEFAULT_ACTUATORS_PATH,
        basic_motion.DEFAULT_BATTERIES_PATH,
        **selection,
    )
    return mujoco.build_mujoco_case(
        description,
        catalog,
        out_dir=OUT_DIR,
        primitive="stand",
        frame_count=5,
        duration_s=1.0,
        waist_yaw_deg=0.0,
        waist_pitch_deg=0.0,
        swing_leg="front_left",
        step_length_m=0.040,
        step_height_m=0.025,
        min_torque_margin=1.0,
        min_joint_limit_margin_deg=1.0,
        ik_tolerance_m=1e-4,
        friction_coeff=mujoco.DEFAULT_FOOT_FRICTION,
        run_mujoco=False,
        mujoco_duration_s=0.02,
    )


WALK_STEP_LENGTH_M = 0.030
WALK_STEP_HEIGHT_M = 0.020
# The crawl lifts its feet a little less: with the battery and the controller on the rear half
# the rear toe joint is the tight one, and 18 mm keeps it 2 degrees inside its limit.
CRAWL_STEP_HEIGHT_M = 0.018
WALK_SETTLE_S = 0.5


TROT_SWING_TIME_S = 0.15
TROT_OVERLAP_TIME_S = 0.05
TROT_FRAME_DT_S = 0.01


def build_default_walk(cycles: int = 2, gait: str = "crawl") -> ik.IkCase:
    """The walk the default model does, starting from the pose the model is exported in.

    `crawl` is the static crawl; `trot` swings diagonal pairs and is not statically stable.
    """
    if gait not in {"crawl", "trot"}:
        raise ValueError(f"unknown gait: {gait}")
    description = load_dog_description(DEFAULT_DESCRIPTION_PATH)
    catalog = basic_motion.load_catalog(
        basic_motion.DEFAULT_MATERIALS_PATH,
        basic_motion.DEFAULT_ACTUATORS_PATH,
        basic_motion.DEFAULT_BATTERIES_PATH,
        **description.catalog_selection(),
    )
    if gait == "trot":
        return ik.build_ik_case(
            description, catalog, out_dir=OUT_DIR, primitive="trot_walk", cycles=cycles,
            step_length_m=WALK_STEP_LENGTH_M, step_height_m=WALK_STEP_HEIGHT_M,
            swing_time_s=TROT_SWING_TIME_S, overlap_time_s=TROT_OVERLAP_TIME_S, frame_dt_s=TROT_FRAME_DT_S,
        )
    return ik.build_ik_case(
        description, catalog, out_dir=OUT_DIR, primitive="crawl_walk", cycles=cycles,
        step_length_m=WALK_STEP_LENGTH_M, step_height_m=CRAWL_STEP_HEIGHT_M,
    )


def infeasible_frames(walk: ik.IkCase) -> list[int]:
    """Frames that fail a's feasibility check. A trot is allowed to fail the support-polygon
    check while a diagonal pair is in the air; every other failure counts for both gaits."""
    allowed = {"support_polygon"} if walk.primitive == "trot_walk" else set()
    return [frame.frame_index for frame in walk.frames if set(frame.safety.failure_reasons) - allowed]


def launch_walk_viewer(mjcf_path: Path, walk: ik.IkCase) -> None:
    """Open MuJoCo's GUI and do the walk once, then keep standing at the last frame."""
    import mujoco as mj
    import mujoco.viewer as mj_viewer
    import numpy as np

    unsafe = infeasible_frames(walk)
    if unsafe:
        raise ValueError(f"walk has frames that fail the feasibility check: {unsafe[:10]}")
    model = mj.MjModel.from_xml_path(str(mjcf_path))
    data = mj.MjData(model)
    hold = mujoco.StandingHold(model, data)
    times, targets = mujoco.trajectory_joint_targets(model, walk.frames)

    def control(m, d) -> None:
        clock = d.time - WALK_SETTLE_S
        hold.target_qpos = np.array([np.interp(clock, times, targets[:, column]) for column in range(m.nu)])
        hold.apply(m, d)

    mj.set_mjcb_control(control)
    try:
        mj_viewer.launch(model, data)
    finally:
        mj.set_mjcb_control(None)


JUMP_CROUCH_DROP_M = 0.040


class GifRecorder:
    """Collects offscreen frames from a headless simulation and writes them as a GIF."""

    def __init__(self, frame_dt_s: float = 0.02, width: int = 720, height: int = 480) -> None:
        self.frame_dt_s = frame_dt_s
        self.size = (width, height)
        self.frames: list = []
        self.renderer = None
        self.next_time_s = 0.0

    def __call__(self, model, data) -> None:
        import mujoco as mj
        from PIL import Image

        if self.renderer is None:
            model.vis.global_.offwidth, model.vis.global_.offheight = self.size
            self.renderer = mj.Renderer(model, self.size[1], self.size[0])
        if data.time < self.next_time_s:
            return
        self.next_time_s = data.time + self.frame_dt_s
        camera = mj.MjvCamera()
        camera.type = mj.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = (0.05, 0.0, 0.16)
        camera.azimuth, camera.elevation, camera.distance = 110.0, -8.0, 0.95
        self.renderer.update_scene(data, camera=camera)
        self.frames.append(Image.fromarray(self.renderer.render()))

    def save(self, path: Path) -> None:
        if not self.frames:
            raise ValueError("no frames were recorded")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.frames[0].save(path, save_all=True, append_images=self.frames[1:],
                            duration=int(round(self.frame_dt_s * 1000)), loop=0)
        self.renderer.close()


def run_jump(mjcf_path: Path, crouch_drop_m: float, gif_path: Path, full_stroke: bool = False) -> mujoco.JumpResult:
    """Simulate a standing jump headless, record it, and print how high it went."""
    description = load_dog_description(DEFAULT_DESCRIPTION_PATH)
    recorder = GifRecorder()
    result = mujoco.simulate_jump(mjcf_path, description, crouch_drop_m, on_step=recorder, synchronized=full_stroke)
    recorder.save(gif_path)
    body_height = description.viewer.body_z_m
    print(f"crouch: {crouch_drop_m * 1000:.0f} mm, took off: {result.took_off}")
    print(f"jump height (COM rise above standing): {result.apex_com_rise_m * 1000:.1f} mm "
          f"= {result.apex_com_rise_m / body_height:.2f} body heights (hip height {body_height * 1000:.0f} mm)")
    print(f"COM rise after the last foot left the ground: {result.flight_com_rise_m * 1000:.1f} mm")
    print(f"foot clearance: {result.max_foot_clearance_m * 1000:.1f} mm, take-off speed: {result.takeoff_speed_m_s:.2f} m/s, "
          f"airborne: {result.airborne_time_s:.2f} s")
    if result.non_foot_ground_contacts:
        print(f"parts other than feet touched the ground: {', '.join(result.non_foot_ground_contacts)}")
    print(f"recording: {gif_path}")
    return result


def export_motion_loads(mjcf_path: Path, out_dir: Path) -> dict[str, mujoco.PeakLoadRecorder]:
    """Simulate standing, both walks and the jump, and write their peak loads for the structure."""
    import mujoco as mj

    description = load_dog_description(DEFAULT_DESCRIPTION_PATH)
    recorders = {name: mujoco.PeakLoadRecorder() for name in ("stand", "crawl_walk", "trot_walk", "jump")}
    model = mj.MjModel.from_xml_path(str(mjcf_path))
    data = mj.MjData(model)
    hold = mujoco.StandingHold(model, data)
    while data.time < 2.0:
        hold.apply(model, data)
        mj.mj_step(model, data)
        if data.time >= 1.0:  # after the body has settled
            recorders["stand"](model, data)
    weight_n = float(model.body_mass.sum()) * mujoco.GRAVITY_M_S2
    mujoco.simulate_trajectory(mjcf_path, build_default_walk(2, "crawl").frames, on_step=recorders["crawl_walk"])
    mujoco.simulate_trajectory(mjcf_path, build_default_walk(4, "trot").frames, on_step=recorders["trot_walk"])
    mujoco.simulate_jump(mjcf_path, description, JUMP_CROUCH_DROP_M, on_step=recorders["jump"])
    mujoco.write_motion_loads(recorders, weight_n, out_dir / "motion_foot_loadcases.csv",
                              out_dir / "motion_actuator_loads.csv")
    return recorders


# The running gait used to size the battery: the fastest trot whose plan passes a's checks.
RUN_STEP_LENGTH_M = 0.080
RUN_STEP_HEIGHT_M = 0.025
RUN_SWING_TIME_S = 0.10
RUN_OVERLAP_TIME_S = 0.02
# Endurance asked of the battery: 30 minutes of running, sized as 50 to allow for capacity fade.
ENDURANCE_MINUTES = 50.0
# Assumed efficiency of the step-up / step-down converters between the battery and the actuators.
CONVERTER_EFFICIENCY = 0.90


def build_run(cycles: int = 10) -> ik.IkCase:
    description = load_dog_description(DEFAULT_DESCRIPTION_PATH)
    catalog = basic_motion.load_catalog(
        basic_motion.DEFAULT_MATERIALS_PATH,
        basic_motion.DEFAULT_ACTUATORS_PATH,
        basic_motion.DEFAULT_BATTERIES_PATH,
        **description.catalog_selection(),
    )
    return ik.build_ik_case(
        description, catalog, out_dir=OUT_DIR, primitive="trot_walk", cycles=cycles,
        step_length_m=RUN_STEP_LENGTH_M, step_height_m=RUN_STEP_HEIGHT_M,
        swing_time_s=RUN_SWING_TIME_S, overlap_time_s=RUN_OVERLAP_TIME_S, frame_dt_s=TROT_FRAME_DT_S,
    )


def measure_power(mjcf_path: Path) -> dict[str, mujoco.PowerRecorder]:
    """Electrical power of the actuators while standing and while running."""
    import mujoco as mj

    description = load_dog_description(DEFAULT_DESCRIPTION_PATH)
    catalog = basic_motion.load_catalog(
        basic_motion.DEFAULT_MATERIALS_PATH,
        basic_motion.DEFAULT_ACTUATORS_PATH,
        basic_motion.DEFAULT_BATTERIES_PATH,
        **description.catalog_selection(),
    )
    recorders = {"stand": mujoco.PowerRecorder(catalog), "run": mujoco.PowerRecorder(catalog)}
    model = mj.MjModel.from_xml_path(str(mjcf_path))
    data = mj.MjData(model)
    hold = mujoco.StandingHold(model, data)
    while data.time < 3.0:
        hold.apply(model, data)
        mj.mj_step(model, data)
        if data.time >= 1.0:
            recorders["stand"](model, data)
    run = build_run()
    unsafe = infeasible_frames(run)
    if unsafe:
        raise ValueError(f"the running gait has frames that fail the feasibility check: {unsafe[:10]}")
    mujoco.simulate_trajectory(mjcf_path, run.frames, on_step=recorders["run"])
    return recorders


@dataclass(frozen=True)
class BatteryLoad:
    """What one battery powers while running, and how long it lasts doing so."""

    slot: str
    name: str
    feeds: tuple[str, ...]
    # At the actuators, before the converters between this battery and them.
    actuator_power_w: float
    converter_efficiency: float
    electronics_power_w: float
    usable_wh: float
    # What the battery can deliver indefinitely; a power bank's headline rating may hold for
    # minutes only.
    continuous_power_w: float

    @property
    def power_w(self) -> float:
        return self.actuator_power_w / self.converter_efficiency + self.electronics_power_w

    @property
    def endurance_minutes(self) -> float:
        return 60.0 * self.usable_wh / self.power_w

    def required_wh(self, minutes: float) -> float:
        return self.power_w * minutes / 60.0


@dataclass(frozen=True)
class EnduranceBudget:
    """Where the batteries' energy goes while running, and how long it lasts. Each battery
    powers its own load groups; the robot stops when the first one is empty."""

    batteries: tuple[BatteryLoad, ...]
    electronics_without_power_figure: tuple[str, ...]

    @property
    def actuator_power_w(self) -> float:
        return sum(battery.actuator_power_w for battery in self.batteries)

    @property
    def electronics_power_w(self) -> float:
        return sum(battery.electronics_power_w for battery in self.batteries)

    @property
    def battery_power_w(self) -> float:
        return sum(battery.power_w for battery in self.batteries)

    @property
    def endurance_minutes(self) -> float:
        return min(battery.endurance_minutes for battery in self.batteries)


def actuator_feed_name(voltage_v: float) -> str:
    """The load group of the actuators on one supply rail, as written in a battery's `feeds`."""
    return f"actuators_{voltage_v:g}v"


def endurance_budget(run: mujoco.PowerRecorder) -> EnduranceBudget:
    """Battery power while running, per battery: the actuators it feeds through the converters,
    plus the electronics it feeds (those the electronics list gives a power figure for). Usable
    capacity and continuous power come from the battery list. Every load group has to be fed by
    exactly one battery, and no battery may be asked for more than its continuous power."""
    description = load_dog_description(DEFAULT_DESCRIPTION_PATH)
    catalog = basic_motion.load_catalog(
        basic_motion.DEFAULT_MATERIALS_PATH,
        basic_motion.DEFAULT_ACTUATORS_PATH,
        basic_motion.DEFAULT_BATTERIES_PATH,
        **description.catalog_selection(),
    )
    electronics_power = 0.0
    unknown = []
    for item in catalog.electronics:
        raw = str(item.properties.get("power_w", "")).strip()
        if raw in {"", "—", "-"}:
            unknown.append(item.name)
        else:
            electronics_power += float(raw)
    groups = {"electronics": electronics_power}
    actuator_groups = {actuator_feed_name(voltage): power for voltage, power in run.mean_power_by_voltage_w.items()}
    groups.update(actuator_groups)
    fed_by: dict[str, list[str]] = {group: [] for group in groups}
    for battery in catalog.batteries:
        for feed in battery.feeds:
            if feed not in groups:
                raise ValueError(f"battery slot {battery.slot}: feeds names {feed!r}, which is not a load group of "
                                 f"this body; the load groups are {', '.join(sorted(groups))}")
            fed_by[feed].append(battery.slot)
    for group, slots in fed_by.items():
        if len(slots) != 1:
            raise ValueError(f"load group {group} must be fed by exactly one battery; it is fed by "
                             f"{', '.join(slots) if slots else 'none'}")

    def battery_number(battery: basic_motion.Battery, column: str) -> float:
        raw = str(battery.properties.get(column, "")).strip()
        try:
            return float(raw)
        except ValueError as exc:
            raise ValueError(f"battery {battery.name}: {column} is required in the battery list, got {raw!r}") from exc

    loads = []
    for battery in catalog.batteries:
        load = BatteryLoad(
            slot=battery.slot,
            name=battery.name,
            feeds=battery.feeds,
            actuator_power_w=sum(actuator_groups[feed] for feed in battery.feeds if feed in actuator_groups),
            converter_efficiency=CONVERTER_EFFICIENCY,
            electronics_power_w=electronics_power if "electronics" in battery.feeds else 0.0,
            usable_wh=battery_number(battery, "usable_capacity_wh"),
            continuous_power_w=battery_number(battery, "continuous_power_w"),
        )
        if load.power_w > load.continuous_power_w:
            raise ValueError(f"battery slot {battery.slot} ({battery.name}) is asked for {load.power_w:.1f} W while "
                             f"running, more than its continuous power of {load.continuous_power_w:.1f} W")
        loads.append(load)
    return EnduranceBudget(batteries=tuple(loads), electronics_without_power_figure=tuple(unknown))


def print_power(mjcf_path: Path) -> dict[str, mujoco.PowerRecorder]:
    recorders = measure_power(mjcf_path)
    for motion, recorder in recorders.items():
        mechanical = recorder.mechanical_energy_j / recorder.duration_s
        idle = recorder.idle_energy_j / recorder.duration_s
        print(f"{motion}: mean {recorder.mean_power_w:.1f} W = mechanical {mechanical:.1f} + winding loss "
              f"{recorder.mean_power_w - mechanical - idle:.1f} + idle {idle:.1f}; peak {recorder.peak_power_w:.0f} W")
    run = recorders["run"]
    for voltage, power in sorted(run.mean_power_by_voltage_w.items()):
        print(f"run, {actuator_feed_name(voltage)}: mean {power:.1f} W")
    budget = endurance_budget(run)
    for battery in budget.batteries:
        print(f"battery {battery.slot} ({battery.name}) feeds {', '.join(battery.feeds)}: {battery.power_w:.1f} W "
              f"= actuators {battery.actuator_power_w:.1f} W / {battery.converter_efficiency:.2f} converter efficiency "
              f"+ electronics {battery.electronics_power_w:.1f} W; continuous limit {battery.continuous_power_w:.1f} W; "
              f"{ENDURANCE_MINUTES:.0f} min needs {battery.required_wh(ENDURANCE_MINUTES):.1f} Wh of "
              f"{battery.usable_wh:.1f} Wh usable, lasts {battery.endurance_minutes:.0f} min")
    print(f"all batteries while running: {budget.battery_power_w:.1f} W; endurance {budget.endurance_minutes:.0f} min "
          f"(the first battery to run empty)")
    if budget.electronics_without_power_figure:
        print(f"no power figure in the electronics list for: {', '.join(budget.electronics_without_power_figure)}")
    if run.without_idle_figure:
        print(f"no idle-current figure in the joint list for: {', '.join(run.without_idle_figure)}")
    return recorders


def print_interference(mjcf_path: Path, poses: int) -> mujoco.InterferenceSweep:
    """Sweep the joint ranges for actuator envelopes that run into each other and print the pairs."""
    sweep = mujoco.sweep_actuator_interference(mjcf_path, poses=poses)
    print(f"stance pose: {len(sweep.stance_pairs)} interfering pairs")
    for pair in sweep.stance_pairs:
        print(f"  {pair.max_depth_m * 1000:6.1f} mm  {pair.first} x {pair.second}")
    print(f"{sweep.poses} random poses inside the joint limits: {len(sweep.pairs)} interfering pairs")
    print("  deepest overlap, share of poses, pair")
    for pair in sweep.pairs:
        print(f"  {pair.max_depth_m * 1000:6.1f} mm  {pair.pose_fraction * 100:5.1f}%  {pair.first} x {pair.second}")
    return sweep


def launch_jump_viewer(mjcf_path: Path, crouch_drop_m: float, full_stroke: bool = False) -> None:
    """Open MuJoCo's GUI and jump on the spot, again and again, printing each jump's height."""
    import mujoco as mj
    import mujoco.viewer as mj_viewer

    description = load_dog_description(DEFAULT_DESCRIPTION_PATH)
    body_height = description.viewer.body_z_m
    print("solving the crouch and extension poses (a few seconds)...")
    poses = mujoco.jump_poses(description, crouch_drop_m)
    model = mj.MjModel.from_xml_path(str(mjcf_path))
    data = mj.MjData(model)

    def report(rise_m: float, takeoff_speed_m_s: float) -> None:
        print(f"jump height: {rise_m * 1000:.1f} mm = {rise_m / body_height:.2f} body heights, "
              f"take-off speed {takeoff_speed_m_s:.2f} m/s")

    controller = mujoco.JumpController(model, data, poses, synchronized=full_stroke, on_jump=report)
    mj.set_mjcb_control(controller.apply)
    try:
        mj_viewer.launch(model, data)
    finally:
        mj.set_mjcb_control(None)


def launch_viewer(mjcf_path: Path, hold: bool = True) -> None:
    """Open MuJoCo's GUI. With `hold`, every joint is held at the exported pose so the body stands."""
    import mujoco as mj
    import mujoco.viewer as mj_viewer

    if not hold:
        mj_viewer.launch_from_path(str(mjcf_path))
        return
    model = mj.MjModel.from_xml_path(str(mjcf_path))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    qpos_adr, _dof_adr = mujoco.actuated_joint_addresses(model)
    target = data.qpos[qpos_adr].copy()
    springs = mujoco.KneeSpringField(model)

    def control(m, d) -> None:
        d.ctrl[:] = mujoco.position_hold_torques(m, d, target)
        springs.apply(d)

    mj.set_mjcb_control(control)
    try:
        mj_viewer.launch(model, data)
    finally:
        mj.set_mjcb_control(None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-hold", action="store_true",
                        help="Open the model without the joint position hold; the control sliders are then raw torques.")
    parser.add_argument("--walk", action="store_true", help="Walk instead of standing still.")
    parser.add_argument("--gait", choices=("crawl", "trot"), default="crawl",
                        help="With --walk: static crawl (one leg at a time) or trot (diagonal pairs).")
    parser.add_argument("--cycles", type=int, default=2, help="With --walk: number of gait cycles.")
    parser.add_argument("--jump", action="store_true",
                        help="Jump on the spot in the MuJoCo window, repeatedly; each jump's height is printed.")
    parser.add_argument("--record", action="store_true",
                        help="With --jump: no window; simulate one jump, print the numbers and save a GIF.")
    parser.add_argument("--crouch-mm", type=float, default=JUMP_CROUCH_DROP_M * 1000,
                        help="With --jump: how far the body crouches before the push.")
    parser.add_argument("--cable-speedup", type=float, default=1.0,
                        help="With --jump: what-if, knee and toe cables geared this many times faster "
                             "(and weaker). Does not change the body description.")
    parser.add_argument("--full-stroke", action="store_true",
                        help="With --jump: pace every joint to the slowest one so the feet stay planted "
                             "until the legs are straight, instead of sending all joints to extension at once.")
    parser.add_argument("--loads", action="store_true",
                        help="No window: simulate standing, both walks and the jump, and write their peak "
                             "ground reactions and actuator loads for the structural analysis.")
    parser.add_argument("--power", action="store_true",
                        help="No window: electrical power while standing and running, and the energy for the "
                             "endurance target.")
    parser.add_argument("--interference", action="store_true",
                        help="No window: sweep the joint ranges for actuator envelopes that collide.")
    parser.add_argument("--poses", type=int, default=20000, help="With --interference: number of random poses.")
    args = parser.parse_args(argv)
    if sum((args.jump, args.walk, args.loads, args.interference, args.power)) > 1:
        parser.error("--walk, --jump, --loads, --interference and --power are separate modes; pick one")
    if args.loads or args.interference or args.power:
        case = build_default_case()
        if args.power:
            print_power(case.mjcf_path)
            return 0
        if args.interference:
            print_interference(case.mjcf_path, args.poses)
            return 0
        recorders = export_motion_loads(case.mjcf_path, OUT_DIR)
        for motion, recorder in recorders.items():
            foot = max(recorder.foot_force_n.values(), key=lambda force: float((force ** 2).sum()))
            joint, torque = max(recorder.actuator_torque_nm.items(), key=lambda item: item[1])
            print(f"{motion}: peak ground reaction {float((foot ** 2).sum()) ** 0.5:.1f} N, "
                  f"peak actuator torque {torque:.2f} N·m ({joint.removesuffix('_motor')})")
        print(f"wrote {OUT_DIR / 'motion_foot_loadcases.csv'} and {OUT_DIR / 'motion_actuator_loads.csv'}")
        return 0
    if args.jump and (args.walk or args.no_hold):
        parser.error("--jump cannot be combined with --walk or --no-hold")
    if args.jump:
        case = build_default_case(args.cable_speedup)
        if args.cable_speedup != 1.0:
            print(f"what-if: knee and toe cables geared {args.cable_speedup:g}x for speed")
        if args.record:
            run_jump(case.mjcf_path, args.crouch_mm / 1000.0, OUT_DIR / "jump.gif", args.full_stroke)
        else:
            print(f"Opening MuJoCo viewer: {case.mjcf_path}")
            launch_jump_viewer(case.mjcf_path, args.crouch_mm / 1000.0, args.full_stroke)
        return 0
    if args.walk and args.no_hold:
        parser.error("--walk needs the joint position controller; do not combine it with --no-hold")
    case = build_default_case()
    print(f"Opening MuJoCo viewer: {case.mjcf_path}")
    if args.walk:
        launch_walk_viewer(case.mjcf_path, build_default_walk(args.cycles, args.gait))
    else:
        launch_viewer(case.mjcf_path, hold=not args.no_hold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
