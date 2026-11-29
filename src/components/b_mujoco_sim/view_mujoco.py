#!/usr/bin/env -S uv run python
"""One-click MuJoCo viewer launcher.

Run `python -m src.components.b_mujoco_sim.view_mujoco`. It refreshes the default MuJoCo stand model and opens
MuJoCo's native GUI with every joint held at the exported pose, so the body stands under gravity.
Pass `--no-hold` for the raw torque-slider model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.components.z_common.dog_description import DEFAULT_DESCRIPTION_PATH, load_dog_description
from src.components.z_common import mass_model as basic_motion
from src.components.a_basic_motion import ik_control as ik
from src.components.b_mujoco_sim import mujoco_contact as mujoco
OUT_DIR = Path("artifacts/mujoco/mujoco_viewer")


def build_default_case() -> mujoco.MujocoCase:
    description = load_dog_description(DEFAULT_DESCRIPTION_PATH)
    catalog = basic_motion.load_catalog(
        basic_motion.DEFAULT_MATERIALS_PATH,
        basic_motion.DEFAULT_ACTUATORS_PATH,
        basic_motion.DEFAULT_BATTERIES_PATH,
        **description.catalog_selection(),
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
        viewer_safe=True,
    )


WALK_STEP_LENGTH_M = 0.030
WALK_STEP_HEIGHT_M = 0.020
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
        step_length_m=WALK_STEP_LENGTH_M, step_height_m=WALK_STEP_HEIGHT_M,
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
    args = parser.parse_args(argv)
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
