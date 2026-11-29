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
    args = parser.parse_args(argv)
    case = build_default_case()
    print(f"Opening MuJoCo viewer: {case.mjcf_path}")
    launch_viewer(case.mjcf_path, hold=not args.no_hold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
