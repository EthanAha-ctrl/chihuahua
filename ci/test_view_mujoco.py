import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import yaml

from src.components.b_mujoco_sim import mujoco_contact, view_mujoco
from src.components.z_common import mass_model
class ViewMujocoLauncherTest(unittest.TestCase):
    FOOT_CONTACT_NAMES = {
        "front_left_foot_contact",
        "front_right_foot_contact",
        "rear_left_foot_contact",
        "rear_right_foot_contact",
    }

    def test_default_launcher_case_writes_loadable_mjcf(self):
        case = view_mujoco.build_default_case()
        self.assertTrue(case.mjcf_path.is_file())

        model = mujoco.MjModel.from_xml_path(str(case.mjcf_path))
        self.assertEqual(model.nu, 21)
        self.assertEqual(model.njnt, 23)
        self.assertEqual(model.nq, 29)
        self.assertEqual(model.neq, 1)
        self.assertAlmostEqual(float(model.opt.gravity[2]), -9.80665, places=5)
        self.assertGreaterEqual(model.ngeom, 4)

        root = ET.parse(case.mjcf_path).getroot()
        geom_names = {geom.attrib.get("name", "") for geom in root.findall(".//geom")}
        self.assertFalse(any(name.endswith("_marker") for name in geom_names))
        self.assertFalse(any(name.startswith("payload_") for name in geom_names))
        foot_names = {name for name in geom_names if name.endswith("_foot_contact")}
        self.assertEqual(foot_names, self.FOOT_CONTACT_NAMES)
        self.assertFalse(any("foot_anchor" in name for name in geom_names))

        foot_geoms = [geom for geom in root.findall(".//geom") if geom.attrib.get("name", "").endswith("_foot_contact")]
        self.assertTrue(all(geom.attrib.get("contype") == "1" for geom in foot_geoms))
        self.assertTrue(all(geom.attrib.get("conaffinity") == "1" for geom in foot_geoms))
        for foot_name in self.FOOT_CONTACT_NAMES:
            leg_name = foot_name.removesuffix("_foot_contact")
            self.assertIsNotNone(root.find(f".//body[@name='{leg_name}_toe_body']/geom[@name='{foot_name}']"))
        structure_geoms = [geom for geom in root.findall(".//geom") if geom.attrib.get("material") == "structure"]
        self.assertGreater(len(structure_geoms), 0)
        self.assertTrue(all(geom.attrib.get("contype") == "1" for geom in structure_geoms))
        self.assertTrue(all(geom.attrib.get("conaffinity") == "1" for geom in structure_geoms))

        equality_names = {item.attrib.get("name", "") for item in root.findall("./equality/*")}
        self.assertEqual(equality_names, {"head_claw_lower_follows_head_claw"})

        self.assertEqual(root.findall("./actuator/position"), [])
        motors = root.findall("./actuator/motor")
        # A motor drives a joint directly, or the cable named after the joint.
        motor_joints = {motor.attrib["joint"] if "joint" in motor.attrib else motor.attrib["tendon"].removesuffix("_cable") for motor in motors}
        self.assertEqual(len(motors), 21)
        self.assertIn("waist_yaw", motor_joints)
        self.assertIn("waist_pitch", motor_joints)
        self.assertIn("neck_yaw", motor_joints)
        self.assertIn("neck_pitch", motor_joints)
        self.assertIn("head_claw", motor_joints)
        self.assertNotIn("head_claw_lower", motor_joints)
        self.assertTrue(all("kp" not in motor.attrib for motor in motors))
        self.assertTrue(all("forcerange" in motor.attrib for motor in motors))

        body_names = {body.attrib.get("name", "") for body in root.findall(".//body")}
        self.assertFalse(any(name.startswith("joint_stub_") for name in body_names))
        self.assertFalse(any(name.endswith("_foot_anchor") for name in body_names))
        for leg in ("front_left", "front_right", "rear_left", "rear_right"):
            self.assertNotIn(f"{leg}_hip_body", body_names)
            self.assertIn(f"{leg}_hip_ab_body", body_names)
            self.assertIn(f"{leg}_hip_pitch_body", body_names)
            for suffix in ("hip_ab", "hip_pitch", "knee", "toe"):
                body = root.find(f".//body[@name='{leg}_{suffix}_body']")
                self.assertIsNotNone(body)
                self.assertEqual(len(body.findall("joint")), 1)

    def test_default_launcher_case_stands_under_position_hold(self):
        case = view_mujoco.build_default_case()
        result = mujoco_contact.simulate_position_hold(case.mjcf_path, duration_s=3.0)

        # Only the four feet touch the ground and together they carry the weight.
        self.assertEqual(set(result.ground_contact_geoms), self.FOOT_CONTACT_NAMES)
        self.assertAlmostEqual(result.ground_normal_force_n, result.weight_n, delta=0.02 * result.weight_n)
        self.assertGreater(result.root_height_change_m, -0.02)
        self.assertLess(result.max_joint_error_rad, 0.09)

        # Holding the stance stays within every actuator's continuous torque.
        description = mass_model.load_dog_description(mass_model.DEFAULT_DESCRIPTION_PATH)
        catalog = mass_model.load_catalog(
            mass_model.DEFAULT_MATERIALS_PATH,
            mass_model.DEFAULT_ACTUATORS_PATH,
            mass_model.DEFAULT_BATTERIES_PATH,
            **description.catalog_selection(),
        )
        for name, rms in result.rms_torque_nm.items():
            joint = name.removesuffix("_motor")
            continuous = mass_model.actuator_for_joint(catalog, joint).continuous_torque_nm
            self.assertLess(rms, continuous, name)

    def test_default_launcher_case_draws_every_actuator_envelope(self):
        case = view_mujoco.build_default_case()
        model = mujoco.MjModel.from_xml_path(str(case.mjcf_path))
        description = mass_model.load_dog_description(mass_model.DEFAULT_DESCRIPTION_PATH)
        catalog = mass_model.load_catalog(
            mass_model.DEFAULT_MATERIALS_PATH,
            mass_model.DEFAULT_ACTUATORS_PATH,
            mass_model.DEFAULT_BATTERIES_PATH,
            **description.catalog_selection(),
        )
        self.assertEqual(model.nu, 21)
        for index in range(model.nu):
            joint = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, index).removesuffix("_motor")
            geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{joint}_envelope")
            self.assertGreaterEqual(geom, 0, joint)
            # Visual only: no contact.
            self.assertEqual(int(model.geom_contype[geom]), 0, joint)
            self.assertEqual(int(model.geom_conaffinity[geom]), 0, joint)
            actuator = mass_model.actuator_for_joint(catalog, joint)
            shape, size = mass_model.actuator_envelope_size(actuator)
            if shape == "cylinder":
                self.assertEqual(int(model.geom_type[geom]), int(mujoco.mjtGeom.mjGEOM_CYLINDER), joint)
                np.testing.assert_allclose(model.geom_size[geom][:2], [size[0] / 2, size[1] / 2], atol=1e-9)
            else:
                self.assertEqual(int(model.geom_type[geom]), int(mujoco.mjtGeom.mjGEOM_BOX), joint)
                np.testing.assert_allclose(model.geom_size[geom], [value / 2 for value in size], atol=1e-9)
        # The envelopes carry no mass: the bodies keep the mass-model total.
        self.assertAlmostEqual(float(model.body_mass.sum()), case.ik_case.frames[0].model.total_mass_kg, places=8)

    def test_default_model_walks_two_crawl_cycles_without_falling(self):
        case = view_mujoco.build_default_case()
        walk = view_mujoco.build_default_walk(cycles=2)
        # Every frame of the plan passes a's feasibility check, and one leg is in the air at a time.
        self.assertEqual([f.frame_index for f in walk.frames if not f.safety.safe_to_execute], [])
        self.assertTrue(all(len(frame.support_legs) >= 3 for frame in walk.frames))
        self.assertTrue(any(len(frame.support_legs) == 3 for frame in walk.frames))
        planned = 2 * view_mujoco.WALK_STEP_LENGTH_M
        self.assertAlmostEqual(walk.frames[-1].body_xy_m[0], planned, places=9)

        result = mujoco_contact.simulate_trajectory(case.mjcf_path, walk.frames)
        # It moved forward by most of the planned distance, in a straight line.
        self.assertGreater(float(result.root_displacement_m[0]), 0.7 * planned)
        self.assertLess(float(result.root_displacement_m[0]), 1.1 * planned)
        self.assertLess(abs(float(result.root_displacement_m[1])), 0.010)
        # It did not fall: only feet touched the ground, the body stayed up and level.
        self.assertEqual(result.non_foot_ground_contacts, ())
        self.assertLess(result.initial_root_height_m - result.min_root_height_m, 0.020)
        self.assertLess(result.max_tilt_deg, 12.0)
        # No actuator was asked for more than its peak torque.
        description = mass_model.load_dog_description(mass_model.DEFAULT_DESCRIPTION_PATH)
        catalog = mass_model.load_catalog(
            mass_model.DEFAULT_MATERIALS_PATH,
            mass_model.DEFAULT_ACTUATORS_PATH,
            mass_model.DEFAULT_BATTERIES_PATH,
            **description.catalog_selection(),
        )
        for name, peak in result.peak_torque_nm.items():
            limit = mass_model.actuator_for_joint(catalog, name.removesuffix("_motor")).max_torque_nm
            self.assertLess(peak, limit, name)

    def test_default_model_trots_four_cycles_without_falling(self):
        case = view_mujoco.build_default_case()
        walk = view_mujoco.build_default_walk(cycles=4, gait="trot")
        # Diagonal pairs swing together; the only feasibility check a trot may fail is the
        # support polygon, and it does fail it whenever a pair is in the air.
        self.assertEqual(view_mujoco.infeasible_frames(walk), [])
        swing_frames = [frame for frame in walk.frames if len(frame.support_legs) == 2]
        self.assertTrue(swing_frames)
        for frame in swing_frames:
            self.assertIn(set(frame.support_legs), [{"front_left", "rear_right"}, {"front_right", "rear_left"}])
            self.assertIn("support_polygon", frame.safety.failure_reasons)
        planned = 4 * view_mujoco.WALK_STEP_LENGTH_M
        self.assertAlmostEqual(walk.frames[-1].body_xy_m[0], planned, places=9)

        result = mujoco_contact.simulate_trajectory(case.mjcf_path, walk.frames)
        self.assertGreater(float(result.root_displacement_m[0]), 0.7 * planned)
        self.assertLess(float(result.root_displacement_m[0]), 1.1 * planned)
        self.assertLess(abs(float(result.root_displacement_m[1])), 0.010)
        self.assertEqual(result.non_foot_ground_contacts, ())
        self.assertLess(result.initial_root_height_m - result.min_root_height_m, 0.020)
        self.assertLess(result.max_tilt_deg, 6.0)

    def test_standing_jump_leaves_the_ground_and_is_limited_by_actuator_speed(self):
        case = view_mujoco.build_default_case()
        description = mass_model.load_dog_description(mass_model.DEFAULT_DESCRIPTION_PATH)
        jump = mujoco_contact.simulate_jump(case.mjcf_path, description, view_mujoco.JUMP_CROUCH_DROP_M)
        self.assertTrue(jump.took_off)
        self.assertGreater(jump.airborne_time_s, 0.15)
        # With quasi-direct-drive knees and toes it clears a good fraction of its own height.
        self.assertGreater(jump.apex_com_rise_m, 0.4 * description.viewer.body_z_m)
        self.assertLess(jump.apex_com_rise_m, 2.0 * description.viewer.body_z_m)
        self.assertLess(jump.crouch_reach_error_m, 1e-3)
        # The landing is not controlled yet: the lower legs may touch down, but the trunk and
        # the head must not.
        for geom in jump.non_foot_ground_contacts:
            self.assertTrue(geom.endswith("_link_live") and geom.startswith(("front_", "rear_")), geom)

        # Actuator speed still holds it down: without the torque-speed limit the same push
        # throws the body higher.
        unlimited = mujoco_contact.simulate_jump(
            case.mjcf_path, description, view_mujoco.JUMP_CROUCH_DROP_M, speed_limited=False)
        self.assertGreater(unlimited.apex_com_rise_m, jump.apex_com_rise_m)

    def test_jump_controller_for_the_viewer_matches_the_headless_jump(self):
        case = view_mujoco.build_default_case()
        description = mass_model.load_dog_description(mass_model.DEFAULT_DESCRIPTION_PATH)
        poses = mujoco_contact.jump_poses(description, view_mujoco.JUMP_CROUCH_DROP_M)
        reference = mujoco_contact.simulate_jump(
            case.mjcf_path, description, view_mujoco.JUMP_CROUCH_DROP_M, poses=poses)

        # Drive the controller through MuJoCo's control callback, as the viewer does.
        model = mujoco.MjModel.from_xml_path(str(case.mjcf_path))
        data = mujoco.MjData(model)
        jumps = []
        controller = mujoco_contact.JumpController(
            model, data, poses, on_jump=lambda rise, speed: jumps.append((rise, speed)))
        mujoco.set_mjcb_control(controller.apply)
        try:
            while data.time < 6.5:
                mujoco.mj_step(model, data)
        finally:
            mujoco.set_mjcb_control(None)

        # It jumps again and again, and each jump is as high as the headless one.
        self.assertGreaterEqual(len(jumps), 2)
        for rise, speed in jumps:
            self.assertAlmostEqual(rise, reference.apex_com_rise_m, delta=0.2 * reference.apex_com_rise_m)
            self.assertGreater(speed, 0.5 * reference.takeoff_speed_m_s)

    def test_no_actuators_interfere_except_same_side_feet_brought_together(self):
        case = view_mujoco.build_default_case()
        sweep = mujoco_contact.sweep_actuator_interference(case.mjcf_path, poses=20000, seed=0)
        self.assertEqual(sweep.stance_pairs, ())
        # What is left inside the joint limits is rare and pose-coupled: a front leg swung back
        # meeting a rear leg swung forward, or reaching the battery under the rear trunk.
        # Independent joint limits cannot exclude these without cutting the crouch, so they are
        # left to the motion (a's per-frame check and the interference monitor).
        for pair in sweep.pairs:
            self.assertLess(pair.pose_fraction, 0.005, pair)
        frequent = [(p.first, p.second) for p in sweep.pairs if p.pose_fraction > 0.0002]
        allowed = {
            ("front_left_toe_bend", "rear_left_toe_bend"),
            ("front_right_toe_bend", "rear_right_toe_bend"),
        }
        self.assertTrue(set(frequent) <= allowed, frequent)

    def test_interference_check_sees_pairs_that_physics_contact_skips(self):
        case = view_mujoco.build_default_case()
        model = mujoco_contact.interference_model(case.mjcf_path)
        data = mujoco.MjData(model)

        def overlapping(pose_deg):
            mujoco.mj_resetData(model, data)
            for joint, degrees in pose_deg.items():
                joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
                data.qpos[model.jnt_qposadr[joint_id]] = np.radians(degrees)
            mujoco.mj_kinematics(model, data)
            mujoco.mj_collision(model, data)
            return {
                tuple(sorted(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g)).removesuffix("_envelope")
                             for g in (data.contact[i].geom1, data.contact[i].geom2)))
                for i in range(data.ncon) if data.contact[i].dist < -2.0e-4
            }

        self.assertEqual(overlapping({}), set())
        # Legs pulled inward far past the adduction limit: left and right legs, on separate bodies.
        crossed = overlapping({"front_left_hip_ab": -30.0, "front_right_hip_ab": -30.0})
        self.assertIn(("front_left_knee_bend", "front_right_knee_bend"), crossed)
        # Knee folded far past its limit: thigh and shank are parent and child, which MuJoCo's
        # physics contact would filter out.
        folded = overlapping({"front_left_knee_bend": 140.0})
        self.assertIn(("front_left_knee_bend", "front_left_toe_bend"), folded)

    def test_standing_walking_and_jumping_bring_no_actuators_together(self):
        case = view_mujoco.build_default_case()
        description = mass_model.load_dog_description(mass_model.DEFAULT_DESCRIPTION_PATH)
        for gait, cycles in (("crawl", 1), ("trot", 2)):
            monitor = mujoco_contact.InterferenceMonitor(case.mjcf_path)
            mujoco_contact.simulate_trajectory(
                case.mjcf_path, view_mujoco.build_default_walk(cycles, gait).frames, on_step=monitor)
            self.assertGreater(monitor.checked_poses, 100)
            self.assertEqual(monitor.pairs, {}, gait)
        monitor = mujoco_contact.InterferenceMonitor(case.mjcf_path)
        mujoco_contact.simulate_jump(case.mjcf_path, description, view_mujoco.JUMP_CROUCH_DROP_M, on_step=monitor)
        self.assertGreater(monitor.checked_poses, 100)
        self.assertEqual(monitor.pairs, {})

    def test_electrical_power_of_standing_and_running(self):
        case = view_mujoco.build_default_case()
        recorders = view_mujoco.measure_power(case.mjcf_path)
        stand, run = recorders["stand"], recorders["run"]
        # Standing does no mechanical work; what it draws is idle current and holding losses.
        self.assertLess(stand.mechanical_energy_j / stand.duration_s, 0.2)
        self.assertGreater(stand.mean_power_w, stand.idle_energy_j / stand.duration_s)
        # Running costs more than standing, and the three parts add up to the total.
        self.assertGreater(run.mean_power_w, stand.mean_power_w)
        self.assertGreater(run.mechanical_energy_j, 0.0)
        self.assertGreaterEqual(run.energy_j, run.mechanical_energy_j + run.idle_energy_j - 1e-6)
        self.assertAlmostEqual(sum(run.energy_by_joint_j.values()), run.energy_j, delta=1e-6 * run.energy_j)
        self.assertGreater(run.peak_power_w, run.mean_power_w)
        self.assertLess(run.mean_power_w, 200.0)

    def test_selected_battery_lasts_the_endurance_target_while_running(self):
        case = view_mujoco.build_default_case()
        run = view_mujoco.measure_power(case.mjcf_path)["run"]
        budget = view_mujoco.endurance_budget(run)
        # The controller's power is in the electronics list and is part of the budget.
        self.assertGreater(budget.electronics_power_w, 0.0)
        self.assertAlmostEqual(
            budget.battery_power_w,
            run.mean_power_w / view_mujoco.CONVERTER_EFFICIENCY + budget.electronics_power_w, places=9)
        self.assertGreater(budget.endurance_minutes, view_mujoco.ENDURANCE_MINUTES)
        # Each battery feeds its own load groups, stays within its continuous power, and holds
        # enough for the endurance target; the actuators' power is split by supply rail.
        self.assertAlmostEqual(budget.actuator_power_w, run.mean_power_w, places=9)
        self.assertAlmostEqual(sum(run.mean_power_by_voltage_w.values()), run.mean_power_w, places=9)
        self.assertGreaterEqual(len(budget.batteries), 1)
        for battery in budget.batteries:
            self.assertLessEqual(battery.power_w, battery.continuous_power_w, battery.slot)
            self.assertLess(battery.required_wh(view_mujoco.ENDURANCE_MINUTES), battery.usable_wh, battery.slot)
        self.assertEqual(budget.endurance_minutes, min(battery.endurance_minutes for battery in budget.batteries))

    def test_actuator_electrical_model_follows_the_joint_list(self):
        description = mass_model.load_dog_description(mass_model.DEFAULT_DESCRIPTION_PATH)
        catalog = mass_model.load_catalog(
            mass_model.DEFAULT_MATERIALS_PATH,
            mass_model.DEFAULT_ACTUATORS_PATH,
            mass_model.DEFAULT_BATTERIES_PATH,
            **description.catalog_selection(),
        )
        qdd = mass_model.actuator_electrical(catalog.actuators["CubeMars AKE40-6"])
        self.assertAlmostEqual(qdd.torque_constant_nm_per_a, 5.5 / 8.0, places=9)
        self.assertAlmostEqual(qdd.resistance_ohm, 1.66, places=9)
        self.assertIsNone(qdd.idle_current_a)
        # At the rated torque the current is close to the vendor's rated current of 2.5 A.
        self.assertAlmostEqual(1.8 / qdd.torque_constant_nm_per_a, 2.5, delta=0.2)
        servo = mass_model.actuator_electrical(catalog.actuators["Feetech STS3215 (12 V)"])
        # No resistance in the list: taken so that the stall current flows at the nominal voltage.
        self.assertAlmostEqual(servo.resistance_ohm, 12.0 / 2.7, places=9)
        self.assertAlmostEqual(servo.power_w(0.0, 0.0), 12.0 * 0.03, places=9)
        # Holding torque costs power without doing work; braking returns nothing.
        self.assertGreater(qdd.power_w(1.0, 0.0), 0.0)
        self.assertEqual(qdd.power_w(0.1, -50.0), 0.0)
        with self.assertRaises(ValueError):
            mass_model.actuator_electrical(catalog.actuators["TowerPro MG90S (4.8 V)"])

    def test_battery_and_controller_are_drawn_and_checked_for_interference(self):
        case = view_mujoco.build_default_case()
        model = mujoco.MjModel.from_xml_path(str(case.mjcf_path))
        description = mass_model.load_dog_description(mass_model.DEFAULT_DESCRIPTION_PATH)
        catalog = mass_model.load_catalog(
            mass_model.DEFAULT_MATERIALS_PATH,
            mass_model.DEFAULT_ACTUATORS_PATH,
            mass_model.DEFAULT_BATTERIES_PATH,
            **description.catalog_selection(),
        )
        self.assertGreaterEqual(len(catalog.batteries), 1)
        drawn = []
        for battery in catalog.batteries:
            geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"battery_{battery.slot}_envelope")
            self.assertGreaterEqual(geom, 0, battery.slot)
            expected = [float(battery.properties[f"dimensions_m.{axis}"]) / 2 for axis in "xyz"]
            np.testing.assert_allclose(model.geom_size[geom], expected, atol=1e-9)
            drawn.append(f"battery_{battery.slot}_envelope")
        # Every electronics instance with three dimensions is drawn, the two cameras included.
        for item in catalog.electronics:
            if all(str(item.properties.get(f"dimensions_m.{axis}", "")).strip() not in {"", "—", "-"} for axis in "xyz"):
                drawn.append(f"{item.name}_envelope")
        self.assertIn("controller_envelope", drawn)
        # Drawn only: no physical contact, no mass of their own.
        for name in drawn:
            geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            self.assertGreaterEqual(geom, 0, name)
            self.assertEqual(int(model.geom_contype[geom]), 0)
            self.assertEqual(int(model.geom_conaffinity[geom]), 0)
        self.assertAlmostEqual(float(model.body_mass.sum()), case.ik_case.frames[0].model.total_mass_kg, places=8)
        # They take part in the interference checks.
        interference = mujoco_contact.interference_model(case.mjcf_path)
        for name in drawn:
            geom = mujoco.mj_name2id(interference, mujoco.mjtObj.mjOBJ_GEOM, name)
            self.assertEqual(int(interference.geom_contype[geom]), 1, name)
        sweep = mujoco_contact.sweep_actuator_interference(case.mjcf_path, poses=2000, seed=0)
        self.assertEqual(sweep.stance_pairs, ())

    def test_motion_loads_are_exported_for_the_structure(self):
        import csv
        import tempfile
        from pathlib import Path

        case = view_mujoco.build_default_case()
        with tempfile.TemporaryDirectory() as tmp:
            recorders = view_mujoco.export_motion_loads(case.mjcf_path, Path(tmp))
            with (Path(tmp) / "motion_foot_loadcases.csv").open(newline="", encoding="utf-8") as handle:
                foot_rows = list(csv.DictReader(handle))
            with (Path(tmp) / "motion_actuator_loads.csv").open(newline="", encoding="utf-8") as handle:
                actuator_rows = list(csv.DictReader(handle))
        self.assertEqual({row["motion"] for row in foot_rows}, {"stand", "crawl_walk", "trot_walk", "jump"})
        self.assertEqual(len(foot_rows), 16)
        self.assertEqual(len(actuator_rows), 4 * 21)
        weight = case.ik_case.frames[0].model.total_mass_kg * mujoco_contact.GRAVITY_M_S2
        # Standing: the four ground reactions point up and add up to the weight.
        stand = [row for row in foot_rows if row["motion"] == "stand"]
        self.assertAlmostEqual(sum(float(row["force_z_n"]) for row in stand), weight, delta=0.05 * weight)
        self.assertTrue(all(float(row["force_z_n"]) > 0.0 for row in foot_rows))
        # Faster motions load the feet harder; the jump (take-off and landing) is the worst.
        peak = {motion: max(float(r["force_n"]) for r in foot_rows if r["motion"] == motion) for motion in recorders}
        self.assertLess(peak["stand"], peak["crawl_walk"])
        self.assertLess(peak["crawl_walk"], peak["trot_walk"])
        self.assertLess(peak["trot_walk"], peak["jump"])
        self.assertGreater(peak["jump"], 2.0 * weight / 4.0)
        # Cable-driven joints report a tension, the others none.
        by_joint = {(row["motion"], row["joint"]): row for row in actuator_rows}
        self.assertGreater(float(by_joint[("trot_walk", "rear_left_toe_bend")]["peak_cable_tension_n"]), 0.0)
        self.assertEqual(float(by_joint[("trot_walk", "rear_left_hip_pitch")]["peak_cable_tension_n"]), 0.0)

    def test_front_and_rear_legs_can_carry_different_actuators(self):
        import tempfile
        from pathlib import Path

        description = mass_model.load_dog_description(mass_model.DEFAULT_DESCRIPTION_PATH)
        self.assertEqual(set(description.build.actuators), set(mass_model.ACTUATOR_SLOTS))
        description.build.actuators["rear_knee_bend"] = "CubeMars AKE50-8"
        catalog = mass_model.load_catalog(
            mass_model.DEFAULT_MATERIALS_PATH,
            mass_model.DEFAULT_ACTUATORS_PATH,
            mass_model.DEFAULT_BATTERIES_PATH,
            **description.catalog_selection(),
        )
        self.assertEqual(mass_model.actuator_for_joint(catalog, "rear_left_knee_bend").name, "CubeMars AKE50-8")
        self.assertEqual(mass_model.actuator_for_joint(catalog, "front_left_knee_bend").name, "CubeMars AKE40-6")
        with tempfile.TemporaryDirectory() as tmp:
            case = mujoco_contact.build_mujoco_case(
                description, catalog, out_dir=Path(tmp), primitive="stand", frame_count=1, duration_s=1.0,
                waist_yaw_deg=0.0, waist_pitch_deg=0.0, swing_leg="front_left", step_length_m=0.04,
                step_height_m=0.025, min_torque_margin=1.0, min_joint_limit_margin_deg=1.0, ik_tolerance_m=1e-4,
                friction_coeff=mujoco_contact.DEFAULT_FOOT_FRICTION, run_mujoco=False, mujoco_duration_s=0.02,
            )
            model = mujoco.MjModel.from_xml_path(str(case.mjcf_path))
        rear = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "rear_left_knee_bend_motor")
        front = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "front_left_knee_bend_motor")
        self.assertAlmostEqual(float(model.actuator_ctrlrange[rear, 1]), 7.5, places=9)
        self.assertAlmostEqual(float(model.actuator_ctrlrange[front, 1]), 5.5, places=9)

    def test_actuator_torque_falls_linearly_to_zero_at_the_no_load_speed(self):
        case = view_mujoco.build_default_case()
        model = mujoco.MjModel.from_xml_path(str(case.mjcf_path))
        data = mujoco.MjData(model)
        knee = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "front_left_knee_bend_motor")
        joint_ids, torque_per_ctrl = mujoco_contact.actuator_transmissions(model)
        dof = int(model.jnt_dofadr[int(joint_ids[knee])])
        stall = float(model.actuator_ctrlrange[knee, 1])
        no_load = float(model.actuator_user[knee, 0])
        description = mass_model.load_dog_description(mass_model.DEFAULT_DESCRIPTION_PATH)
        catalog = mass_model.load_catalog(
            mass_model.DEFAULT_MATERIALS_PATH,
            mass_model.DEFAULT_ACTUATORS_PATH,
            mass_model.DEFAULT_BATTERIES_PATH,
            **description.catalog_selection(),
        )
        knee_actuator = mass_model.actuator_for_joint(catalog, "front_left_knee_bend")
        self.assertAlmostEqual(no_load, float(knee_actuator.properties["max_speed_rad_s"]), places=6)
        self.assertAlmostEqual(stall, knee_actuator.max_torque_nm, places=9)
        for fraction, expected in ((0.0, stall), (0.5, 0.5 * stall), (1.0, 0.0), (1.5, -0.5 * stall)):
            data.qvel[:] = 0.0
            data.qvel[dof] = fraction * no_load / float(torque_per_ctrl[knee])
            _lower, upper = mujoco_contact.actuator_torque_bounds(model, data)
            self.assertAlmostEqual(float(upper[knee]), expected, places=9)

    def test_cable_driven_joints_go_through_tendons_with_the_described_radii(self):
        case = view_mujoco.build_default_case()
        model = mujoco.MjModel.from_xml_path(str(case.mjcf_path))
        description = mass_model.load_dog_description(mass_model.DEFAULT_DESCRIPTION_PATH)
        catalog = mass_model.load_catalog(
            mass_model.DEFAULT_MATERIALS_PATH,
            mass_model.DEFAULT_ACTUATORS_PATH,
            mass_model.DEFAULT_BATTERIES_PATH,
            **description.catalog_selection(),
        )
        self.assertEqual(set(catalog.tendons), {"knee_bend", "toe_bend", "head_claw"})
        joint_ids, torque_per_ctrl = mujoco_contact.actuator_transmissions(model)
        cable_count = 0
        for index in range(model.nu):
            joint = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, index).removesuffix("_motor")
            self.assertEqual(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(joint_ids[index])), joint)
            cable = catalog.tendons.get(mass_model.joint_type_for_name(joint))
            if cable is None:
                self.assertEqual(int(model.actuator_trntype[index]), int(mujoco.mjtTrn.mjTRN_JOINT), joint)
                self.assertAlmostEqual(float(torque_per_ctrl[index]), 1.0, places=12)
                continue
            cable_count += 1
            self.assertEqual(int(model.actuator_trntype[index]), int(mujoco.mjtTrn.mjTRN_TENDON), joint)
            self.assertAlmostEqual(float(torque_per_ctrl[index]), cable.ratio, places=9)
            # One unit of actuator torque pulls the cable with 1 / spool radius newtons.
            self.assertAlmostEqual(float(model.actuator_gear[index, 0]), 1.0 / cable.spool_radius_m, places=6)
        self.assertEqual(cable_count, 9)

        # A torque on a cable-driven knee reaches the joint scaled by the pulley ratio.
        data = mujoco.MjData(model)
        knee = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "front_left_knee_bend_motor")
        dof = int(model.jnt_dofadr[int(joint_ids[knee])])
        data.ctrl[knee] = 0.1
        mujoco.mj_forward(model, data)
        self.assertAlmostEqual(float(data.qfrc_actuator[dof]), 0.1 * catalog.tendons["knee_bend"].ratio, places=9)
        self.assertAlmostEqual(float(data.actuator_force[knee]), 0.1, places=12)
        tension = mujoco_contact.cable_tensions_n(model, data)["front_left_knee_bend_cable"]
        self.assertAlmostEqual(tension, 0.1 / catalog.tendons["knee_bend"].spool_radius_m, places=6)

    def test_default_launcher_case_carries_knee_spring_parameters(self):
        case = view_mujoco.build_default_case()
        model = mujoco.MjModel.from_xml_path(str(case.mjcf_path))
        description = mass_model.load_dog_description(mass_model.DEFAULT_DESCRIPTION_PATH)
        field = mujoco_contact.KneeSpringField(model)

        self.assertEqual([leg for leg, *_rest in field.legs], list(mass_model.LEG_ORDER))
        for leg, spring, *_rest in field.legs:
            expected = description.build.knee_springs["front" if leg.startswith("front") else "rear"]
            self.assertAlmostEqual(spring.stiffness_n_per_m, float(expected["stiffness_n_per_m"]), places=6)
            self.assertAlmostEqual(spring.cam_a_m, float(expected["cam_a_m"]), places=9)
            self.assertAlmostEqual(spring.cam_b_m, float(expected["cam_b_m"]), places=9)

    def test_knee_springs_unload_the_knee_motors_when_standing(self):
        case = view_mujoco.build_default_case()
        without = mujoco_contact.simulate_position_hold(case.mjcf_path, duration_s=3.0, knee_springs=False)
        with_springs = mujoco_contact.simulate_position_hold(case.mjcf_path, duration_s=3.0, knee_springs=True)

        self.assertEqual(set(with_springs.ground_contact_geoms), self.FOOT_CONTACT_NAMES)
        for leg in mass_model.LEG_ORDER:
            name = f"{leg}_knee_bend_motor"
            self.assertGreater(with_springs.knee_spring_torque_nm[leg], 0.0)
            self.assertEqual(without.knee_spring_torque_nm[leg], 0.0)
            if leg.startswith("front"):
                # The front knees carry the stance load; the spring takes most of it.
                self.assertLess(with_springs.rms_torque_nm[name], 0.5 * without.rms_torque_nm[name], name)
            else:
                # The rear knees sit almost under the foot and carry little either way.
                self.assertLess(with_springs.rms_torque_nm[name], 0.1, name)
                self.assertLess(without.rms_torque_nm[name], 0.1, name)

    def test_default_launcher_case_reports_data_topology_tree(self):
        case = view_mujoco.build_default_case()
        with case.summary_path.open(encoding="utf-8") as handle:
            summary = yaml.safe_load(handle)

        self.assertTrue(summary["analysis_state"]["viewer_safe_uses_data_topology_tree"])
        self.assertEqual(summary["counts"]["viewer_safe_topology_bodies"], 23)

    def test_default_launcher_case_structure_geoms_collide_with_ground(self):
        case = view_mujoco.build_default_case()
        model = mujoco.MjModel.from_xml_path(str(case.mjcf_path))
        root = ET.parse(case.mjcf_path).getroot()
        structure_names = {
            geom.attrib["name"]
            for geom in root.findall(".//geom")
            if geom.attrib.get("material") == "structure"
        }
        data = mujoco.MjData(model)
        data.qpos[2] = -0.27
        mujoco.mj_forward(model, data)

        contact_geom_names = set()
        for index in range(data.ncon):
            contact = data.contact[index]
            contact_geom_names.add(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1))
            contact_geom_names.add(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2))

        self.assertIn("ground", contact_geom_names)
        self.assertTrue(structure_names & contact_geom_names)

    def test_default_launcher_case_moves_body_under_leg_control(self):
        case = view_mujoco.build_default_case()
        model = mujoco.MjModel.from_xml_path(str(case.mjcf_path))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "front_left_hip_ab_motor")
        before = data.qpos[:3].copy()
        data.ctrl[actuator_id] = 0.20
        for _ in range(250):
            mujoco.mj_step(model, data)
        after = data.qpos[:3].copy()

        self.assertGreater(float(((after - before) ** 2).sum() ** 0.5), 0.001)

    def test_default_launcher_case_distributes_basic_motion_mass_to_live_bodies(self):
        case = view_mujoco.build_default_case()
        expected_mass = case.ik_case.frames[0].model.total_mass_kg
        expected_com = case.ik_case.frames[0].model.com_m
        model = mujoco.MjModel.from_xml_path(str(case.mjcf_path))

        body_names = [
            "robot_free_root",
            "waist_yaw_body",
            "waist_pitch_body",
            "front_left_hip_ab_body",
            "front_left_hip_pitch_body",
            "front_left_knee_body",
            "front_left_toe_body",
            "rear_right_hip_ab_body",
            "rear_right_hip_pitch_body",
            "neck_yaw_body",
            "neck_pitch_body",
            "head_upper_jaw_body",
            "head_lower_jaw_body",
        ]
        body_masses = {
            name: float(model.body_mass[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)])
            for name in body_names
        }

        self.assertAlmostEqual(float(model.body_mass.sum()), expected_mass, places=8)
        self.assertLess(body_masses["robot_free_root"], expected_mass * 0.25)
        description = mass_model.load_dog_description(mass_model.DEFAULT_DESCRIPTION_PATH)
        catalog = mass_model.load_catalog(
            mass_model.DEFAULT_MATERIALS_PATH,
            mass_model.DEFAULT_ACTUATORS_PATH,
            mass_model.DEFAULT_BATTERIES_PATH,
            **description.catalog_selection(),
        )

        def actuator_mass(joint):
            return mass_model.actuator_for_joint(catalog, joint).mass_kg

        # Each waist body carries at least its own actuator.
        self.assertGreaterEqual(body_masses["waist_yaw_body"], actuator_mass("waist_yaw"))
        self.assertGreaterEqual(body_masses["waist_pitch_body"], actuator_mass("waist_pitch"))

        # Each actuator rides on the link before its joint: hip pitch on the abduction link,
        # knee on the thigh, toe on the shank. The toe link carries only itself and the pad.
        self.assertGreaterEqual(body_masses["front_left_hip_ab_body"], actuator_mass("front_left_hip_pitch") - 1e-9)
        self.assertGreaterEqual(body_masses["front_left_hip_pitch_body"], actuator_mass("front_left_knee_bend") - 1e-9)
        self.assertGreaterEqual(body_masses["front_left_knee_body"], actuator_mass("front_left_toe_bend") - 1e-9)
        self.assertGreater(body_masses["front_left_toe_body"], 0.008)
        self.assertLess(body_masses["front_left_toe_body"], actuator_mass("front_left_toe_bend"))
        self.assertGreaterEqual(body_masses["rear_right_hip_ab_body"], actuator_mass("rear_right_hip_pitch") - 1e-9)
        self.assertGreaterEqual(body_masses["rear_right_hip_pitch_body"], actuator_mass("rear_right_knee_bend") - 1e-9)
        # The neck pitch actuator rides on the yaw link; the pitching neck link carries itself and
        # whatever is mounted in the head frame, not the actuator.
        head_payload = sum(battery.mass_kg for battery in catalog.batteries if battery.mount_frame == "head")
        head_payload += sum(item.mass_kg for item in catalog.electronics if item.mount_frame == "head")
        neck_link_alone = body_masses["neck_pitch_body"] - head_payload
        self.assertGreater(neck_link_alone, 0.003)
        self.assertLess(neck_link_alone, actuator_mass("neck_pitch"))
        self.assertGreaterEqual(body_masses["neck_yaw_body"], actuator_mass("neck_pitch") - 1e-9)
        self.assertGreater(body_masses["head_upper_jaw_body"], 0.002)
        self.assertGreater(body_masses["head_lower_jaw_body"], 0.002)

        root = ET.parse(case.mjcf_path).getroot()
        viewer_inertial_masses = [
            float(inertial.attrib["mass"])
            for body in root.findall(".//body")
            if not body.attrib.get("name", "").startswith("joint_stub_")
            for inertial in body.findall("inertial")
        ]
        self.assertNotIn(1.0e-5, viewer_inertial_masses)

        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        root_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_free_root")
        np.testing.assert_allclose(data.subtree_com[root_body_id], expected_com, atol=1.0e-8)

    def test_default_launcher_case_moves_front_body_under_waist_control(self):
        case = view_mujoco.build_default_case()
        model = mujoco.MjModel.from_xml_path(str(case.mjcf_path))
        front_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "front_body_spine")
        rear_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rear_body_spine")

        for joint_name in ("waist_yaw", "waist_pitch"):
            with self.subTest(joint_name=joint_name):
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
                qpos_adr = model.jnt_qposadr[joint_id]
                front_before = data.geom_xpos[front_geom_id].copy()
                rear_before = data.geom_xpos[rear_geom_id].copy()

                data.qpos[qpos_adr] = 0.20
                mujoco.mj_forward(model, data)
                front_after = data.geom_xpos[front_geom_id].copy()
                rear_after = data.geom_xpos[rear_geom_id].copy()

                front_delta = float(((front_after - front_before) ** 2).sum() ** 0.5)
                rear_delta = float(((rear_after - rear_before) ** 2).sum() ** 0.5)
                self.assertGreater(front_delta, 0.005)
                self.assertLess(rear_delta, 1.0e-9)

    def test_default_launcher_case_moves_head_under_neck_control(self):
        case = view_mujoco.build_default_case()
        model = mujoco.MjModel.from_xml_path(str(case.mjcf_path))
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "head_upper_jaw_live")

        for joint_name in ("neck_yaw", "neck_pitch", "head_claw"):
            with self.subTest(joint_name=joint_name):
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
                qpos_adr = model.jnt_qposadr[joint_id]
                before = data.geom_xpos[geom_id].copy()

                data.qpos[qpos_adr] = 0.20
                mujoco.mj_forward(model, data)
                after = data.geom_xpos[geom_id].copy()

                self.assertGreater(float(((after - before) ** 2).sum() ** 0.5), 0.005)

    def test_default_launcher_case_opens_both_head_claws_under_one_control(self):
        case = view_mujoco.build_default_case()
        model = mujoco.MjModel.from_xml_path(str(case.mjcf_path))
        model.opt.gravity[:] = 0.0
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "head_claw_motor")
        upper_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "head_upper_jaw_live")
        lower_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "head_lower_jaw_live")
        upper_before = data.geom_xpos[upper_geom_id].copy()
        lower_before = data.geom_xpos[lower_geom_id].copy()

        data.ctrl[actuator_id] = 0.20
        for _ in range(500):
            mujoco.mj_step(model, data)
        upper_delta = data.geom_xpos[upper_geom_id] - upper_before
        lower_delta = data.geom_xpos[lower_geom_id] - lower_before

        self.assertGreater(float(np.linalg.norm(upper_delta)), 0.002)
        self.assertGreater(float(np.linalg.norm(lower_delta)), 0.002)
        self.assertLess(float(np.dot(upper_delta, lower_delta)), 0.0)


if __name__ == "__main__":
    unittest.main()
