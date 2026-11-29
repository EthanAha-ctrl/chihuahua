import math
import unittest

import numpy as np

from src.components.z_common import mass_model
from src.components.z_common.knee_spring import KneeSpring, knee_bend_rad, knee_spring_from_mapping


class KneeSpringTorqueTest(unittest.TestCase):
    def test_circular_cam_matches_wheel_formula(self):
        # Dogger: torque = (1/4) d^2 k dq + (1/2) d k o, with wheel diameter d = 2R.
        radius, stiffness, offset = 0.0165, 4180.0, 0.006
        spring = KneeSpring(stiffness, 10.0, offset, radius, radius, 0.0)
        for bend_deg in (10.0, 25.0, 60.0, 120.0):
            dq = math.radians(bend_deg - 10.0)
            expected = stiffness * radius ** 2 * dq + stiffness * radius * offset
            self.assertAlmostEqual(spring.torque_nm(math.radians(bend_deg)), expected, places=9)

    def test_zero_at_equilibrium_and_never_negative(self):
        spring = KneeSpring(4000.0, 20.0, 0.0, 0.019, 0.014, 0.0)
        self.assertAlmostEqual(spring.torque_nm(math.radians(20.0)), 0.0, places=12)
        self.assertEqual(spring.torque_nm(math.radians(5.0)), 0.0)
        self.assertGreater(spring.torque_nm(math.radians(40.0)), 0.0)

    def test_elliptical_moment_arm_spans_the_semi_axes(self):
        spring = KneeSpring(1.0, 0.0, 0.0, 0.019, 0.014, 0.0)
        self.assertAlmostEqual(spring.moment_arm_m(0.0), 0.019, places=12)
        self.assertAlmostEqual(spring.moment_arm_m(math.pi / 2), 0.014, places=12)

    def test_stiffness_for_torque_round_trips(self):
        proto = KneeSpring(1.0, 20.0, 0.0, 0.019, 0.014, 0.0)
        bend = math.radians(40.0)
        sized = KneeSpring(proto.stiffness_for_torque(bend, 0.4), 20.0, 0.0, 0.019, 0.014, 0.0)
        self.assertAlmostEqual(sized.torque_nm(bend), 0.4, places=9)

    def test_missing_field_is_an_error(self):
        with self.assertRaises(ValueError):
            knee_spring_from_mapping({"stiffness_n_per_m": 1.0}, "knee_spring.front")

    def test_knee_bend_is_zero_for_a_straight_leg(self):
        bend = knee_bend_rad(np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.5]), np.array([0.0, 0.0, 0.0]))
        self.assertAlmostEqual(bend, 0.0, places=12)


class KneeSpringInTorqueEstimateTest(unittest.TestCase):
    def test_spring_torque_is_counted_into_the_knee_requirement(self):
        description = mass_model.load_dog_description(mass_model.DEFAULT_DESCRIPTION_PATH)
        catalog = mass_model.load_catalog(
            mass_model.DEFAULT_MATERIALS_PATH,
            mass_model.DEFAULT_ACTUATORS_PATH,
            mass_model.DEFAULT_BATTERIES_PATH,
            **description.catalog_selection(),
        )
        assumptions = mass_model.BasicMotionAssumptions()
        model = mass_model.build_mass_model("neutral_pose", description, catalog, assumptions, 0.0, 0.0)
        rows = {row.joint: row for row in mass_model.estimate_torques(model, catalog, assumptions)}

        for leg, side in (("front_left", "front"), ("rear_left", "rear")):
            chain = model.legs[leg]
            bend = knee_bend_rad(chain.hip, chain.knee, chain.toe_joint)
            expected = catalog.knee_springs[side].torque_nm(bend)
            knee = rows[f"{leg}_knee_bend"]
            self.assertGreater(expected, 0.0)
            self.assertAlmostEqual(knee.spring_torque_nm, expected, places=12)
            self.assertGreater(knee.required_torque_nm, expected)
            self.assertEqual(rows[f"{leg}_hip_pitch"].spring_torque_nm, 0.0)
            # The knee is cable-driven: tension = joint torque / joint pulley radius.
            cable = catalog.tendons["knee_bend"]
            self.assertAlmostEqual(knee.tendon_tension_n, knee.required_torque_nm / cable.joint_pulley_radius_m, places=9)
            self.assertAlmostEqual(knee.actuator_torque_nm, knee.required_torque_nm / cable.ratio, places=12)
            self.assertEqual(rows[f"{leg}_hip_pitch"].tendon_tension_n, 0.0)


if __name__ == "__main__":
    unittest.main()
