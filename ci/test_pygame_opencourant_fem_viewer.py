import types
import unittest

import numpy as np

from src.components.c_fem import pygame_opencourant_fem_viewer as viewer


class PygameOpenCourantFemViewerTest(unittest.TestCase):
    def test_ground_force_arrow_points_along_the_force_and_scales_with_it(self):
        largest = viewer.ground_force_arrow_m(np.array([0.0, 0.0, 120.0]), 120.0, 1.0)
        np.testing.assert_allclose(largest, [0.0, 0.0, viewer.GROUND_FORCE_ARROW_M])
        half = viewer.ground_force_arrow_m(np.array([30.0, 0.0, 40.0]), 100.0, 1.0)
        np.testing.assert_allclose(half, np.array([0.6, 0.0, 0.8]) * 0.5 * viewer.GROUND_FORCE_ARROW_M)

    def test_ground_force_arrow_follows_the_load_ramp(self):
        ramping = viewer.ground_force_arrow_m(np.array([0.0, 0.0, 120.0]), 120.0, 0.25)
        np.testing.assert_allclose(ramping, [0.0, 0.0, 0.25 * viewer.GROUND_FORCE_ARROW_M])
        np.testing.assert_allclose(viewer.ground_force_arrow_m(np.zeros(3), 120.0, 1.0), np.zeros(3))

    def test_load_fraction_ramps_then_holds(self):
        data = types.SimpleNamespace(
            global_history={"time": np.array([0.0, 5.0, 20.0, 80.0])},
            case=types.SimpleNamespace(ramp_ms=20.0),
        )
        self.assertEqual([viewer.load_fraction(data, index) for index in range(4)], [0.0, 0.25, 1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
