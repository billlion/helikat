import unittest

import numpy as np

from helikat.pi_line import pi_line_interval
from tools.compare_henry_2013_pi import chord_errors


class PIReferenceTests(unittest.TestCase):
    def test_chord_through_centre_and_off_axis(self):
        x = np.array([0., 0.6, -0.4])
        y = np.array([0., -0.2, 0.7])
        intervals = np.array([
            pi_line_interval(a, b, -0.25, 3., 0.274) for a, b in zip(x, y)
        ])
        errors, t = chord_errors(x, y, intervals, z=-0.25, radius=3., pitch=0.274)
        self.assertLess(np.max(errors), 1e-9)
        self.assertTrue(np.all((t >= 0) & (t <= 1)))
        np.testing.assert_allclose(intervals[0, 1] - intervals[0, 0], np.pi)


if __name__ == "__main__":
    unittest.main()
