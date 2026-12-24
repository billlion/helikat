"""Mathematical checks for the continuous PI-line solver."""

import math
import unittest

from helikat.pi_line import pi_line_interval


class PILineInvarianceTests(unittest.TestCase):
    def assert_angles_close(self, actual, expected, tolerance=5e-10):
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b, delta=tolerance)

    def assert_chord(self, x, y, z, radius, pitch, interval):
        sb, st = interval
        h = pitch / (2 * math.pi)
        self.assertGreater(st, sb)
        self.assertLess(st - sb, 2 * math.pi)
        t = (z / h - sb) / (st - sb)
        self.assertGreaterEqual(t, -1e-12)
        self.assertLessEqual(t, 1 + 1e-12)
        cx = radius * ((1 - t) * math.cos(sb) + t * math.cos(st))
        cy = radius * ((1 - t) * math.sin(sb) + t * math.sin(st))
        self.assertLess(math.hypot(cx - x, cy - y), 1e-9 * radius)

    def test_centre_analytic(self):
        for pitch in (0.137, 0.274, -0.274):
            for z in (-0.5, 0.0, 0.37):
                with self.subTest(pitch=pitch, z=z):
                    centre = z * 2 * math.pi / pitch
                    self.assert_angles_close(
                        pi_line_interval(0, 0, z, 3, pitch),
                        (centre - math.pi / 2, centre + math.pi / 2),
                    )

    def test_chord_including_near_boundary(self):
        for pitch in (0.137, 0.274, 0.548, -0.274):
            for fraction in (0.0, 0.3, 0.8, 0.95, 0.99, 0.999):
                for angle in (0.0, 0.7, 2.4, 4.9):
                    with self.subTest(pitch=pitch, fraction=fraction, angle=angle):
                        x = 3 * fraction * math.cos(angle)
                        y = 3 * fraction * math.sin(angle)
                        interval = pi_line_interval(x, y, -0.25, 3, pitch)
                        self.assert_chord(x, y, -0.25, 3, pitch, interval)

    def test_screw_covariance(self):
        for pitch in (0.274, -0.274):
            x, y, z = 0.63, -0.42, -0.25
            h = pitch / (2 * math.pi)
            original = pi_line_interval(x, y, z, 3, pitch)
            for angle in (-2.1, 0.4, 5.9):
                with self.subTest(pitch=pitch, angle=angle):
                    xr = x * math.cos(angle) - y * math.sin(angle)
                    yr = x * math.sin(angle) + y * math.cos(angle)
                    actual = pi_line_interval(xr, yr, z + h * angle, 3, pitch)
                    self.assert_angles_close(actual, tuple(s + angle for s in original))

    def test_pitch_translation(self):
        for pitch in (0.274, -0.274):
            original = pi_line_interval(0.7, 0.2, -0.25, 3, pitch)
            for turns in (-2, -1, 1, 3):
                with self.subTest(pitch=pitch, turns=turns):
                    actual = pi_line_interval(0.7, 0.2, -0.25 + turns * pitch, 3, pitch)
                    self.assert_angles_close(
                        actual, tuple(s + turns * 2 * math.pi for s in original)
                    )

    def test_change_of_units(self):
        original = pi_line_interval(0.7, -0.2, -0.25, 3, 0.274)
        for scale in (1e-3, 1e3):
            with self.subTest(scale=scale):
                actual = pi_line_interval(
                    0.7 * scale, -0.2 * scale, -0.25 * scale,
                    3 * scale, 0.274 * scale,
                )
                self.assert_angles_close(actual, original)

    def test_reflections(self):
        sb, st = pi_line_interval(0.7, -0.2, -0.25, 3, 0.274)
        reflected = pi_line_interval(0.7, 0.2, 0.25, 3, 0.274)
        self.assert_angles_close(reflected, (-st, -sb))
        reversed_pitch = pi_line_interval(0.7, -0.2, 0.25, 3, -0.274)
        self.assert_angles_close(reversed_pitch, (sb, st))

    def test_invalid_inputs(self):
        for args in (
            (0, 0, 0, 3, 0), (3, 0, 0, 3, 0.274),
            (3.1, 0, 0, 3, 0.274), (0, 0, 0, 0, 0.274),
            (float("nan"), 0, 0, 3, 0.274),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                pi_line_interval(*args)
        with self.assertRaises(ValueError):
            pi_line_interval(0, 0, 0, 3, 0.274, root_tolerance=0)


if __name__ == "__main__":
    unittest.main()
