import math
import unittest
from dataclasses import replace

import numpy as np

from helikat.coverage import check_acquisition_coverage
from helikat.geometry import HelicalGeometry


def geometry(pitch=0.274):
    return HelicalGeometry(
        source_radius=3, source_to_detector=6, pitch_per_turn=pitch,
        sources_per_turn=256, source_angles=np.arange(-256, 257)*2*math.pi/256,
        detector_u_count=401, detector_w_count=401,
        detector_u_spacing=0.01, detector_w_spacing=0.01,
        detector_width=4.01, detector_height=4.01, voxel_spacing=0.01,
    )


class CoverageTests(unittest.TestCase):
    def test_centre_analytic_bounds(self):
        for pitch in (0.274, -0.274):
            geo = geometry(pitch)
            z = 0.05
            result = check_acquisition_coverage([[0, 0, z]], geo)
            self.assertTrue(result.covered[0])
            np.testing.assert_allclose(result.detector_u_bounds[0], [0, 0], atol=1e-13)
            half = geo.source_to_detector * abs(geo.pitch_per_radian) * math.pi / (2*geo.radius)
            np.testing.assert_allclose(result.detector_w_bounds[0], [-half, half], atol=1e-12)

    def test_clipping_and_source_ends(self):
        geo = geometry()
        late = replace(geo, source_angles=np.linspace(0, 2*math.pi, 257))
        result = check_acquisition_coverage([[0, 0, 0]], late)
        self.assertTrue(result.missing_start[0])
        self.assertFalse(result.missing_end[0])
        early = replace(geo, source_angles=np.linspace(-2*math.pi, 0, 257))
        self.assertTrue(check_acquisition_coverage([[0, 0, 0]], early).missing_end[0])
        narrow = replace(geo, detector_u_count=3, detector_width=0.03,
                         detector_w_count=3, detector_height=0.03)
        result = check_acquisition_coverage([[0.8, 0.3, 0]], narrow)
        self.assertTrue(result.outside_u[0])
        self.assertTrue(result.outside_w[0])
        self.assertFalse(result.covered[0])

    def test_extrema_against_dense_samples(self):
        rng = np.random.default_rng(27)
        for pitch in (0.274, -0.274):
            geo = geometry(pitch)
            points = rng.uniform(-1, 1, (12, 3))
            points[:, 2] *= 0.1
            result = check_acquisition_coverage(points, geo)
            for i, (x, y, z) in enumerate(points):
                s = np.linspace(*result.pi_intervals[i], 20001)
                den = geo.radius - x*np.cos(s) - y*np.sin(s)
                u = geo.source_to_detector * (-x*np.sin(s) + y*np.cos(s)) / den
                w = geo.source_to_detector * (z - geo.pitch_per_radian*s) / den
                for bounds, samples in ((result.detector_u_bounds[i], u),
                                        (result.detector_w_bounds[i], w)):
                    self.assertLessEqual(bounds[0], samples.min() + 1e-12)
                    self.assertGreaterEqual(bounds[1], samples.max() - 1e-12)
                    np.testing.assert_allclose(bounds, [samples.min(), samples.max()],
                                               atol=2e-7, rtol=0)

    def test_offset_and_irregular_views(self):
        geo = geometry()
        a = check_acquisition_coverage([[0.3, 0.1, 0.02]], geo)
        b = check_acquisition_coverage([[0.3, 0.1, 2.02]], geo, source_z_offset=2)
        np.testing.assert_allclose(a.pi_intervals, b.pi_intervals, atol=1e-12)
        np.testing.assert_allclose(a.detector_w_bounds, b.detector_w_bounds, atol=1e-12)
        angles = geo.source_angles.copy()
        angles[12] += 0.001
        irregular = check_acquisition_coverage([[0, 0, 0]], replace(geo, source_angles=angles))
        self.assertFalse(irregular.uniform_view_spacing)
        self.assertGreater(irregular.max_view_gap, geo.delta_s)

    def test_invalid_inputs(self):
        for points in ([], [[3, 0, 0]], [[0, 0, float('nan')]]):
            with self.subTest(points=points), self.assertRaises(ValueError):
                check_acquisition_coverage(points, geometry())
        with self.assertRaises(ValueError):
            check_acquisition_coverage([[0, 0, 0]], geometry(), view_padding=-1)


if __name__ == '__main__':
    unittest.main()
