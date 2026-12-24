import unittest

import numpy as np

from helikat.henry2013 import FlatSlice2013Geometry, _preinterpolate


class DetectorInterpolationTests(unittest.TestCase):
    def test_fixed_diagonal(self):
        geometry = FlatSlice2013Geometry(
            detector_u_count=2, detector_w_count=2, sources_per_turn=2,
            filter_lines=2, interpolation_factor=2,
        )
        data = np.array([[[0., 0.], [0., 4.]], [[2., 2.], [2., 6.]]])
        dense, spacing = _preinterpolate(data, geometry)
        self.assertEqual(dense.shape, (2, 3, 3))
        np.testing.assert_array_equal(dense[:, ::2, ::2], data)
        # The centre lies on the diagonal joining the two zero-valued
        # corners of the first cell.
        np.testing.assert_array_equal(dense[:, 1, 1], [0., 2.])
        self.assertEqual(spacing, geometry.delta_detector / 2)

    def test_affine_data_on_finer_grid(self):
        geometry = FlatSlice2013Geometry(
            detector_u_count=3, detector_w_count=4, sources_per_turn=2,
            filter_lines=2, interpolation_factor=3,
        )
        u, w = np.meshgrid(np.arange(3), np.arange(4), indexing="ij")
        data = np.stack([2*u - 3*w, 5 + 2*u - 3*w])
        dense, _ = _preinterpolate(data, geometry)
        uq, wq = np.meshgrid(np.arange(7)/3, np.arange(10)/3, indexing="ij")
        np.testing.assert_allclose(dense[0], 2*uq - 3*wq, atol=1e-14)
        np.testing.assert_allclose(dense[1], 5 + 2*uq - 3*wq, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
