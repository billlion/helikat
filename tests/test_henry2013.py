import unittest

import numpy as np

from helikat.henry2013 import (
    FlatSlice2013Geometry,
    backproject_flat_slice_2013,
    preprocess_flat_slice_2013,
)


def small_geometry():
    return FlatSlice2013Geometry(
        detector_u_count=12, detector_w_count=4, sources_per_turn=32,
        filter_lines=8, image_shape=(3, 3), interpolation_factor=1,
    )


class Henry2013Tests(unittest.TestCase):
    def test_constant_data_has_zero_derivative(self):
        geometry = small_geometry()
        filtered = preprocess_flat_slice_2013(np.ones((33, 12, 4)), geometry)
        self.assertEqual(filtered.shape, (32, 12, 4))
        np.testing.assert_array_equal(filtered, 0)

    def test_backprojection_scale_and_fov(self):
        geometry = small_geometry()
        angles = geometry.source_angles
        centre = (angles[0] + angles[-1]) / 2
        intervals = np.empty((3, 3, 2))
        intervals[..., 0] = centre - 0.8
        intervals[..., 1] = centre + 0.8
        filtered = np.ones((32, 12, 4))
        raw = backproject_flat_slice_2013(filtered, geometry, intervals)
        scaled = backproject_flat_slice_2013(
            filtered, geometry, intervals, angular_scale=geometry.matlab_angular_scale
        )
        self.assertGreater(raw[1, 1], 0)
        self.assertEqual(raw[0, 0], 0)
        np.testing.assert_allclose(scaled, raw * geometry.matlab_angular_scale)

    def test_invalid_projection_shape(self):
        with self.assertRaisesRegex(ValueError, "projections must have shape"):
            preprocess_flat_slice_2013(np.zeros((32, 12, 4)), small_geometry())


if __name__ == "__main__":
    unittest.main()
