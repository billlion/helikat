import unittest
from pathlib import Path

import numpy as np

from tools.compare_henry_2013 import compare_arrays
from tools.export_henry_2013_reference import instrument
from helikat.henry2013 import FlatSlice2013Geometry, preprocess_flat_slice_2013


class ReferenceToolsTests(unittest.TestCase):
    def test_comparison_reports_mismatch(self):
        ok, _ = compare_arrays([1., 2.], [1., 3.], rtol=0, atol=0)
        self.assertFalse(ok)
        self.assertFalse(compare_arrays([1.], [1., 2.], rtol=0, atol=0)[0])
        self.assertFalse(compare_arrays([np.nan], [0.], rtol=0, atol=0)[0])
        self.assertTrue(compare_arrays([1.001], [1.], rtol=0.002, atol=0)[0])

    def test_stage_capture_preserves_result_and_matlab_shapes(self):
        geo = FlatSlice2013Geometry(
            detector_u_count=12, detector_w_count=4, sources_per_turn=32,
            filter_lines=8, image_shape=(3, 3), interpolation_factor=1,
        )
        g = np.random.default_rng(3).normal(size=(33, 12, 4))
        stages = {}
        actual = preprocess_flat_slice_2013(g, geo, stage_outputs=stages)
        np.testing.assert_array_equal(actual, preprocess_flat_slice_2013(g, geo))
        self.assertEqual(stages["g1"].shape, (32, 11, 4))
        np.testing.assert_array_equal(stages["g1"][:, :, -1], 0)
        self.assertEqual(stages["g3"].shape, (32, 11, 8))
        self.assertIs(stages["g5"], actual)

    def test_exporter_rejects_unknown_source(self):
        with self.assertRaises(ValueError):
            instrument("unexpected source", Path("."), Path("reference.mat"), False)


if __name__ == "__main__":
    unittest.main()
