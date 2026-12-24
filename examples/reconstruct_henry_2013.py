"""Reconstruct the bundled 2013 fixture (install helikat with pip install -e .)."""

from __future__ import annotations

import argparse

import numpy as np

from helikat.henry2013 import FlatSlice2013Geometry, reconstruct_flat_slice_2013
from henry_2013_case import load_case


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="henry_2013_slice.npy")
    parser.add_argument(
        "--matlab-scale", action="store_true",
        help="apply the angular factor used in flat_slice.m",
    )
    args = parser.parse_args()
    case = load_case()
    geometry = FlatSlice2013Geometry(
        z=case.z, radius=case.radius, source_to_detector=case.source_to_detector,
        pitch=case.pitch, detector_u_count=case.projections.shape[1],
        detector_w_count=case.detector_w_count, detector_height=case.detector_height,
        sources_per_turn=case.sources_per_turn, filter_lines=4 * case.detector_w_count,
        image_shape=(case.image_size, case.image_size),
        roi=(*case.roi, *case.roi), interpolation_factor=case.interpolation_factor,
    )
    scale = geometry.matlab_angular_scale if args.matlab_scale else 1.0
    image = reconstruct_flat_slice_2013(
        case.projections, geometry, case.pi_intervals, angular_scale=scale
    )
    np.save(args.output, image)
    print(f"Saved {image.shape} slice to {args.output} (angular scale {scale:g})")


if __name__ == "__main__":
    main()
