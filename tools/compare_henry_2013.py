"""Compare Python stages with an instrumented MATLAB flat_slice.m run."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from helikat.henry2013 import (
    FlatSlice2013Geometry,
    backproject_flat_slice_2013,
    preprocess_flat_slice_2013,
)


def compare_arrays(actual, reference, *, rtol: float, atol: float):
    """Compare without fitting or applying a scale to either array."""
    actual, reference = np.asarray(actual), np.asarray(reference)
    if actual.shape != reference.shape:
        return False, f"shape {actual.shape} != {reference.shape}"
    if not np.isfinite(actual).all() or not np.isfinite(reference).all():
        return False, "non-finite values"
    error = np.abs(actual - reference)
    index = tuple(int(i) for i in np.unravel_index(int(np.argmax(error)), error.shape))
    norm = np.linalg.norm(reference.ravel())
    error_norm = np.linalg.norm(error.ravel())
    relative = error_norm / norm if norm else (0.0 if error_norm == 0 else np.inf)
    passed = bool(np.all(error <= atol + rtol * np.abs(reference)))
    return passed, (
        f"max_abs={error[index]:.6g} at {index}, relative_L2={relative:.6g}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="MATLAB reference .mat file")
    parser.add_argument(
        "--data-dir", type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "henry_2013",
    )
    parser.add_argument("--stages-only", action="store_true", help="skip the image")
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--atol", type=float, default=1e-10)
    args = parser.parse_args()
    if not np.isfinite([args.rtol, args.atol]).all() or min(args.rtol, args.atol) < 0:
        parser.error("tolerances must be finite and nonnegative")

    names = ["g1", "g2", "g3", "g4", "g5"]
    if not args.stages_only:
        names.append("F")
    reference = loadmat(args.reference, variable_names=names)
    missing = [name for name in names if name not in reference]
    if missing:
        parser.error(f"reference is missing {', '.join(missing)}")
    g = loadmat(args.data_dir / "projections.mat", variable_names=["g"])["g"]
    geometry = FlatSlice2013Geometry()
    stages = {}
    filtered = preprocess_flat_slice_2013(g, geometry, stage_outputs=stages)
    passed = True
    for name in names[:5]:
        ok, detail = compare_arrays(
            stages[name], reference[name], rtol=args.rtol, atol=args.atol
        )
        print(f"{name}: {'PASS' if ok else 'FAIL'} {detail}")
        passed &= ok
    del stages
    if not args.stages_only:
        intervals = loadmat(
            args.data_dir / "pi_intervals_z_minus_0p25.mat", variable_names=["PI"]
        )["PI"]
        image = backproject_flat_slice_2013(
            filtered, geometry, intervals, angular_scale=geometry.matlab_angular_scale
        )
        ok, detail = compare_arrays(image, reference["F"], rtol=args.rtol, atol=args.atol)
        print(f"F: {'PASS' if ok else 'FAIL'} {detail}")
        passed &= ok
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
