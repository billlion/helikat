"""Check PI endpoints against the stored 2013 intervals and chord geometry."""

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
from helikat.pi_line import pi_line_interval


def chord_errors(x, y, intervals, *, z, radius, pitch):
    """Return transverse distance to the chord at the requested z and t."""
    sb, st = np.asarray(intervals).T
    h = pitch / (2 * np.pi)
    t = (z / h - sb) / (st - sb)
    cx = radius * ((1 - t) * np.cos(sb) + t * np.cos(st))
    cy = radius * ((1 - t) * np.sin(sb) + t * np.sin(st))
    return np.hypot(cx - x, cy - y), t


def image_error(actual, reference):
    error = actual - reference
    norm = np.linalg.norm(reference.ravel())
    relative = np.linalg.norm(error.ravel()) / norm if norm else (
        0.0 if not np.any(error) else np.inf
    )
    return f"max_abs={np.max(np.abs(error)):.6g}, relative_L2={relative:.6g}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "henry_2013",
    )
    parser.add_argument("--reconstruct", action="store_true",
                        help="compare slices using computed and stored intervals")
    parser.add_argument("--reference", type=Path,
                        help="also compare with F from the MATLAB export")
    parser.add_argument("--chord-tol", type=float, default=1e-9,
                        help="maximum computed chord error in geometry length units")
    args = parser.parse_args()
    if not np.isfinite(args.chord_tol) or args.chord_tol <= 0:
        parser.error("--chord-tol must be finite and positive")

    geo = FlatSlice2013Geometry()
    x, y = geo.image_coordinates
    xx, yy = np.meshgrid(x, y, indexing="ij")
    mask = xx**2 + yy**2 <= geo.fov_radius**2
    stored = loadmat(
        args.data_dir / "pi_intervals_z_minus_0p25.mat", variable_names=["PI"]
    )["PI"]
    if stored.shape != (*geo.image_shape, 2) or not np.isfinite(stored[mask]).all():
        parser.error("invalid stored PI array")
    computed = np.zeros_like(stored, dtype=float)
    computed[mask] = [
        pi_line_interval(a, b, geo.z, geo.radius, geo.pitch)
        for a, b in zip(xx[mask], yy[mask])
    ]
    delta = computed[mask] - stored[mask]
    worst = np.unravel_index(np.argmax(np.abs(delta)), delta.shape)
    pixel = tuple(int(i) for i in np.argwhere(mask)[worst[0]])
    print(f"Pixels: {mask.sum()}")
    print(f"Endpoint max_abs (rad): {np.max(np.abs(delta)):.9g} "
          f"at {pixel}, endpoint {worst[1]}")
    print(f"Endpoint RMS (rad): {np.sqrt(np.mean(delta**2)):.9g}")
    print(f"Max difference in source steps: {np.max(np.abs(delta))/geo.delta_s:.9g}")
    passed = True
    for name, intervals in (("stored", stored), ("computed", computed)):
        errors, t = chord_errors(
            xx[mask], yy[mask], intervals[mask], z=geo.z,
            radius=geo.radius, pitch=geo.pitch,
        )
        print(f"{name} chord max_abs={errors.max():.9g}, "
              f"RMS={np.sqrt(np.mean(errors**2)):.9g}")
        if name == "computed":
            passed = bool(np.isfinite(errors).all() and np.max(errors) <= args.chord_tol
                          and np.all((t >= 0) & (t <= 1))
                          and np.all(computed[mask, 1] > computed[mask, 0]))
    print(f"Computed chord geometry: {'PASS' if passed else 'FAIL'}")

    if args.reconstruct or args.reference:
        g = loadmat(args.data_dir / "projections.mat", variable_names=["g"])["g"]
        filtered = preprocess_flat_slice_2013(g, geo)
        options = {"angular_scale": geo.matlab_angular_scale}
        image_stored = backproject_flat_slice_2013(filtered, geo, stored, **options)
        image_computed = backproject_flat_slice_2013(filtered, geo, computed, **options)
        print("Computed vs stored PI image:", image_error(image_computed, image_stored))
        if args.reference:
            ref = loadmat(args.reference, variable_names=["F"])["F"]
            if ref.shape != image_computed.shape or not np.isfinite(ref).all():
                parser.error("invalid MATLAB F array")
            print("Computed PI vs MATLAB F:", image_error(image_computed, ref))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
