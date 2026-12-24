"""Geometric PI-arc coverage for a finite, constant-pitch helix.

This checks direct voxel rays on the PI arc. It does not certify the raw
detector footprint of the nonlocal Hilbert filter or transverse object support.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, atan2, ceil, cos, floor, hypot, pi, sin

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from .geometry import HelicalGeometry
from .pi_line import pi_line_interval


@dataclass(frozen=True)
class AcquisitionCoverage:
    """Per-point results in the same order as the input points."""

    pi_intervals: NDArray[np.float64]
    detector_u_bounds: NDArray[np.float64]
    detector_w_bounds: NDArray[np.float64]
    missing_start: NDArray[np.bool_]
    missing_end: NDArray[np.bool_]
    outside_u: NDArray[np.bool_]
    outside_w: NDArray[np.bool_]
    max_view_gap: float
    uniform_view_spacing: bool

    @property
    def covered(self) -> NDArray[np.bool_]:
        """Points passing the finite-view and direct-ray detector checks."""
        return ~(self.missing_start | self.missing_end | self.outside_u | self.outside_w)

    def summary(self) -> dict:
        """Return counts and the required angular range."""
        return {
            "points": int(self.covered.size),
            "covered": int(self.covered.sum()),
            "missing_start": int(self.missing_start.sum()),
            "missing_end": int(self.missing_end.sum()),
            "outside_u": int(self.outside_u.sum()),
            "outside_w": int(self.outside_w.sum()),
            "required_angle_range": (
                float(self.pi_intervals[:, 0].min()),
                float(self.pi_intervals[:, 1].max()),
            ),
            "max_view_gap": self.max_view_gap,
            "uniform_view_spacing": self.uniform_view_spacing,
        }


def _periodic_points(base: float, period: float, lo: float, hi: float) -> list[float]:
    return [
        base + k * period
        for k in range(ceil((lo - base) / period), floor((hi - base) / period) + 1)
        if lo < base + k * period < hi
    ]


def _detector_bounds(x, y, z, radius, distance, h, sb, st):
    """Extrema of the flat-panel coordinates over the continuous PI arc."""
    r = hypot(x, y)
    phi = atan2(y, x)

    def q(s):
        return x * cos(s) + y * sin(s)

    def n(s):
        return -x * sin(s) + y * cos(s)

    def u(s):
        return distance * n(s) / (radius - q(s))

    def w(s):
        return distance * (z - h * s) / (radius - q(s))

    u_candidates = [sb, st]
    if r:
        # u' has numerator r^2 - R q(s).
        angle = acos(r / radius)
        for base in (phi - angle, phi + angle):
            u_candidates.extend(_periodic_points(base, 2 * pi, sb, st))

    # w' has numerator G = -h(R-q) + (z-hs)n.
    # G' = -(z-hs)q, so splitting at these zeros brackets every
    # sign-changing stationary point. Include split points for tangencies.
    splits = [sb, st]
    if sb < z / h < st:
        splits.append(z / h)
    if r:
        splits.extend(_periodic_points(phi + pi / 2, pi, sb, st))
    splits = sorted(set(splits))

    def g(s):
        return -h * (radius - q(s)) + (z - h * s) * n(s)

    w_candidates = list(splits)
    for left, right in zip(splits, splits[1:]):
        if np.signbit(g(left)) != np.signbit(g(right)):
            w_candidates.append(brentq(g, left, right, xtol=1e-13))
    us = [u(s) for s in u_candidates]
    ws = [w(s) for s in w_candidates]
    return (min(us), max(us)), (min(ws), max(ws))


def check_acquisition_coverage(
    points: ArrayLike,
    geometry: HelicalGeometry,
    *,
    view_padding: int = 3,
    source_z_offset: float = 0.0,
    detector_tolerance: float = 0.0,
) -> AcquisitionCoverage:
    """Check finite source angles and direct PI-ray detector coverage.

    Points have shape (N, 3). The assumed trajectory is
    (R cos(s), R sin(s), source_z_offset + h*s), using geometry.source_angles
    as the recorded, unwrapped view angles. For nonuniform views the padding
    counts actual samples on each side of the PI interval, beyond the
    bracketing samples. The default reserves three additional views on
    each side. This does not
    validate measured source z positions or the rebinning/filter footprint.

    Detector limits are the first and last pixel centres in geometry.u and
    geometry.w. A positive detector_tolerance permits that much additional
    distance in detector length units.
    """
    xyz = np.asarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("points must be a nonempty finite (N, 3) array")
    if np.any(np.hypot(xyz[:, 0], xyz[:, 1]) >= geometry.radius):
        raise ValueError("all points must lie strictly inside the helix cylinder")
    if not isinstance(view_padding, (int, np.integer)) or view_padding < 0:
        raise ValueError("view_padding must be a nonnegative integer")
    if not np.isfinite(source_z_offset):
        raise ValueError("source_z_offset must be finite")
    if not np.isfinite(detector_tolerance) or detector_tolerance < 0:
        raise ValueError("detector_tolerance must be finite and nonnegative")

    angles = geometry.source_angles
    intervals = np.empty((len(xyz), 2))
    ub = np.empty_like(intervals)
    wb = np.empty_like(intervals)
    for i, (x, y, z) in enumerate(xyz):
        z -= source_z_offset
        sb, st = pi_line_interval(x, y, z, geometry.radius, geometry.pitch_per_turn)
        intervals[i] = sb, st
        ub[i], wb[i] = _detector_bounds(
            x, y, z, geometry.radius, geometry.source_to_detector,
            geometry.pitch_per_radian, sb, st,
        )

    # Count acquired views on each side, including an exact endpoint view.
    left = np.searchsorted(angles, intervals[:, 0], side="right") - 1
    right = np.searchsorted(angles, intervals[:, 1], side="left")
    missing_start = left < view_padding
    missing_end = right + view_padding >= angles.size
    u, w = geometry.u, geometry.w
    outside_u = (ub[:, 0] < u[0] - detector_tolerance) | (ub[:, 1] > u[-1] + detector_tolerance)
    outside_w = (wb[:, 0] < w[0] - detector_tolerance) | (wb[:, 1] > w[-1] + detector_tolerance)
    gaps = np.diff(angles)
    return AcquisitionCoverage(
        intervals, ub, wb, missing_start, missing_end, outside_u, outside_w,
        float(gaps.max()), bool(np.allclose(gaps, geometry.delta_s, rtol=1e-6, atol=1e-10)),
    )
