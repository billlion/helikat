"""The flat-detector reconstruction in the original 2013 MATLAB script.

This path follows HT/originals/flat_slice.m. Its sampling grid and forward
difference convention differ from the later preprocessing in rebinning.py.
The default has no optional low-pass filter, as in the MATLAB example.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import asin, pi

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import fftconvolve

from .backprojection import _matlab_round, _pi_taper
from .pi_line import pi_line_interval


@dataclass(frozen=True)
class FlatSlice2013Geometry:
    """Geometry and sampling conventions of the original flat_slice.m."""

    z: float = -0.25
    radius: float = 3.0
    source_to_detector: float = 6.0
    pitch: float = 0.274
    fov_radius: float = 1.0
    detector_u_count: int = 138
    detector_w_count: int = 16
    detector_height: float = 0.5
    detector_shift: float = 0.0
    sources_per_turn: int = 256
    filter_lines: int = 64
    image_shape: tuple[int, int] = (256, 256)
    roi: tuple[float, float, float, float] = (-1.0, 1.0, -1.0, 1.0)
    interpolation_factor: int = 2

    def __post_init__(self) -> None:
        if not np.isfinite((
            self.z, self.radius, self.source_to_detector, self.pitch,
            self.fov_radius, self.detector_height, self.detector_shift, *self.roi,
        )).all():
            raise ValueError("geometry values must be finite")
        if not 0 < self.fov_radius < self.radius:
            raise ValueError("fov_radius must lie between zero and radius")
        if min(self.source_to_detector, self.pitch, self.detector_height) <= 0:
            raise ValueError("distance, pitch and detector height must be positive")
        if min(self.detector_u_count, self.detector_w_count, self.sources_per_turn,
               self.filter_lines, *self.image_shape) < 2:
            raise ValueError("sampling counts must be at least two")
        if self.detector_w_count % 2 or self.filter_lines % 2:
            raise ValueError("the MATLAB scheme uses even detector-w and filter-line counts")
        if self.interpolation_factor < 1 or int(self.interpolation_factor) != self.interpolation_factor:
            raise ValueError("interpolation_factor must be a positive integer")
        if self.roi[0] >= self.roi[1] or self.roi[2] >= self.roi[3]:
            raise ValueError("ROI bounds must be increasing")

    @property
    def delta_s(self) -> float:
        return 2.0 * pi / self.sources_per_turn

    @property
    def delta_detector(self) -> float:
        return self.detector_height / self.detector_w_count

    @property
    def h(self) -> float:
        return self.pitch / (2.0 * pi)

    @property
    def alpha_m(self) -> float:
        return asin(self.fov_radius / self.radius)

    @property
    def source_angles(self) -> NDArray[np.float64]:
        start = self.z / self.h - pi
        return start + self.delta_s * np.arange(self.sources_per_turn + 1)

    @property
    def sample_angles(self) -> NDArray[np.float64]:
        # The finite differences are centred halfway between source views.
        return self.source_angles[:-1] + self.delta_s / 2.0

    @property
    def u(self) -> NDArray[np.float64]:
        n = self.detector_u_count
        return (np.arange(n) + self.detector_shift - n / 2.0 + 0.5) * self.delta_detector

    @property
    def w(self) -> NDArray[np.float64]:
        m = self.detector_w_count
        return (np.arange(m) - m / 2.0 + 0.5) * self.delta_detector

    @property
    def image_coordinates(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        xmin, xmax, ymin, ymax = self.roi
        nx, ny = self.image_shape
        # The original script includes the ROI endpoints.
        return np.linspace(xmin, xmax, nx), np.linspace(ymin, ymax, ny)

    @property
    def matlab_angular_scale(self) -> float:
        """Scale applied after the weighted sum in the original script."""
        return self.delta_s / (2.0 * pi)


def _kappa_positions(
    geometry: FlatSlice2013Geometry,
) -> NDArray[np.float64]:
    psi = np.linspace(-pi / 2.0 - geometry.alpha_m,
                      pi / 2.0 + geometry.alpha_m, geometry.filter_lines)
    ratio = np.ones_like(psi)
    nonzero = np.abs(psi) > 1e-14
    ratio[nonzero] = psi[nonzero] / np.tan(psi[nonzero])
    distance = geometry.source_to_detector
    return distance * geometry.h / geometry.radius * (
        psi[None, :] + ratio[None, :] * geometry.u[:-1, None] / distance
    )


def preprocess_flat_slice_2013(
    projections: ArrayLike,
    geometry: FlatSlice2013Geometry,
    *,
    stage_outputs: dict[str, NDArray[np.float64]] | None = None,
) -> NDArray[np.float64]:
    """Compute g5 using the derivative and rebinning steps in flat_slice.m.

    Input axes are (view, detector-u, detector-w). The output has one fewer
    view, with the same detector dimensions. If supplied, stage_outputs is
    populated with g1 through g5 for reference comparisons. Keeping these
    arrays increases memory use.
    """
    g = np.asarray(projections, dtype=np.float64)
    n, m = geometry.detector_u_count, geometry.detector_w_count
    expected = (geometry.sources_per_turn + 1, n, m)
    if g.shape != expected:
        raise ValueError(f"projections must have shape {expected}, got {g.shape}")
    ds = geometry.delta_s
    dd = geometry.delta_detector
    distance = geometry.source_to_detector
    u, w = geometry.u[:-1], geometry.w[:-1]

    # Average the four edge differences in each cell in each direction.
    d1 = (
        (g[1:, :-1, :-1] - g[:-1, :-1, :-1])
        + (g[1:, :-1, 1:] - g[:-1, :-1, 1:])
        + (g[1:, 1:, :-1] - g[:-1, 1:, :-1])
        + (g[1:, 1:, 1:] - g[:-1, 1:, 1:])
    ) / (4.0 * ds)
    d2 = (
        (g[:-1, 1:, :-1] - g[:-1, :-1, :-1])
        + (g[:-1, 1:, 1:] - g[:-1, :-1, 1:])
        + (g[1:, 1:, :-1] - g[1:, :-1, :-1])
        + (g[1:, 1:, 1:] - g[1:, :-1, 1:])
    ) / (4.0 * dd)
    d3 = (
        (g[:-1, :-1, 1:] - g[:-1, :-1, :-1])
        + (g[:-1, 1:, 1:] - g[:-1, 1:, :-1])
        + (g[1:, :-1, 1:] - g[1:, :-1, :-1])
        + (g[1:, 1:, 1:] - g[1:, 1:, :-1])
    ) / (4.0 * dd)
    g1 = d1 + (u[None, :, None]**2 + distance**2) / distance * d2
    g1 += u[None, :, None] * w[None, None, :] / distance * d3
    del d1, d2, d3
    if stage_outputs is not None:
        # MATLAB allocates M columns in w and leaves the final one zero.
        stage_outputs["g1"] = np.pad(g1, ((0, 0), (0, 0), (0, 1)))

    g2 = np.zeros((g1.shape[0], n - 1, m), dtype=np.float64)
    length_weight = distance / np.sqrt(
        u[:, None]**2 + distance**2 + w[None, :]**2
    )
    g2[:, :, :-1] = g1 * length_weight[None, :, :]
    del g1
    if stage_outputs is not None:
        stage_outputs["g2"] = g2

    w_k = _kappa_positions(geometry)
    position = w_k / dd
    floor_position = np.floor(position).astype(np.int64)
    lower = np.clip(floor_position + m // 2, 0, m - 2)
    fraction = position - floor_position
    g3 = np.empty((g.shape[0] - 1, n - 1, geometry.filter_lines))
    for i in range(n - 1):
        g3[:, i, :] = (
            (1.0 - fraction[i])[None, :] * g2[:, i, lower[i]]
            + fraction[i][None, :] * g2[:, i, lower[i] + 1]
        )
    del g2
    if stage_outputs is not None:
        stage_outputs["g3"] = g3

    q = n - 1
    offsets = np.arange(-q, q + 1)
    ideal = np.zeros(2 * q + 1)
    odd = offsets % 2 != 0
    ideal[odd] = 2.0 / (pi * offsets[odd])
    window = np.fft.fftshift(
        np.fft.ifft(np.fft.fftshift(np.hanning(2 * q + 1)))
    ).real
    kernel = np.convolve(window, ideal)[q:3 * q + 1]
    g4 = fftconvolve(g3, kernel[None, :, None], mode="full", axes=1)[:, q:2*q, :]
    del g3
    if stage_outputs is not None:
        stage_outputs["g4"] = g4

    # The original leaves the last u row and points outside the kappa lines zero.
    g5 = np.zeros((g.shape[0] - 1, n, m), dtype=np.float64)
    for i in range(n - 1):
        curve = w_k[i]
        brackets = ((geometry.w[:, None] >= curve[None, :-1])
                    & (geometry.w[:, None] <= curve[None, 1:]))
        for j in np.flatnonzero(brackets.any(axis=1)):
            candidates = np.flatnonzero(brackets[j])
            # MATLAB searches from opposite ends in the two detector halves.
            k = candidates[0] if i >= n // 2 - 1 else candidates[-1]
            c = (geometry.w[j] - curve[k]) / (curve[k + 1] - curve[k])
            g5[:, i, j] = (1.0 - c) * g4[:, i, k] + c * g4[:, i, k + 1]
    if stage_outputs is not None:
        stage_outputs["g5"] = g5
    return g5


def _preinterpolate(
    g5: NDArray[np.float64], geometry: FlatSlice2013Geometry
) -> tuple[NDArray[np.float64], float]:
    """Interpolate on the detector grid using a fixed cell diagonal.

    Each cell is split from (u_high, w_low) to (u_low, w_high).
    This diagonal is consistent with the reported 2013 MATLAB comparison.
    A scattered Delaunay interpolator can choose either diagonal on a
    rectangular grid.
    """
    factor = geometry.interpolation_factor
    if factor == 1:
        return g5, geometry.delta_detector
    views, nu, nw = g5.shape
    qu = np.arange((nu - 1) * factor + 1)
    qw = np.arange((nw - 1) * factor + 1)
    iu = np.minimum(qu // factor, nu - 2)
    iw = np.minimum(qw // factor, nw - 2)
    tu = (qu - iu * factor) / factor
    tw = (qw - iw * factor) / factor
    dense = np.empty((views, qu.size, qw.size), dtype=np.float64)
    for j, (i, u_fraction) in enumerate(zip(iu, tu)):
        a = g5[:, i, iw]
        b = g5[:, i + 1, iw]
        c = g5[:, i, iw + 1]
        d = g5[:, i + 1, iw + 1]
        dense[:, j, :] = np.where(
            u_fraction + tw <= 1,
            (1 - u_fraction - tw) * a + u_fraction * b + tw * c,
            (1 - tw) * b + (1 - u_fraction) * c + (u_fraction + tw - 1) * d,
        )
    return dense, geometry.delta_detector / factor


def backproject_flat_slice_2013(
    filtered: ArrayLike,
    geometry: FlatSlice2013Geometry,
    pi_intervals: ArrayLike | None = None,
    *,
    angular_scale: float = 1.0,
) -> NDArray[np.float64]:
    """Return the weighted slice sum, multiplied by the supplied angular scale.

    The default is the raw sum. The original script uses
    geometry.matlab_angular_scale. Keeping this explicit allows the scale to
    be compared with other implementations.
    """
    g5 = np.asarray(filtered, dtype=np.float64)
    expected = (geometry.sources_per_turn, geometry.detector_u_count,
                geometry.detector_w_count)
    if g5.shape != expected:
        raise ValueError(f"filtered data must have shape {expected}, got {g5.shape}")
    if not np.isfinite(angular_scale):
        raise ValueError("angular_scale must be finite")
    x, y = geometry.image_coordinates
    if pi_intervals is None:
        intervals = np.full((x.size, y.size, 2), np.nan)
        for i, xi in enumerate(x):
            for j, yj in enumerate(y):
                if xi*xi + yj*yj <= geometry.fov_radius**2:
                    intervals[i, j] = pi_line_interval(
                        xi, yj, geometry.z, geometry.radius, geometry.pitch
                    )
    else:
        intervals = np.asarray(pi_intervals, dtype=np.float64)
        if intervals.shape != (x.size, y.size, 2):
            raise ValueError("PI intervals must have shape (image-x, image-y, 2)")

    dense, spacing = _preinterpolate(g5, geometry)
    angles = geometry.sample_angles
    cos_s, sin_s = np.cos(angles), np.sin(angles)
    start = geometry.source_angles[0]
    ds = geometry.delta_s
    image = np.zeros((x.size, y.size))
    for i, xi in enumerate(x):
        for j, yj in enumerate(y):
            if xi*xi + yj*yj > geometry.fov_radius**2:
                continue
            sb, st = intervals[i, j]
            if not np.isfinite([sb, st]).all() or st <= sb:
                raise ValueError("invalid PI interval in the reconstruction ROI")
            first = int(np.floor((sb - start) / ds + 1.0)) - 3
            stop = int(np.ceil((st - start) / ds + 1.0)) + 2
            indices = np.arange(first, stop)
            if indices.size == 0 or first < 0 or stop > angles.size:
                raise ValueError("PI interval plus padding exceeds available views")
            vstar = geometry.radius - xi*cos_s[indices] - yj*sin_s[indices]
            ustar = geometry.source_to_detector * (
                -xi*sin_s[indices] + yj*cos_s[indices]
            ) / vstar
            wstar = geometry.source_to_detector * (
                geometry.z - geometry.h * angles[indices]
            ) / vstar
            # The original indexes the uniformly pre-interpolated grid about zero.
            iu = _matlab_round(ustar / spacing + (dense.shape[1] - 1)/2 + 1) - 1
            iw = _matlab_round(wstar / spacing + (dense.shape[2] - 1)/2 + 1) - 1
            iu = np.clip(iu, 0, dense.shape[1] - 1)
            iw = np.clip(iw, 0, dense.shape[2] - 1)
            rho = _pi_taper(angles[indices], sb, st, ds)
            image[i, j] = np.sum(rho * dense[indices, iu, iw] / vstar)
    return angular_scale * image


def reconstruct_flat_slice_2013(
    projections: ArrayLike,
    geometry: FlatSlice2013Geometry,
    pi_intervals: ArrayLike | None = None,
    *,
    angular_scale: float = 1.0,
) -> NDArray[np.float64]:
    """Run the original flat-slice stages with an explicit final scale."""
    filtered = preprocess_flat_slice_2013(projections, geometry)
    return backproject_flat_slice_2013(
        filtered, geometry, pi_intervals, angular_scale=angular_scale
    )

