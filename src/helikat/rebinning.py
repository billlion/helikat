"""Derivative, filtering, and rebinning stages of Henry's MATLAB pipeline.

Input projection arrays use axes (view, detector-u, detector-w). The stages
preserve the legacy constant-pitch, uniform-view-spacing assumptions.
"""

from __future__ import annotations

from math import pi

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import fftconvolve

from .geometry import HelicalGeometry


def differentiate_projections(
    projections: ArrayLike, geometry: HelicalGeometry
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Translate funcDiff: approximate the detector-directional derivative.

    Returns (g1us, g1w), with shapes (K-2, N-1, M) and
    (K-2, N-1, M-1), respectively.
    """
    g = np.asarray(projections, dtype=np.float64)
    expected = (
        geometry.source_angles.size,
        geometry.detector_u_count,
        geometry.detector_w_count,
    )
    if g.shape != expected:
        raise ValueError(f"projections must have shape {expected}, got {g.shape}")

    delta_s = geometry.delta_s
    delta_u = geometry.detector_u_spacing
    delta_w = geometry.detector_w_spacing
    distance = geometry.source_to_detector
    u = geometry.derivative_u
    w = geometry.w

    b = 1.0 / delta_s
    interpolation_parameter = b / 2.0
    u_coefficient = (
        b
        + 2.0 * (u**2 + distance**2) / (distance * delta_u)
        - 2.0 * interpolation_parameter
    )
    g1us = 0.5 * (
        interpolation_parameter
        * (
            (g[2:, 1:, :] - g[:-2, :-1, :])
            + (g[2:, :-1, :] - g[:-2, 1:, :])
        )
        + u_coefficient[None, :, None]
        * (g[1:-1, 1:, :] - g[1:-1, :-1, :])
    )

    w_coefficient = (
        u[None, :, None]
        * (w[:-1] + delta_w)[None, None, :]
        / (2.0 * distance * delta_w)
    )
    g1w = w_coefficient * (
        g[1:-1, :-1, 1:]
        + g[1:-1, 1:, 1:]
        - g[1:-1, :-1, :-1]
        - g[1:-1, 1:, :-1]
    )
    return g1us, g1w


def correct_ray_lengths(
    g1us: ArrayLike,
    g1w: ArrayLike,
    geometry: HelicalGeometry,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Translate funcLength's two detector-ray length corrections."""
    derivative_u = np.asarray(g1us, dtype=np.float64)
    derivative_w = np.asarray(g1w, dtype=np.float64)
    n = geometry.detector_u_count
    m = geometry.detector_w_count
    if derivative_u.ndim != 3 or derivative_u.shape[1:] != (n - 1, m):
        raise ValueError("g1us must have shape (views-2, detector_u_count-1, detector_w_count)")
    if derivative_w.shape != (*derivative_u.shape[:2], m - 1):
        raise ValueError("g1w must have shape (views-2, detector_u_count-1, detector_w_count-1)")

    distance = geometry.source_to_detector
    u = geometry.derivative_u
    w = geometry.w
    length_u = distance / np.sqrt(
        u[:, None] ** 2 + distance**2 + w[None, :] ** 2
    )
    length_w = distance / np.sqrt(
        u[:, None] ** 2
        + distance**2
        + (w[:-1][None, :] + 0.5 * geometry.detector_w_spacing) ** 2
    )
    return (
        derivative_u * length_u[None, :, :],
        derivative_w * length_w[None, :, :],
    )


def _kappa_detector_positions(
    geometry: HelicalGeometry,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (psi, w_k(u, psi)) from the legacy rebinning formula."""
    psi = geometry.kappa_angles
    u = geometry.derivative_u
    ratio = np.ones_like(psi)
    nonzero = np.abs(psi) > 1e-14
    ratio[nonzero] = psi[nonzero] / np.tan(psi[nonzero])
    w_k = (
        geometry.source_to_detector
        * geometry.pitch_per_radian
        / geometry.radius
        * (
            psi[None, :]
            + ratio[None, :] * u[:, None] / geometry.source_to_detector
        )
    )
    return psi, w_k


def forward_rebin(
    g2us: ArrayLike,
    g2w: ArrayLike,
    geometry: HelicalGeometry,
) -> NDArray[np.float64]:
    """Translate funcForwardrebinn to kappa-line coordinates."""
    along_u = np.asarray(g2us, dtype=np.float64)
    across_w = np.asarray(g2w, dtype=np.float64)
    n = geometry.detector_u_count
    m = geometry.detector_w_count
    if along_u.ndim != 3 or along_u.shape[1:] != (n - 1, m):
        raise ValueError("g2us has incompatible detector dimensions")
    if across_w.shape != (*along_u.shape[:2], m - 1):
        raise ValueError("g2w has incompatible detector dimensions")

    _, w_k = _kappa_detector_positions(geometry)
    positions = 1.0 + (w_k - geometry.w[0]) / geometry.detector_w_spacing
    lower_one_based = np.maximum(1, np.floor(positions).astype(np.int64))
    lower = lower_one_based - 1
    upper = np.minimum(lower + 1, m - 1)
    fraction = positions - lower_one_based
    derivative_index = np.clip(lower, 0, m - 2)

    views = along_u.shape[0]
    result = np.empty(
        (views, n - 1, geometry.filter_line_count), dtype=np.float64
    )
    for i in range(n - 1):
        g_us_low = along_u[:, i, lower[i]]
        g_us_high = along_u[:, i, upper[i]]
        g_w = across_w[:, i, derivative_index[i]]
        interpolated = (
            g_w
            + (1.0 - fraction[i])[None, :] * g_us_low
            + fraction[i][None, :] * g_us_high
        )
        boundary = (
            along_u[:, i, -1] + across_w[:, i, -1]
        )[:, None]
        result[:, i, :] = np.where(positions[i][None, :] >= m, boundary, interpolated)
    return result


def hilbert_filter(
    rebinned: ArrayLike, geometry: HelicalGeometry
) -> NDArray[np.float64]:
    """Translate funcHilbert's windowed discrete Hilbert filtering."""
    g3 = np.asarray(rebinned, dtype=np.float64)
    q = geometry.detector_u_count - 1
    if g3.ndim != 3:
        raise ValueError("rebinned data must be a 3D array")
    expected_shape = (g3.shape[0], q, geometry.filter_line_count)
    if g3.shape != expected_shape:
        raise ValueError(f"rebinned data must have shape (views-2, {q}, {geometry.filter_line_count})")

    n = np.arange(-q, q + 1, dtype=np.int64)
    ideal = np.zeros(2 * q + 1, dtype=np.float64)
    odd = n % 2 != 0
    ideal[odd] = 2.0 / (pi * n[odd])
    window = np.hanning(2 * q + 1)
    window_transform = np.fft.fftshift(
        np.fft.ifft(np.fft.fftshift(window))
    ).real
    kernel = np.convolve(window_transform, ideal)[q : 3 * q + 1]

    full = fftconvolve(
        g3,
        kernel[None, :, None],
        mode="full",
        axes=1,
    )
    return full[:, q : 2 * q, :]


def backward_rebin(
    filtered: ArrayLike, geometry: HelicalGeometry
) -> NDArray[np.float64]:
    """Translate funcBackrebinn from kappa-line to detector coordinates."""
    g4 = np.asarray(filtered, dtype=np.float64)
    n = geometry.detector_u_count
    m = geometry.detector_w_count
    if g4.ndim != 3:
        raise ValueError("filtered data must be a 3D array")
    expected = (g4.shape[0], n - 1, geometry.filter_line_count)
    if g4.shape != expected:
        raise ValueError(
            f"filtered data must have shape (views-2, {n - 1}, "
            f"{geometry.filter_line_count})"
        )

    _, w_k = _kappa_detector_positions(geometry)
    w = geometry.w
    result = np.zeros((g4.shape[0], n - 1, m), dtype=np.float64)
    for i in range(n - 1):
        curve = w_k[i]
        if np.all(np.diff(curve) > 0.0):
            sample_w = curve
            sample_values = g4[:, i, :]
        elif np.all(np.diff(curve) < 0.0):
            sample_w = curve[::-1]
            sample_values = g4[:, i, ::-1]
        else:
            raise ValueError("kappa detector positions are not monotone in psi")
        for view in range(g4.shape[0]):
            result[view, i] = np.interp(
                w, sample_w, sample_values[view], left=0.0, right=0.0
            )
    return result


def katsevich_preprocess(
    projections: ArrayLike, geometry: HelicalGeometry
) -> NDArray[np.float64]:
    """Run derivative, ray-length, forward-rebin, Hilbert, and back-rebin stages."""
    g1us, g1w = differentiate_projections(projections, geometry)
    g2us, g2w = correct_ray_lengths(g1us, g1w, geometry)
    g3 = forward_rebin(g2us, g2w, geometry)
    g4 = hilbert_filter(g3, geometry)
    return backward_rebin(g4, geometry)
