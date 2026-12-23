"""Reference PI-line backprojection translated from Henry's MATLAB code.

This is a CPU reference implementation. It keeps the legacy nearest-detector
sampling and PI-endpoint taper so that the mathematical operation is explicit
before introducing a faster backend.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .geometry import HelicalGeometry
from .pi_line import pi_line_interval


def pi_line_intervals_for_slice(
    z: float, geometry: HelicalGeometry
) -> NDArray[np.float64]:
    """Compute the PI-line endpoint pair for every pixel in a horizontal slice."""
    x_coordinates, y_coordinates = geometry.roi_coordinates
    intervals = np.full((x_coordinates.size, y_coordinates.size, 2), np.nan)
    radius = geometry.roi_radius
    for i, x in enumerate(x_coordinates):
        for j, y in enumerate(y_coordinates):
            if x * x + y * y <= radius * radius:
                intervals[i, j] = pi_line_interval(
                    x, y, z, geometry.radius, geometry.pitch_per_turn
                )
    return intervals


def _matlab_round(values: NDArray[np.float64]) -> NDArray[np.int64]:
    """Round halves away from zero, as MATLAB round does."""
    return (np.sign(values) * np.floor(np.abs(values) + 0.5)).astype(np.int64)


def _pi_taper(
    source_angles: NDArray[np.float64],
    s_b: float,
    s_t: float,
    delta_s: float,
) -> NDArray[np.float64]:
    """Translate the six cases for rho in funcBackproject."""
    d_in = (source_angles - s_b) / delta_s
    d_out = (s_t - source_angles) / delta_s
    conditions = (
        (s_b + delta_s < source_angles) & (source_angles <= s_t - delta_s),
        (source_angles <= s_b - delta_s) | (source_angles > s_t + delta_s),
        (s_b < source_angles) & (source_angles <= s_b + delta_s),
        (s_t - delta_s < source_angles) & (source_angles <= s_t),
        (s_b - delta_s < source_angles) & (source_angles <= s_b),
    )
    values = (
        np.ones_like(source_angles),
        np.zeros_like(source_angles),
        0.5 + d_in - 0.5 * d_in**2,
        0.5 + d_out - 0.5 * d_out**2,
        0.5 * (1.0 + d_in) ** 2,
    )
    return np.select(conditions, values, default=0.5 * (1.0 + d_out) ** 2)


def backproject_slice(
    filtered_projections: ArrayLike,
    z: float,
    geometry: HelicalGeometry,
    pi_intervals: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Backproject one horizontal slice using Henry's weighted PI-line formula.

    Parameters
    ----------
    filtered_projections:
        Output of katsevich_preprocess, shaped (views-2, detector-u intervals,
        detector-w).
    z:
        Axial coordinate of the reconstructed slice.
    geometry:
        Constant-pitch geometry used to prepare the filtered projections.
    pi_intervals:
        Optional precomputed array from pi_line_intervals_for_slice, with shape
        (image-x, image-y, 2).

    Returns
    -------
    image:
        Reconstructed slice with shape (image-x, image-y).

    Notes
    -----
    The source-index padding and nearest-neighbour detector sampling match the
    MATLAB implementation. The PI endpoint taper is applied per voxel. This
    operation is not the ordinary unweighted adjoint of a ray transform.
    """
    g5 = np.asarray(filtered_projections, dtype=np.float64)
    expected = (
        geometry.source_angles.size - 2,
        geometry.detector_u_count - 1,
        geometry.detector_w_count,
    )
    if g5.shape != expected:
        raise ValueError(f"filtered_projections must have shape {expected}, got {g5.shape}")
    if not np.isfinite(z):
        raise ValueError("z must be finite")

    x_coordinates, y_coordinates = geometry.roi_coordinates
    expected_pi_shape = (x_coordinates.size, y_coordinates.size, 2)
    if pi_intervals is None:
        pi_data = pi_line_intervals_for_slice(z, geometry)
    else:
        pi_data = np.asarray(pi_intervals, dtype=np.float64)
        if pi_data.shape != expected_pi_shape:
            raise ValueError(f"pi_intervals must have shape {expected_pi_shape}")
    if not np.all(np.isfinite(pi_data[
        (x_coordinates[:, None] ** 2 + y_coordinates[None, :] ** 2)
        <= geometry.roi_radius**2
    ])):
        raise ValueError("PI intervals must be finite throughout the reconstruction ROI")

    source_angles = geometry.uniform_source_angles[1:-1]
    delta_s = geometry.delta_s
    s_range = geometry.uniform_source_angles[0]
    detector_u = geometry.derivative_u
    detector_w = geometry.w
    delta_u = geometry.detector_u_spacing
    delta_w = geometry.detector_w_spacing
    distance = geometry.source_to_detector
    radius = geometry.radius
    cos_s = np.cos(source_angles)
    sin_s = np.sin(source_angles)
    d_z = distance * (z - geometry.pitch_per_radian * source_angles)

    image = np.zeros((x_coordinates.size, y_coordinates.size), dtype=np.float64)
    for i, x in enumerate(x_coordinates):
        for j, y in enumerate(y_coordinates):
            if x * x + y * y > geometry.roi_radius**2:
                continue

            s_b, s_t = pi_data[i, j]
            k_s_b = (s_b - s_range) / delta_s + 1.0
            k_s_t = (s_t - s_range) / delta_s + 1.0

            # MATLAB: floor(k_s_b)-2 : ceil(k_s_t)+2, inclusive and 1-based.
            first = int(np.floor(k_s_b)) - 3
            last_exclusive = int(np.ceil(k_s_t)) + 2
            indices = np.arange(first, last_exclusive, dtype=np.int64)
            if indices.size == 0 or indices[0] < 0 or indices[-1] >= source_angles.size:
                raise ValueError("PI segment plus interpolation padding exceeds available views")

            v_star_inv = 1.0 / (
                radius - x * cos_s[indices] - y * sin_s[indices]
            )
            u_star = (
                distance * (-x * sin_s[indices] + y * cos_s[indices])
                * v_star_inv
            )
            w_star = d_z[indices] * v_star_inv

            u_index = _matlab_round((u_star - detector_u[0]) / delta_u + 1.0) - 1
            w_index = _matlab_round((w_star - detector_w[0]) / delta_w + 1.0) - 1
            u_index = np.clip(u_index, 0, g5.shape[1] - 1)
            w_index = np.clip(w_index, 0, g5.shape[2] - 1)
            samples = g5[indices, u_index, w_index]

            rho = _pi_taper(source_angles[indices], s_b, s_t, delta_s)
            image[i, j] = np.sum(rho * samples * v_star_inv)

    return image
