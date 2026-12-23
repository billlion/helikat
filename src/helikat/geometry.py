"""Geometry setup for the constant-pitch Katsevich implementation.

The legacy adapter intentionally preserves Henry's MATLAB axis and pixel-spacing
conventions. They should be compared with the scanner metadata before changing
them; in particular, the MATLAB class sets the two detector spacings equal.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan, ceil, cos, pi, sin
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class HelicalGeometry:
    """Constant-pitch helical scan geometry.

    Angles are stored in radians in the phase convention used by Henry's
    dataGeometry class: measured angles converted to radians and shifted by -pi.
    Lengths use one consistent unit.
    """

    source_radius: float
    source_to_detector: float
    pitch_per_turn: float
    sources_per_turn: float
    source_angles: NDArray[np.float64]
    detector_u_count: int
    detector_w_count: int
    detector_u_spacing: float
    detector_w_spacing: float
    detector_width: float
    detector_height: float
    voxel_spacing: float
    u_shift: float = 0.0
    w_shift: float = 0.0
    radius_shift: float = 0.0

    def __post_init__(self) -> None:
        scalar_parameters = (
            self.source_radius,
            self.source_to_detector,
            self.pitch_per_turn,
            self.sources_per_turn,
            self.detector_u_spacing,
            self.detector_w_spacing,
            self.detector_width,
            self.detector_height,
            self.voxel_spacing,
            self.u_shift,
            self.w_shift,
            self.radius_shift,
        )
        if not np.all(np.isfinite(scalar_parameters)):
            raise ValueError("geometry parameters must be finite")
        angles = np.asarray(self.source_angles, dtype=np.float64)
        if angles.ndim != 1 or angles.size < 3:
            raise ValueError("source_angles must be a 1D array with at least 3 views")
        if not np.all(np.isfinite(angles)):
            raise ValueError("source_angles must be finite")
        if np.any(np.diff(angles) <= 0):
            raise ValueError("source_angles must be strictly increasing")
        object.__setattr__(self, "source_angles", angles)

        if self.source_radius - self.radius_shift <= 0:
            raise ValueError("effective source radius must be positive")
        if self.source_to_detector <= 0 or self.pitch_per_turn == 0:
            raise ValueError("source-to-detector distance must be positive and pitch non-zero")
        if self.sources_per_turn <= 0:
            raise ValueError("sources_per_turn must be positive")
        if min(self.detector_u_count, self.detector_w_count) < 2:
            raise ValueError("each detector dimension must contain at least 2 pixels")
        if min(
            self.detector_u_spacing,
            self.detector_w_spacing,
            self.detector_width,
            self.detector_height,
            self.voxel_spacing,
        ) <= 0:
            raise ValueError("detector dimensions and voxel spacing must be positive")

    @classmethod
    def from_legacy(cls, geometry: Any, *, radius_shift: float = 0.0,
                    u_shift: float = 0.0, w_shift: float = 0.0) -> "HelicalGeometry":
        """Build from the MATLAB load_geom structure.

        This reproduces the old field mapping, including delta_w = delta_u.
        It expects angles in degrees and applies the original -pi phase shift.
        """
        return cls(
            source_radius=float(geometry.helicalRadius),
            source_to_detector=float(geometry.SrcToDetector),
            pitch_per_turn=float(geometry.Pitch),
            sources_per_turn=float(geometry.SrcPosTurn),
            source_angles=np.deg2rad(
                np.asarray(geometry.angles, dtype=np.float64).reshape(-1)
            ) - pi,
            detector_u_count=int(geometry.detRows),
            detector_w_count=int(geometry.detCols),
            detector_u_spacing=float(geometry.DetectorPixelSizeY),
            detector_w_spacing=float(geometry.DetectorPixelSizeY),
            detector_width=float(geometry.detWidth),
            detector_height=float(geometry.detHeight),
            voxel_spacing=float(geometry.voxelSize),
            u_shift=u_shift,
            w_shift=w_shift,
            radius_shift=radius_shift,
        )

    @property
    def radius(self) -> float:
        """Effective helix radius after the legacy radius correction."""
        return self.source_radius - self.radius_shift

    @property
    def pitch_per_radian(self) -> float:
        return self.pitch_per_turn / (2.0 * pi)

    @property
    def delta_s(self) -> float:
        return 2.0 * pi / self.sources_per_turn

    @property
    def detector_half_fan_angle(self) -> float:
        return atan(self.detector_width / (2.0 * self.source_to_detector))

    @property
    def roi_radius(self) -> float:
        return self.radius * sin(self.detector_half_fan_angle)

    @property
    def u(self) -> NDArray[np.float64]:
        n = self.detector_u_count
        return (
            np.arange(n, dtype=np.float64) + 0.5 + self.u_shift - n / 2.0
        ) * self.detector_u_spacing

    @property
    def w(self) -> NDArray[np.float64]:
        m = self.detector_w_count
        return (
            np.arange(m, dtype=np.float64) + 0.5 + self.w_shift - m / 2.0
        ) * self.detector_w_spacing

    @property
    def derivative_u(self) -> NDArray[np.float64]:
        return self.u[:-1] + 0.5 * self.detector_u_spacing

    @property
    def filter_line_count(self) -> int:
        """Number of kappa lines, translated from dataGeometry.calcFilterLineNo."""
        height = self.detector_height
        width_step = height / self.detector_w_count
        alpha = atan(height / (2.0 * self.source_to_detector))
        psi = pi / 2.0 + alpha
        a = self.source_to_detector * self.pitch_per_turn / (2.0 * pi * self.radius)
        b = -height / (2.0 * self.source_to_detector)
        tan_psi = np.tan(psi)
        sec2_psi = 1.0 / (cos(psi) ** 2)
        temp = tan_psi - psi * sec2_psi
        temp1 = temp / (tan_psi**2)
        wdiff = a * (1.0 + b * temp1)
        count = int(ceil(2.0 * psi * wdiff / width_step))
        return count + (1 if count % 2 else 2)

    @property
    def kappa_angles(self) -> NDArray[np.float64]:
        alpha = self.detector_half_fan_angle
        return np.linspace(
            -pi / 2.0 - alpha,
            pi / 2.0 + alpha,
            self.filter_line_count,
            dtype=np.float64,
        )

    @property
    def roi_coordinates(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        count = 2 * int(ceil(self.roi_radius / self.voxel_spacing))
        coordinates = (
            np.arange(count, dtype=np.float64) + 0.5 - count / 2.0
        ) * self.voxel_spacing
        return coordinates, coordinates.copy()

    @property
    def source_positions(self) -> NDArray[np.float64]:
        angles = self.uniform_source_angles
        return np.column_stack(
            (
                self.radius * np.cos(angles),
                self.radius * np.sin(angles),
                self.pitch_per_radian * angles,
            )
        )

    @property
    def uniform_source_angles(self) -> NDArray[np.float64]:
        """Uniform angular grid used by the MATLAB correctAngles method."""
        return -pi + self.delta_s * np.arange(
            self.source_angles.size, dtype=np.float64
        )


def regularize_projection_angles(
    projections: ArrayLike,
    measured_angles: ArrayLike,
    target_angles: ArrayLike,
) -> NDArray[np.float64]:
    """Linearly interpolate projections along view angle.

    The first projection axis is interpolated. Angles must be unwrapped and
    strictly increasing. Target values outside the measured interval are held
    at the nearest endpoint, matching Henry's interpolation convention.
    """
    data = np.asarray(projections, dtype=np.float64)
    measured = np.asarray(measured_angles, dtype=np.float64)
    target = np.asarray(target_angles, dtype=np.float64)
    if data.ndim != 3 or data.shape[0] != measured.size:
        raise ValueError("projections must have shape (views, rows, columns)")
    if measured.ndim != 1 or target.ndim != 1:
        raise ValueError("angle arrays must be one-dimensional")
    if measured.size < 2 or np.any(np.diff(measured) <= 0):
        raise ValueError("measured_angles must be strictly increasing")
    if not np.all(np.isfinite(measured)) or not np.all(np.isfinite(target)):
        raise ValueError("angles must be finite")

    right = np.searchsorted(measured, target, side="left")
    right = np.clip(right, 1, measured.size - 1)
    left = right - 1
    fraction = (target - measured[left]) / (measured[right] - measured[left])
    fraction = np.clip(fraction, 0.0, 1.0)
    flat = data.reshape(data.shape[0], -1)
    result = (
        flat[left] * (1.0 - fraction[:, None])
        + flat[right] * fraction[:, None]
    )
    return result.reshape((target.size, *data.shape[1:]))
