"""Load the bundled synthetic Henry Tregidgo / Adam Wunderlich reference case.

Run with:

    python examples/henry_2013_case.py

This only loads and describes the original MATLAB fixture. The 2013
reconstruction path is being ported separately from the later 2016 variant.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.io import loadmat


@dataclass(frozen=True)
class Henry2013ReferenceCase:
    projections: NDArray[np.float64]
    pi_intervals: NDArray[np.float64]
    z: float = -0.25
    radius: float = 3.0
    source_to_detector: float = 6.0
    pitch: float = 0.274
    detector_w_count: int = 16
    detector_height: float = 0.5
    sources_per_turn: int = 256
    image_size: int = 256
    roi: tuple[float, float] = (-1.0, 1.0)
    interpolation_factor: int = 2

    @property
    def delta_s(self) -> float:
        return 2.0 * np.pi / self.sources_per_turn

    @property
    def detector_spacing(self) -> float:
        return self.detector_height / self.detector_w_count

    @property
    def pitch_per_radian(self) -> float:
        return self.pitch / (2.0 * np.pi)


def load_case(data_directory: str | Path | None = None) -> Henry2013ReferenceCase:
    """Load g and PI from the bundled MATLAB files without changing axis order."""
    if data_directory is None:
        data_directory = (
            Path(__file__).resolve().parents[1] / "data" / "henry_2013"
        )
    directory = Path(data_directory)
    projection_path = directory / "projections.mat"
    pi_path = directory / "pi_intervals_z_minus_0p25.mat"

    projections = np.asarray(
        loadmat(projection_path, variable_names=["g"])["g"], dtype=np.float64
    )
    pi_intervals = np.asarray(
        loadmat(pi_path, variable_names=["PI"])["PI"], dtype=np.float64
    )
    if projections.shape != (257, 138, 16):
        raise ValueError(
            f"expected projections with shape (257, 138, 16), got {projections.shape}"
        )
    if pi_intervals.shape != (256, 256, 2):
        raise ValueError(
            f"expected PI intervals with shape (256, 256, 2), got {pi_intervals.shape}"
        )
    if not np.isfinite(projections).all() or not np.isfinite(pi_intervals).all():
        raise ValueError("reference case contains non-finite values")
    return Henry2013ReferenceCase(projections, pi_intervals)


if __name__ == "__main__":
    case = load_case()
    print(f"projections: {case.projections.shape}")
    print(f"PI intervals: {case.pi_intervals.shape}")
    print(f"slice z: {case.z:g}")
    print(f"delta s: {case.delta_s:.12g}")
