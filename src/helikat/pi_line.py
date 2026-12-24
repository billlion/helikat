"""PI-line interval calculation translated from Henry Tregidgo's MATLAB code.

The implementation follows the equations in the findPI routine used by
funcPiline.m. The Python code is a new implementation, written with Henry's
permission; it does not import or copy code from GPL-licensed reconstruction
packages.
"""

from __future__ import annotations

from math import atan, atan2, cos, hypot, isfinite, pi, sin

from scipy.optimize import brentq


def pi_line_interval(
    x: float,
    y: float,
    z: float,
    radius: float,
    pitch: float,
    *,
    root_tolerance: float = 1e-12,
) -> tuple[float, float]:
    """Return the angular endpoints of the PI-line through (x, y, z).

    Parameters
    ----------
    x, y, z:
        Point coordinates in a common length unit.
    radius:
        Helix radius, in the same length unit as the coordinates.
    pitch:
        Axial advance per full turn, in the same length unit. Either handedness
        is supported by the root bracket.
    root_tolerance:
        Absolute tolerance in radians for the scalar root solve.

    Returns
    -------
    (s_b, s_t):
        Lower and upper source angles, in radians, following Henry's MATLAB
        findPI convention.

    Raises
    ------
    ValueError
        If the pitch or radius is invalid, or if the point is not strictly
        inside the cylinder swept by the helix.
    """
    values = (x, y, z, radius, pitch, root_tolerance)
    if not all(isfinite(value) for value in values):
        raise ValueError("coordinates, geometry, and tolerance must be finite")
    if radius <= 0:
        raise ValueError("radius must be positive")
    if pitch == 0:
        raise ValueError("pitch must be non-zero")
    if root_tolerance <= 0:
        raise ValueError("root_tolerance must be positive")

    radial_distance = hypot(x, y)
    if radial_distance >= radius:
        raise ValueError("the point must lie strictly inside the helix radius")

    h = pitch / (2.0 * pi)
    gamma = atan2(y, x)

    def equation(s_b: float) -> float:
        delta = gamma - s_b
        denominator = radius - radial_distance * cos(delta)
        alpha_x = atan(radial_distance * sin(delta) / denominator)
        return (
            h
            * (
                (pi - 2.0 * alpha_x)
                * (
                    1.0
                    + (radial_distance**2 - radius**2)
                    / (2.0 * radius * denominator)
                )
                + s_b
            )
            - z
        )

    # The voxel lies between the two source heights and the PI interval
    # spans less than one turn. The lower endpoint can be more than pi
    # below z/h near the helix, so allow a full turn for the bracket.
    s0 = z / h - 2.0 * pi
    s1 = z / h
    s_b = brentq(equation, min(s0, s1), max(s0, s1), xtol=root_tolerance)

    delta = gamma - s_b
    denominator = radius - radial_distance * cos(delta)
    alpha_x = atan(radial_distance * sin(delta) / denominator)
    s_t = s_b + pi - 2.0 * alpha_x
    return s_b, s_t
