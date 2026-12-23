# Henry Tregidgo / Adam Wunderlich reference case

These files are the small synthetic flat-detector helical CT case used by
Henry Tregidgo's MATLAB implementation, based on the 3D Shepp-Logan phantom and
code of Adam Wunderlich. They are included for reproducibility with Henry's
permission. Please retain this attribution when redistributing the data.

- projections.mat contains MATLAB variable g, shape (257, 138, 16), with axes
  (view, detector-u, detector-w).
- pi_intervals_z_minus_0p25.mat contains MATLAB variable PI, shape
  (256, 256, 2); the final axis stores the lower and upper PI-line source angles
  in radians for the z = -0.25 slice.

The parameters recorded in the original flat_slice.m example are:
R = 3, D = 6, pitch = 0.274, detector height = 0.5, 16 detector-w pixels,
256 source positions per turn, and a 256 by 256 reconstruction grid over
[-1, 1] x [-1, 1]. The original script uses Q = 2 pre-interpolation.

These data are a synthetic algorithm reference, not measured scanner data.
