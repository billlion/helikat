# helikat

A Python reference implementation of Katsevich's helical cone-beam reconstruction
method, based on Henry Tregidgo's MSc work and the published algorithm.

The first port includes geometry setup, the derivative and rebinning chain, and
a CPU implementation of Henry's weighted PI-line backprojection for one
horizontal slice.

## Attribution

The underlying MATLAB implementation and MSc work were by Henry Tregidgo,
[see disertation] (https://eprints.maths.manchester.ac.uk/2475/1/Dissertation.pdf) under
the supervision of Bill Lionheart at the University of Manchester. The PI-line
calculation was based on Adam Wunderlich's MSc thesis. This Python implementation
is being developed with Henry's permission and should be cited with that work.

## Geometry and reconstruction

Projection arrays use axes (view, detector-u, detector-w). Construct a
HelicalGeometry directly, or use HelicalGeometry.from_legacy for the structure
produced by Henry's MATLAB load_geom routine. The legacy adapter preserves its
axis mapping and its assumption that the two detector pixel spacings are equal.
Angles from the legacy loader are in degrees; the adapter converts them to
radians and applies the original -pi phase shift.

If measured view angles are not uniformly spaced, use
regularize_projection_angles before katsevich_preprocess. The pipeline assumes
the constant-pitch helix and uniform angular step used by the MATLAB derivative
formula. Measured departures from a constant-pitch trajectory are not modelled
yet.

The reconstruction pipeline is:

1. katsevich_preprocess: derivative, ray-length correction, forward rebinning,
   windowed Hilbert filtering, and backward rebinning.
2. pi_line_intervals_for_slice: PI-line endpoint angles for the image grid.
3. backproject_slice: nearest-detector sampling with the legacy PI endpoint taper.

The backprojection is currently a direct CPU reference implementation. It
preserves the legacy nearest-neighbour detector sampling. A jacobsrays backend
is not wired in yet: its ordinary adjoint uses ray/voxel path lengths, while
this formula has a voxel-dependent PI interval and Katsevich weight. We should
first compare the reference output with Henry's MATLAB reconstruction, then
decide what custom acceleration interface is appropriate.

## Licensing and dependencies

The original Python code in this repository is licensed under BSD-3-Clause.
Third-party packages retain their own licences. In particular, jacobsrays is
Apache-2.0 and can be used as a separate dependency; its licence and notices must
be retained if its source is ever copied or bundled here. TIGRE is BSD-3-Clause.


## Original 2013 flat-slice reference

The separate `helikat.henry2013` module follows the sampling and derivative
conventions in Henry's original `flat_slice.m`. It includes forward and
backward height rebinning, the windowed Hilbert filter, optional detector
pre-interpolation, and weighted PI-line backprojection. The optional MATLAB
low-pass filter is disabled. The later preprocessing path remains available.

From a checkout, install and run the bundled synthetic case with

```bash
python -m pip install -e .
python examples/reconstruct_henry_2013.py --output henry_2013_slice.npy
python examples/reconstruct_henry_2013.py --matlab-scale --output henry_2013_matlab_scale.npy
python -m unittest discover -s tests -v
```

The default output is the raw weighted sum. `--matlab-scale` applies the
original script's `delta_s / (2*pi)` factor. The choice of a common
normalization across implementations remains open. Arrays are stored in
(x, y) order, matching the MATLAB reconstruction array before its display
transpose.

The 2013 path uses piecewise-linear interpolation on a fixed diagonal of
each detector cell, from high-u/low-w to low-u/high-w. This choice reproduces
the reported difference between the earlier SciPy triangulation and the
2013 MATLAB reference. Re-run the comparison to verify the full image.


## Comparing against MATLAB

The comparison tools use a locally supplied copy of Henry's original
`flat_slice.m`. They generate an instrumented MATLAB script locally, leaving
the original untouched. The generated script contains portions of the source,
so keep it local unless redistribution is permitted.

After installing the package with `python -m pip install -e .`, generate the
reference script using the original file's path. The paths below are examples.

```bash
python tools/export_henry_2013_reference.py \
  --matlab-source /path/to/flat_slice.m \
  --script /tmp/helikat_reference_run.m \
  --output /tmp/helikat_reference.mat
matlab -batch "run('/tmp/helikat_reference_run.m')"
python tools/compare_henry_2013.py /tmp/helikat_reference.mat
```

The exporter loads the bundled projections and PI intervals, saves g1 through
g5, and saves the original MATLAB-scaled image F. Use `--stages-only` with
both Python commands to omit image reconstruction. Existing output files are
never overwritten. For separate data, pass `--data-dir` to both tools.

The comparison reports shape and finite-value failures, maximum absolute
error and relative L2 error for each stage. It exits with status 1 if any
comparison fails. The default elementwise tolerances are `--rtol 1e-8` and
`--atol 1e-10`. The final image comparison uses the original MATLAB angular
scale. The detector interpolation uses a fixed cell diagonal so the result
does not depend on a scattered triangulator's choice. Verify against the
MATLAB reference for each case.

Run the Python tests with `python -m unittest discover -s tests -v`.


## Checking the PI-line solver

The MATLAB image comparison above uses the stored PI intervals. To check the
Python solver independently, run

```bash
python tools/compare_henry_2013_pi.py
python tools/compare_henry_2013_pi.py --reconstruct
python tools/compare_henry_2013_pi.py --reference /tmp/helikat_reference.mat
```

The first command reports endpoint differences in radians and source steps.
It also computes the transverse distance between each voxel and the chord
joining the two helix points at the voxel's z coordinate. The computed
intervals must satisfy `--chord-tol` (default 1e-9 in geometry length units).
The stored endpoints are approximate, so their differences are reported
without requiring equality.

The reconstruction options compare slices made with computed and stored PI
intervals. `--reference` also compares with the exported MATLAB image F.
That image uses the stored intervals, so a small difference is expected.


## PI-line invariance tests

Run `python -m unittest discover -s tests -p 'test_pi_invariances.py' -v`
for analytic centre, chord geometry, screw motion, pitch translation,
reflection, unit scaling and invalid-input checks. The near-boundary cases
exercise radii up to 0.999 times the helix radius. These tests need no MATLAB
files.


## Finite-helix acquisition coverage

`check_acquisition_coverage` checks a list of reconstruction points against
the recorded angular range and the detector's pixel-centre limits.

```python
import numpy as np
from helikat import check_acquisition_coverage

# geometry is a HelicalGeometry using the scan's unwrapped source angles.
points = np.array([[0, 0, -0.25], [0.5, 0, 0], [0, 0.5, 0.25]])
coverage = check_acquisition_coverage(points, geometry, view_padding=3)
print(coverage.summary())
print(coverage.covered)
```

The check assumes the ideal trajectory `(R*cos(s), R*sin(s), z0+h*s)`.
Set `source_z_offset=z0` if needed. The padding counts extra acquired views
beyond the samples bracketing each PI interval. The detector bounds are
extrema of the direct voxel rays over the continuous PI arc, in detector
length units. A positive `detector_tolerance` permits that much additional
distance beyond pixel centres.

The result applies to the supplied points. It reports source spacing
irregularity separately; `covered` does not enforce uniform spacing. It does
not certify the raw data footprint of the Hilbert filter, detector coverage
of padded views, transverse object support, or measured deviations in source
height or radius. Check these separately before treating a scan as complete.
The pointwise reference implementation is intended for geometry diagnostics.
