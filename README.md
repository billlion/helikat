# helikat

A Python reference implementation of Katsevich's helical cone-beam reconstruction
method, based on Henry Tregidgo's MSc work and the published algorithm.

The first port now includes geometry setup and the derivative, length-correction,
forward-rebinning, Hilbert-filtering, and backward-rebinning stages. It does not
yet perform the final voxel backprojection.

## Attribution

The underlying MATLAB implementation and MSc work were by Henry Tregidgo, under
the supervision of Bill Lionheart at the University of Manchester. The PI-line
calculation was based on Adam Wunderlich's MSc thesis. This Python implementation
is being developed with Henry's permission and should be cited with that work.

## Geometry and preprocessing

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

The stages can also be called separately:

- differentiate_projections
- correct_ray_lengths
- forward_rebin
- hilbert_filter
- backward_rebin

The output of katsevich_preprocess has axes (view, detector-u interval,
detector-w). The final Katsevich backprojection is still to be implemented.

## Licensing and dependencies

The original Python code in this repository is licensed under BSD-3-Clause.
Third-party packages retain their own licences. In particular, jacobsrays is
Apache-2.0 and can be used as a separate dependency; its licence and notices must
be retained if its source is ever copied or bundled here. TIGRE is BSD-3-Clause.
