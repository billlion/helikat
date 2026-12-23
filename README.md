# helikat

A Python reference implementation of Katsevich's helical cone-beam reconstruction
method, based on Henry Tregidgo's MSc work and the published algorithm.

The first translated component is the calculation of the PI-line angular interval
for one point. This is a small, standalone port of the findPI calculation used
by Henry's MATLAB code. It is not yet a complete reconstruction pipeline.

## Attribution

The underlying MATLAB implementation and MSc work were by Henry Tregidgo, under
the supervision of Bill Lionheart at the University of Manchester. The PI-line
calculation was based on Adam Wunderlich's MSc thesis. This Python implementation
is being developed with Henry's permission and should be cited with that work.

## First component

helikat.pi_line.pi_line_interval(x, y, z, radius, pitch) returns the lower and
upper source angles (s_b, s_t) for the PI-line through a point. Coordinates,
radius, and pitch must use the same length unit; returned angles are in radians.
The function uses the same equations as the MATLAB findPI routine.

## Licensing and dependencies

The original Python code in this repository is licensed under BSD-3-Clause.
Third-party packages retain their own licences. In particular, jacobsrays is
Apache-2.0 and can be used as a separate dependency; its licence and notices must
be retained if its source is ever copied or bundled here. TIGRE is BSD-3-Clause.
