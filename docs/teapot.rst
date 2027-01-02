Algebraic curves and the Utah teapot
====================================

.. image:: teapot.png
   :alt: A white glazed Utah teapot with a loop handle, a raised lid and a curved spout

Download :download:`teapot.py` and run ``python teapot.py`` with Geometer
installed. The script writes ``teapot.png`` using the Python standard
library. For a faster preview, change the last line to
``save_png(render(750, 614))``.

From coefficients to tensors
-----------------------------

A plane curve of degree :math:`d` has a symmetric tensor with :math:`d`
axes of length three. A surface in three dimensions has four entries
along each axis. Contracting every index with a homogeneous point
evaluates the form. Leaving one index free gives its gradient up to a
factor of :math:`d`.

Use ``from_polynomial`` for coefficients indexed by exponents. For example,
the following curve has equation :math:`x^2-yw=0`. Geometer fills in the
missing power of the last coordinate :math:`w` and splits the mixed
coefficient equally between the two permutations::

    import numpy as np
    from geometer import AlgebraicCurve, BezierSurface, Line, Point

    c = np.zeros((3, 2, 1))
    c[2, 0, 0], c[0, 1, 0] = 1, -1
    curve = AlgebraicCurve.from_polynomial(c)
    assert curve.tangent(Point(1, 1)) == Line(2, -1, -1)
    assert Point(-1, 1) in curve.intersect(Line(0, 1, -1))

The constructor accepts the symmetric tensor directly. The
``polynomial`` property recovers the homogeneous coefficients. For a batch,
use ``AlgebraicCurveCollection`` or ``AlgebraicSurfaceCollection`` with leading
batch dimensions. Specify ``degree`` when passing a tensor with multiple
batch axes.

Implicitizing a Bézier patch
----------------------------

The bilinear patch :math:`(u,v,uv)` lies on the quadric :math:`xy-zw=0`::

    net = [[[0, 0, 0], [0, 1, 0]],
           [[1, 0, 0], [1, 1, 1]]]
    patch = BezierSurface(net)
    saddle = patch.implicitize(degree=2)
    assert patch.evaluate(0.5, 1) == Point(0.5, 1, 0.5)
    assert saddle.contains(Point(2, 3, 6))

The last point lies outside the unit parameter square. Implicitization gives
the entire algebraic surface. For rational patches pass weighted control
points :math:`(wx,wy,wz,w)`. A rational plane curve uses the analogous
three coordinates. Without a degree, ``implicitize()`` searches degrees one
through four. Use ``AlgebraicSurfaceCollection.from_bezier(nets, degree=2)``
to convert a batch of control nets at once.

Here ``degree`` is the desired implicit degree. Substituting a patch of
bidegree :math:`(m,n)` into a form of degree :math:`d` gives a polynomial
of bidegree at most :math:`(dm,dn)`. The product of two Bernstein basis
functions has a particularly simple form,

.. math::

   B_i^m B_j^n =
   \frac{\binom{m}{i}\binom{n}{j}}{\binom{m+n}{i+j}} B_{i+j}^{m+n}.

Applying this identity in both parameters gives one column of
:math:`(dm+1)(dn+1)` Bernstein coefficients for each monomial. The
implicit polynomial's coefficients form a null vector of this matrix.
Geometer raises an error if the numerical null space is not one-dimensional.
Poor scaling and high degrees can make this rank test unreliable.
For diagnostics, ``geometer.utils.polynomial.approximate_implicitize``
returns the exponents, a unit coefficient vector and the norm of the
Bernstein residual. This norm does not measure distance to the patch.

Intersections and tangents
--------------------------

Restricting a form to a line gives a homogeneous polynomial in two
variables. Geometer uses the existing quadric intersection for nonsingular
quadrics and NumPy's polynomial roots for the general case. A leading
zero represents a root at infinity in the line's parameter chart. The
result includes complex points and counts repeated points with multiplicity.
If the entire line belongs to the surface, ``intersect`` raises
``IncidenceError``. At a singular point the gradient vanishes and
``tangent`` raises ``LinearDependenceError``.

Two plane curves can also be intersected directly. Geometer uses the
null space of their polynomial multiples to recover the intersections
by eigendecomposition. As with line intersections, nearly coincident
roots can lose numerical precision.

Rendering bounded bicubic patches
----------------------------------

A generic bicubic patch can have implicit degree 18. A dense tensor
would then need :math:`4^{18}` entries. We can keep the patch boundaries
and use just three cubic forms by working in parameter space.

Set :math:`q=(u,v,uv,1)`. For every term :math:`u^i v^j` in a bicubic
coordinate, put :math:`k=\min(i,j)`. The same term is the cubic

.. math::

   q_1^{i-k} q_2^{j-k} q_3^k q_4^{3-\max(i,j)}.

The script stores the three coordinate forms in an
``AlgebraicSurfaceCollection``. For each form :math:`F`, Euler's identity
gives :math:`F(q)=q\cdot\nabla F(q)/3`. Dotting the same gradient with
:math:`(1,0,v,0)` and :math:`(0,1,u,0)` gives the two partial derivatives.
Their cross product across the three coordinates supplies the surface normal.

The ten control nets come from the
`freeglut teapot data <https://github.com/freeglut/freeglut/blob/master/src/fg_teapot_data.h>`_.
The script adjusts the proportions for a taller porcelain pot. To see the
original model, replace ``profiles()`` with ``NETS`` in ``render``.
Rotations and reflections produce 32 patches. The renderer projects
samples onto an orthographic image plane and keeps the nearest sample
at each pixel. The normals determine the glaze highlights. A soft
contact shadow anchors the pot to the table.

.. literalinclude:: teapot.py
   :language: python
