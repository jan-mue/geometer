from __future__ import annotations

import math
from abc import ABC
from itertools import combinations
from typing import TYPE_CHECKING, ClassVar, Self, cast, overload

import numpy as np
import numpy.typing as npt
from numpy.lib.scimath import sqrt as csqrt
from typing_extensions import override

from geometer.base import (
    EQ_TOL_ABS,
    EQ_TOL_REL,
    BoundTensor,
    ProjectiveTensor,
    Tensor,
    TensorCollection,
    TensorDiagram,
    TensorT,
)
from geometer.exceptions import IncidenceError, LinearDependenceError, NotReducible
from geometer.point import (
    I,
    J,
    Line,
    LineCollection,
    LineTensor,
    Plane,
    PlaneCollection,
    PlaneTensor,
    Point,
    PointCollection,
    PointTensor,
    SubspaceTensor,
    infty_plane,
    join,
)
from geometer.transformation import rotation, translation
from geometer.utils import adjugate, det, hat_matrix, inv, is_multiple, matmul, matvec, outer, roots
from geometer.utils.polynomial import (
    coefficients_to_tensor,
    homogeneous_control,
    implicitize,
    intersect_curves,
    polynomial_to_tensor,
    tensor_to_polynomial,
)

if TYPE_CHECKING:
    from typing_extensions import Unpack

    from geometer.utils.typing import NDArrayParameters, QuadricParameters, TensorIndex, TensorParameters


class _AlgebraicTensor(ProjectiveTensor, ABC):
    _coordinates: ClassVar[int]

    def __init__(
        self, array: Tensor | npt.ArrayLike, degree: int | None = None, **kwargs: Unpack[NDArrayParameters]
    ) -> None:
        if isinstance(array, Tensor):
            if degree is None:
                degree = array.rank - array.free_indices
            array = array.array
        if degree is None:
            degree = np.ndim(array) - int(isinstance(self, TensorCollection))
        if degree < 1:
            raise ValueError("Expected a positive degree.")
        super().__init__(array, tensor_rank=degree, covariant=False, **kwargs)
        if self.shape[-degree:] != (self._coordinates,) * degree:
            raise ValueError(f"Expected {degree} axes of length {self._coordinates}.")
        if any(not np.allclose(self.array, self.array.swapaxes(-i, -i - 1)) for i in range(1, degree)):
            raise ValueError("Expected a symmetric tensor.")

    @property
    def degree(self) -> int:
        """The degree of the defining homogeneous form."""
        return self.rank - self.free_indices

    @classmethod
    def from_polynomial(cls, coefficients: npt.ArrayLike, degree: int | None = None) -> Self:
        """Build from ascending power coefficients, homogenizing in the last variable.

        Supply three power axes for curves or four for surfaces. Leading axes
        index collections. Pass degree to homogenize to a higher common order.
        """
        a = polynomial_to_tensor(coefficients, cls._coordinates, degree)
        return cls(a, degree=a.ndim - (np.ndim(coefficients) - cls._coordinates), copy=False)

    @property
    def polynomial(self) -> np.ndarray:
        """The homogeneous coefficients, indexed by exponents in coordinate order."""
        return tensor_to_polynomial(self.array, self.degree)

    @classmethod
    def from_bezier(cls, control_points: npt.ArrayLike, degree: int) -> Self:
        """Implicitize a Bézier curve or patch of known implicit degree.

        Supply (..., m, 2) or (..., m, n, 3) Cartesian control points, or
        homogeneous coordinates with one extra component for rational data.
        The result extends beyond the parameter domain. Requires a unique
        numerical null vector. Dense tensors are intended for low degrees.
        """
        p = homogeneous_control(control_points, cls._coordinates)
        powers, kernel = implicitize(p, degree)
        if kernel.shape[-1] != 1:
            raise ValueError("No unique implicit polynomial at this degree.")
        return cls(coefficients_to_tensor(powers, kernel[..., 0]), degree=degree, copy=False)

    def gradient(self, at: PointTensor) -> np.ndarray:
        """Evaluate the homogeneous gradient by contracting all but one index."""
        if at.dim != self.dim:
            raise ValueError("Point and polynomial dimensions do not match.")
        if self.degree == 1:
            return np.broadcast_to(self.array, np.broadcast_shapes(self.shape, at.shape))
        diagram = TensorDiagram(*[(at.copy(), self) for _ in range(self.degree - 1)])
        return self.degree * diagram.calculate().array

    def _tangent(self, at: PointTensor) -> np.ndarray:
        gradient = self.gradient(at)
        scale = np.max(np.abs(self.array), axis=tuple(range(-self.degree, 0)))
        scale = scale * np.max(np.abs(at.array), axis=-1) ** (self.degree - 1)
        singular = np.max(np.abs(gradient), axis=-1) <= EQ_TOL_ABS * scale
        if np.any(singular):
            raise LinearDependenceError("No unique tangent at a singular point.", singular)
        return gradient

    def evaluate(self, at: PointTensor) -> np.ndarray:
        """Evaluate the defining polynomial at homogeneous points."""
        return np.sum(self.gradient(at) * at.array, axis=-1) / self.degree

    def contains(self, pt: PointTensor, tol: float = EQ_TOL_ABS) -> npt.NDArray[np.bool_]:
        """Test incidence up to absolute tolerance."""
        return np.asarray(np.isclose(self.evaluate(pt), 0, atol=tol))

    def _restriction(self, line: LineTensor) -> tuple[np.ndarray, np.ndarray]:
        if line.dim != self.dim:
            raise ValueError("Line and polynomial dimensions do not match.")
        basis = line.basis_matrix
        # Pull back each tensor index to the two-dimensional span of the line.
        change = Tensor(basis, tensor_rank=2, covariant=[1], copy=False)
        diagram = TensorDiagram(*[(change.copy(), self) for _ in range(self.degree)])
        a = diagram.calculate().array
        coefficients = tensor_to_polynomial(a, self.degree)
        return basis, np.diagonal(coefficients[..., ::-1, :], axis1=-2, axis2=-1)

    def intersect(self, other: LineTensor) -> list[Point | PointCollection]:
        """Intersect with a line, returning degree points counted with multiplicity."""
        basis, coefficients = self._restriction(other)

        scale = np.max(np.abs(self.array), axis=tuple(range(-self.degree, 0)))
        tol = np.finfo(coefficients.dtype).eps * self.degree * 32
        if np.any(np.max(np.abs(coefficients), axis=-1) <= tol * scale):
            raise IncidenceError("The entire line lies on the hypersurface.")
        if self.degree == 2:
            quadric = QuadricCollection.from_array(self.array / scale[..., None, None])
            if not np.any(quadric.is_degenerate):
                hits = cast(list[Point | PointCollection], quadric.intersect(other))
                return hits if len(hits) == 2 else [hits[0], hits[0].copy()]

        def solve(c: np.ndarray) -> np.ndarray:
            nonzero = np.flatnonzero(np.abs(c) > tol * np.max(np.abs(c)))
            # Leading zeros are projective roots [1:0].
            k = nonzero[0]
            points = np.ones((self.degree, 2), dtype=complex)
            points[:k, 1] = 0
            points[k:, 0] = np.roots(c[k:])
            return points / np.max(np.abs(points), axis=-1, keepdims=True)

        parameters = np.apply_along_axis(solve, -1, coefficients)
        points = np.real_if_close(parameters @ basis)
        return [PointCollection.from_array(p) for p in np.moveaxis(points, -2, 0)]


class AlgebraicCurveTensor(_AlgebraicTensor):
    """A symmetric form on the projective plane, optionally batched."""

    _coordinates = 3

    @override
    def intersect(self, other: LineTensor | AlgebraicCurveTensor) -> list[Point | PointCollection]:
        """Intersect with a line or another curve, counting multiplicity."""
        if isinstance(other, LineTensor):
            return super().intersect(other)
        if other.degree == 1:
            return super().intersect(LineCollection.from_array(other.array))
        if self.degree == 1:
            return other.intersect(LineCollection.from_array(self.array))
        points = intersect_curves(self.polynomial, other.polynomial)
        return [PointCollection.from_array(p) for p in np.moveaxis(points, -2, 0)]

    def tangent(self, at: PointTensor) -> LineTensor:
        """Return the tangent line at a regular point."""
        return LineCollection.from_array(self._tangent(at))

    def is_tangent(self, line: LineTensor) -> npt.NDArray[np.bool_]:
        """Test for a multiple projective intersection using the binary discriminant."""
        _, c = self._restriction(line)
        if self.degree == 1:
            return np.all(np.isclose(c, 0), axis=-1)
        # The two partial derivatives have a common root iff their Sylvester matrix is singular.
        n = self.degree - 1
        dx = c[..., :-1] * np.arange(self.degree, 0, -1)
        dy = c[..., 1:] * np.arange(1, self.degree + 1)
        matrix = np.zeros((*c.shape[:-1], 2 * n, 2 * n), dtype=c.dtype)
        for i in range(n):
            matrix[..., i, i : i + n + 1] = dx
            matrix[..., i + n, i : i + n + 1] = dy
        return np.asarray(np.linalg.matrix_rank(matrix) < 2 * n)


class AlgebraicCurve(AlgebraicCurveTensor, BoundTensor):
    """A plane curve given by a symmetric tensor of shape (3,) * degree."""


class _AlgebraicCollection(TensorCollection[TensorT]):
    @overload
    def __getitem__(self, index: int | np.int_) -> TensorT: ...

    @overload
    def __getitem__(self, index: TensorIndex) -> Tensor | np.generic: ...

    @override
    def __getitem__(self, index: TensorIndex) -> Tensor | np.generic:
        result = Tensor.__getitem__(self, index)
        if isinstance(result, Tensor) and result.tensor_shape == self.tensor_shape:
            return self.from_tensor(result)
        return result


class AlgebraicCurveCollection(AlgebraicCurveTensor, _AlgebraicCollection[AlgebraicCurve]):
    """Plane curves of equal degree. Specify degree for multiple batch axes."""

    _element_class = AlgebraicCurve


class AlgebraicSurfaceTensor(_AlgebraicTensor):
    """A symmetric form on projective three-space, optionally batched."""

    _coordinates = 4

    def tangent(self, at: PointTensor) -> PlaneTensor:
        """Return the tangent plane at a regular point."""
        return PlaneCollection.from_array(self._tangent(at))


class AlgebraicSurface(AlgebraicSurfaceTensor, BoundTensor):
    """A surface given by a symmetric tensor of shape (4,) * degree."""


class AlgebraicSurfaceCollection(AlgebraicSurfaceTensor, _AlgebraicCollection[AlgebraicSurface]):
    """Surfaces of equal degree. Specify degree for multiple batch axes."""

    _element_class = AlgebraicSurface


class BezierSurface(Tensor):
    """A tensor-product Bézier patch with Cartesian or weighted homogeneous control points.

    Supply a rectangular grid of (x, y, z) or (wx, wy, wz, w) coordinates.
    The two grid axes are free so a transformation acts on every control
    point without normalizing away its weight.
    """

    def __init__(self, control_points: npt.ArrayLike) -> None:
        p = homogeneous_control(control_points, 4)
        if p.ndim != 3:
            raise ValueError("Expected one rectangular grid of control points.")
        super().__init__(p, tensor_rank=1)

    @property
    def control_points(self) -> np.ndarray:
        """The homogeneous control net, including weights."""
        return self.array

    def evaluate(self, u: npt.ArrayLike, v: npt.ArrayLike) -> Point | PointCollection:
        """Evaluate at broadcast parameter pairs in the closed unit square."""

        def basis(t: np.ndarray, degree: int) -> np.ndarray:
            return np.stack([math.comb(degree, i) * t**i * (1 - t) ** (degree - i) for i in range(degree + 1)], axis=-1)

        a, b = np.broadcast_arrays(u, v)
        if not np.all((a >= 0) & (a <= 1) & (b >= 0) & (b <= 1)):
            raise ValueError("Parameters must lie in the unit square.")
        points = np.einsum("...i,...j,ijk->...k", basis(a, self.shape[0] - 1), basis(b, self.shape[1] - 1), self.array)
        return PointCollection.from_array(points)

    def implicitize(self, degree: int | None = None) -> AlgebraicSurface:
        """Find the supporting surface, searching degrees one through four by default."""
        if degree is not None:
            return AlgebraicSurface.from_bezier(self.array, degree)
        for order in range(1, 5):
            powers, kernel = implicitize(self.array, order)
            if kernel.shape[-1] == 1:
                return AlgebraicSurface(coefficients_to_tensor(powers, kernel[..., 0]), copy=False)
            if kernel.shape[-1] > 1:
                break
        raise ValueError("No unique implicit polynomial of degree at most four.")


class QuadricTensor(ProjectiveTensor, ABC):
    r"""Represents a quadric, i.e. the zero set of a polynomial of degree 2, in any dimension.

    The quadric is defined by a symmetric matrix of size :math:`n+1` where :math:`n` is the dimension of the projective
    space. If :math:`A \in \mathbb{R}^{(n+1) \times (n+1)}`, the quadric contains all points
    :math:`x \in \mathbb{R}^{n+1}` such that :math:`x^T A x = 0`.

    Args:
        matrix: A two-dimensional array defining the (n+1)x(n+1) symmetric matrix of the quadric.
        is_dual: If true, the quadric represents a dual quadric, i.e. all hyperplanes tangent to the non-dual quadric.
        normalize_matrix: If true, normalize matrix using the (n+1)-th root of the absolute value of
            its pseudo-determinant.
        **kwargs: Additional keyword arguments for the constructor of the numpy array as defined in `numpy.array`.

    Attributes:
        is_dual (bool): True if the quadric is a dual quadric
            i.e. contains all hyperplanes tangent to the non-dual quadric.

    """

    def __init__(
        self,
        matrix: Tensor | npt.ArrayLike,
        is_dual: bool = False,
        normalize_matrix: bool = False,
        **kwargs: Unpack[TensorParameters],
    ) -> None:
        self.is_dual = is_dual

        if normalize_matrix is True:
            matrix = matrix.array if isinstance(matrix, Tensor) else np.asarray(matrix)
            w = np.abs(np.linalg.eigvalsh(matrix))
            pseudo_det = np.prod(np.where(w > EQ_TOL_ABS, w, 1), axis=-1, keepdims=True)
            matrix = matrix / (pseudo_det ** (1 / matrix.shape[-1]))
            kwargs["copy"] = False

        if not is_dual:
            kwargs.setdefault("covariant", False)
        super().__init__(matrix, tensor_rank=2, **kwargs)

    @override
    def __add__(self, other: Tensor | npt.ArrayLike) -> Tensor:
        if not isinstance(other, PointTensor):
            return super().__add__(other)

        return translation(other).apply(self)

    @override
    def __sub__(self, other: Tensor | npt.ArrayLike) -> Tensor:
        if not isinstance(other, PointTensor):
            return super().__add__(other)

        return translation(-other).apply(self)

    @classmethod
    def from_planes(cls, e: PlaneTensor, f: PlaneTensor) -> QuadricTensor:
        """Construct a degenerate quadric from two hyperplanes.

        Args:
            e, f: The two planes the quadric consists of.

        Returns:
            The resulting quadric.

        """
        m = outer(e.array, f.array)
        m += m.T  # type: ignore[arg-type]
        return cls(m, normalize_matrix=True)

    def tangent(self, at: PointTensor) -> PlaneTensor:
        """Returns the hyperplane defining the tangent space at a given point.

        Args:
            at: A point on the quadric at which the tangent plane is calculated.

        Returns:
            The tangent plane at the given point.

        """
        return PlaneCollection.from_array(matvec(self.array, at.array))

    def is_tangent(self, plane: SubspaceTensor) -> npt.NDArray[np.bool_]:
        """Tests if a given hyperplane is tangent to the quadric.

        Args:
            plane: The hyperplane to test.

        Returns:
            True if the given hyperplane is tangent to the quadric.

        """
        return self.dual.contains(plane)

    def contains(self, other: PointTensor | SubspaceTensor, tol: float = EQ_TOL_ABS) -> npt.NDArray[np.bool_]:
        """Tests if a given point lies on the quadric.

        Args:
            other: The point or hyperplane to test.
            tol: The accepted tolerance.

        Returns:
            True if the quadric contains the point.

        """
        if self.is_dual:
            d = TensorDiagram((self, other), (self, other.copy()))
        else:
            d = TensorDiagram((other, self), (other.copy(), self))
        return np.isclose(d.calculate().array, 0, atol=tol)

    @property
    def is_degenerate(self) -> npt.NDArray[np.bool_]:
        """True if the quadric is degenerate."""
        result: npt.NDArray[np.bool_] = np.isclose(det(self.array), 0, atol=EQ_TOL_ABS)
        return result

    @property
    def components(self) -> list[Point | PointCollection] | list[Line | LineCollection] | list[Plane | PlaneCollection]:
        """The components of a degenerate quadric."""
        # Algorithm adapted from Perspectives on Projective Geometry, Section 11.1
        n = self.shape[-1]
        indices = tuple(np.indices(self.shape[:-2]))

        p: npt.NDArray[np.number]
        if n == 3:
            b = adjugate(self.array)
            i = np.argmax(np.abs(np.diagonal(b, axis1=-2, axis2=-1)), axis=-1)
            beta = csqrt(-b[(*indices, i, i)])
            p = -b[(*indices, slice(None), i)] / np.where(beta != 0, beta, -1)[..., None]

        else:
            ind = np.indices((n, n))
            ind = np.stack(
                [np.delete(np.delete(ind, i, axis=1), i, axis=2) for i in combinations(range(n), n - 2)], axis=1
            )
            minors = det(self.array[..., ind[0], ind[1]])
            p = csqrt(-minors)

        # use the skew symmetric matrix m to get a matrix of rank 1 defining the same quadric
        m = hat_matrix(p)
        t = self.array + m

        # components are in the non-zero rows and columns (up to scalar multiple)
        max_idx = np.unravel_index(np.abs(t).reshape((*t.shape[:-2], -1)).argmax(axis=-1), t.shape[-2:])
        p, q = t[indices + max_idx[:1]], t[(*indices, slice(None), max_idx[1])]

        if self.dim > 2 and not np.all(is_multiple(outer(q, p), t, rtol=EQ_TOL_REL, atol=EQ_TOL_ABS, axis=(-2, -1))):
            raise NotReducible("Quadric has no decomposition in 2 components.")

        # TODO: make order of components reproducible

        p, q = np.real_if_close(p), np.real_if_close(q)

        if self.is_dual:
            return [PointCollection.from_array(p), PointCollection.from_array(q)]
        elif n == 3:
            return [LineCollection.from_array(p), LineCollection.from_array(q)]
        return [PlaneCollection.from_array(p), PlaneCollection.from_array(q)]

    @overload
    def intersect(self, other: LineCollection) -> list[PointCollection] | list[LineCollection]: ...

    @overload
    def intersect(self, other: LineTensor) -> list[Point | PointCollection] | list[Line | LineCollection]: ...

    def intersect(self, other: LineTensor) -> list[Point | PointCollection] | list[Line | LineCollection]:  # type: ignore[misc]
        """Calculates points of intersection of a line with the quadric.

        This method also returns complex points of intersection, even if the quadric and the line do not intersect in
        any real points.

        Args:
            other: The line to intersect this quadric with.

        Returns:
            The points of intersection.

        References:
          - J. Richter-Gebert: Perspectives on Projective Geometry, Section 11.3

        """
        reducible: bool | np.bool_ = np.all(self.is_degenerate)
        if reducible:
            try:
                e, f = self.components
            except NotReducible:
                reducible = False

        if not reducible:
            if self.dim > 2:
                arr = other.array.reshape((*other.shape[: -other.tensor_shape[1]], -1, self.dim + 1))

                if isinstance(other, Line):
                    i = arr.nonzero()[0][0]
                    m = Plane(arr[i], copy=None).basis_matrix
                else:
                    i = np.any(arr, axis=-1).argmax(-1)
                    m = PlaneCollection(arr[(*tuple(np.indices(i.shape)), i)], copy=None).basis_matrix
                line = other._matrix_transform(m)
                projected_quadric = QuadricCollection.from_array(matmul(matmul(m, self.array), m, transpose_b=True))
                return [
                    PointCollection.from_array(np.squeeze(matmul(np.expand_dims(point.array, -2), m), -2))
                    for point in projected_quadric.intersect(line)
                ]
            else:
                m = hat_matrix(other.array)
                b = matmul(matmul(m, self.array, transpose_a=True), m)
                p, q = QuadricCollection.from_array(b, is_dual=not self.is_dual).components  # type: ignore[call-arg]
        else:
            if self.is_dual:
                p, q = cast(PointTensor, e).join(other), cast(PointTensor, f).join(other)  # type: ignore[assignment]
            else:
                p = cast(LineTensor | PlaneTensor, e).meet(other)  # type: ignore[assignment]
                q = cast(LineTensor | PlaneTensor, f).meet(other)  # type: ignore[assignment]

        if p.free_indices == 0 and p == q:
            return [p]  # type: ignore[return-value]

        return [p, q]  # type: ignore[return-value]

    @property
    def dual(self) -> QuadricTensor:
        """The dual quadric."""
        return type(self)(inv(self.array), is_dual=not self.is_dual, copy=None)


class Quadric(QuadricTensor, BoundTensor):
    pass


class QuadricCollection(QuadricTensor, TensorCollection[Quadric]):
    _element_class = Quadric


class Conic(Quadric):
    """A two-dimensional conic."""

    @classmethod
    def from_points(cls, a: Point, b: Point, c: Point, d: Point, e: Point) -> Conic:
        """Construct a conic through five points.

        Args:
            a, b, c, d, e: The points lying on the conic.

        Returns:
            The resulting conic.

        """
        a, b, c, d, e = (
            a.normalized_array,  # type: ignore[assignment]
            b.normalized_array,  # type: ignore[assignment]
            c.normalized_array,  # type: ignore[assignment]
            d.normalized_array,  # type: ignore[assignment]
            e.normalized_array,  # type: ignore[assignment]
        )
        ace = det([a, c, e])
        bde = det([b, d, e])
        ade = det([a, d, e])
        bce = det([b, c, e])
        m = ace * bde * outer(np.cross(a, d), np.cross(b, c)) - ade * bce * outer(np.cross(a, c), np.cross(b, d))
        return Conic(np.real_if_close(m + m.T), normalize_matrix=True)

    @classmethod
    def from_lines(cls, g: Line, h: Line) -> Conic:
        """Construct a degenerate conic from two lines.

        Args:
            g, h: The two lines the conic consists of.

        Returns:
            The resulting conic.

        """
        m = outer(g.array, h.array)
        m += m.T  # type: ignore[arg-type]
        return Conic(m, normalize_matrix=True)

    @classmethod
    def from_tangent(cls, tangent: Line, a: Point, b: Point, c: Point, d: Point) -> Conic:
        """Construct a conic through four points and tangent to a line.

        Args:
            tangent: The line tangent to the conic.
            a, b, c, d: The points lying on the conic.

        Returns:
            The resulting conic.

        Raises:
            IncidenceError: If one of the points lies on the tangent.

        """
        if any(tangent.contains(p) for p in [a, b, c, d]):
            raise IncidenceError("The supplied points cannot lie on the supplied tangent!")

        a1, a2 = Line(a, c).meet(tangent).normalized_array, Line(b, d).meet(tangent).normalized_array
        b1, b2 = Line(a, b).meet(tangent).normalized_array, Line(c, d).meet(tangent).normalized_array

        o = tangent.general_point.array

        a2b1 = det([o, a2, b1])
        a2b2 = det([o, a2, b2])
        a1b1 = det([o, a1, b1])
        a1b2 = det([o, a1, b2])

        c1 = csqrt(a2b1 * a2b2)
        c2 = csqrt(a1b1 * a1b2)

        x = Point(c1 * a1 + c2 * a2, copy=None)
        y = Point(c1 * a1 - c2 * a2, copy=None)

        conic = cls.from_points(a, b, c, d, x)
        if np.all(np.isreal(conic.array)):
            return conic
        return cls.from_points(a, b, c, d, y)

    @classmethod
    def from_foci(cls, f1: Point, f2: Point, bound: Point) -> Conic:
        """Construct a conic with the given focal points that passes through the boundary point.

        Args:
            f1, f2: The two focal points.
            bound: A boundary point that lies on the conic.

        Returns:
            The resulting conic.

        """
        t1 = join(f1, I, _normalize_result=False)
        t2 = join(f1, J, _normalize_result=False)
        t3 = join(f2, I, _normalize_result=False)
        t4 = join(f2, J, _normalize_result=False)
        p1, p2 = Point(t1.array, copy=None), Point(t2.array, copy=None)
        p3, p4 = Point(t3.array, copy=None), Point(t4.array, copy=None)
        c = cls.from_tangent(Line(bound.array, copy=None), p1, p2, p3, p4)
        c_inv = np.linalg.inv(c.array)
        return cls(c_inv, copy=None)

    @classmethod
    def from_crossratio(cls, cr: float, a: Point, b: Point, c: Point, d: Point) -> Conic:
        """Construct a conic from a cross ratio and four other points.

        This method relies on the fact that a point lies on a conic with five other points, if and only of the
        cross ratio seen from this point is the same as the cross ratio of four of the other points seen from the fifth
        point.

        Args:
            cr: The crossratio of the other points that defines the conic.
            a, b, c, d: The points lying on the conic.

        Returns:
            The resulting conic.

        References:
          - J. Richter-Gebert: Perspectives on Projective Geometry, Section 10.2

        """
        ac = adjugate([np.ones(3), a.array, c.array])[:, 0]
        bd = adjugate([np.ones(3), b.array, d.array])[:, 0]
        ad = adjugate([np.ones(3), a.array, d.array])[:, 0]
        bc = adjugate([np.ones(3), b.array, c.array])[:, 0]

        matrix = outer(ac, bd) - cr * outer(ad, bc)
        matrix += matrix.T

        return cls(matrix, normalize_matrix=True)

    @overload
    def intersect(self, other: LineCollection) -> list[PointCollection]: ...

    @overload
    def intersect(self, other: Line | Conic) -> list[Point]: ...

    @overload
    def intersect(self, other: LineTensor) -> list[PointTensor]: ...

    @override  # type: ignore[misc]
    def intersect(self, other: LineTensor | Conic) -> list[PointTensor]:
        """Calculates points of intersection with the conic.

        Args:
            other: The object to intersect this conic with.

        Returns:
            The points of intersection.

        References:
          - J. Richter-Gebert: Perspectives on Projective Geometry, Section 11.4

        """
        if isinstance(other, Conic):
            if other.is_degenerate:
                g, h = other.components
            else:
                a1, a2, a3 = self.array
                b1, b2, b3 = other.array
                alpha = det(self.array)
                beta = det([a1, a2, b3]) + det([a1, b2, a3]) + det([b1, a2, a3])
                gamma = det([a1, b2, b3]) + det([b1, a2, b3]) + det([b1, b2, a3])
                delta = det(other.array)

                sol = roots([alpha, beta, gamma, delta])

                c = Conic(sol[0] * self.array + other.array, is_dual=self.is_dual, copy=None)
                g, h = c.components

            result = self.intersect(g)  # type: ignore[arg-type]
            result += [x for x in self.intersect(h) if x not in result]  # type: ignore[arg-type]
            return result  # type: ignore[return-value]

        return super().intersect(other)  # type: ignore[return-value]

    @override
    def tangent(self, at: Point) -> Line | tuple[Line, Line]:
        """Calculates the tangent line at a given point or the tangent lines between a point and the conic.

        Args:
            at: The point to calculate the tangent at.

        Returns:
            The tangent line(s).

        """
        if self.contains(at):
            return self.polar(at)
        p, q = self.intersect(self.polar(at))
        return at.join(p), at.join(q)

    def polar(self, pt: Point) -> Line:
        """Calculates the polar line of the conic at a given point.

        Args:
            pt: The point to calculate the polar at.

        Returns:
            The polar line.

        """
        return Line(self.array.dot(pt.array), copy=None)

    @property
    def foci(self) -> tuple[Point, Point] | tuple[Point]:
        """The foci of the conic."""
        # Algorithm from Perspectives on Projective Geometry, Section 19.4
        i = self.tangent(at=I)
        j = self.tangent(at=J)

        if isinstance(i, Line) and isinstance(j, Line):
            return (i.meet(j),)

        i1, i2 = i  # type: ignore[misc]
        j1, j2 = j  # type: ignore[misc]
        f1, f2 = i1.meet(j1), i2.meet(j2)
        g1, g2 = i1.meet(j2), i2.meet(j1)

        if np.all(np.isreal(f1.normalized_array)):
            return f1, f2

        return g1, g2


absolute_conic = Conic(np.eye(3))


class Ellipse(Conic):
    """Represents an ellipse in 2D.

    Args:
        center: The center of the ellipse, default is Point(0, 0).
        hradius: The horizontal radius (along the x-axis), default is 1.
        vradius: The vertical radius (along the y-axis), default is 1.
        **kwargs: Additional keyword arguments for the constructor of the numpy array as defined in `numpy.array`.

    """

    def __init__(
        self,
        center: Point = Point(0, 0),
        hradius: float = 1,
        vradius: float = 1,
        **kwargs: Unpack[NDArrayParameters],
    ) -> None:
        if hradius == vradius == 0:
            raise ValueError("hradius and vradius can not both be zero.")

        r = np.array([vradius**2, hradius**2, 1])
        c = -center.normalized_array
        d = c * r
        m = np.eye(3, dtype=d.dtype)
        m[[0, 1], [0, 1]] = r[:2]
        m[2, :] = d
        m[:, 2] = d
        m[2, 2] = d.dot(c) - (r[0] * r[1] + 1)

        # normalize with abs(det(m))
        m = m / (np.prod(np.maximum(r[:2], 1))) ** (2 / 3)

        kwargs["copy"] = False
        super().__init__(m, **kwargs)


class Circle(Ellipse):
    """A circle in 2D.

    Args:
        center: The center point of the circle, default is Point(0, 0).
        radius: The radius of the circle, default is 1.
        **kwargs: Additional keyword arguments for the constructor of the numpy array as defined in `numpy.array`.

    """

    def __init__(self, center: Point = Point(0, 0), radius: float = 1, **kwargs: Unpack[NDArrayParameters]) -> None:
        if radius <= 0:
            raise ValueError(f"radius must be greater than 0, but is {radius}")
        super().__init__(center, radius, radius, **kwargs)

    @property
    def center(self) -> Point:
        """The center of the circle."""
        return self.foci[0]

    @property
    def radius(self) -> float:
        """The radius of the circle."""
        c = self.array[:2, 2] / self.array[0, 0]
        radius: float = np.sqrt(c.dot(c) - self.array[2, 2] / self.array[0, 0])
        return radius

    @property
    def lie_coordinates(self) -> np.ndarray:
        """The normalized Lie coordinates of the circle in R4."""
        m = self.center.normalized_array
        x = m[0] ** 2 + m[1] ** 2 - self.radius**2
        return np.array([(1 + x) / 2, (1 - x) / 2, m[0], m[1]]) / self.radius

    def intersection_angle(self, other: Circle) -> float:
        """Calculates the angle of intersection of two circles using its Lie coordinates.

        Args:
            other: The circle to intersect this circle with.

        Returns:
            The angle of intersection.

        References:
          - `Lie sphere geometry, Wikipedia <https://en.wikipedia.org/wiki/Lie_sphere_geometry>`_

        """
        # lorenz coordinates
        p1 = self.lie_coordinates
        p2 = other.lie_coordinates

        angle: float = np.arccos(np.vdot(p1, p2))
        return angle

    @property
    def area(self) -> float:
        """The area of the circle."""
        return 2 * np.pi * self.radius**2


class Sphere(Quadric):
    """A sphere in any dimension.

    Args:
        center: The center of the sphere, default is Point(0, 0, 0).
        radius: The radius of the sphere, default is 1.
        **kwargs: Additional keyword arguments for the constructor of the numpy array as defined in `numpy.array`.

    """

    def __init__(self, center: Point = Point(0, 0, 0), radius: float = 1, **kwargs: Unpack[NDArrayParameters]) -> None:
        if radius == 0:
            raise ValueError("Sphere radius cannot be 0.")

        c = -center.normalized_array
        m = np.eye(center.shape[0], dtype=np.promote_types(c.dtype, type(radius)))
        m[-1, :] = c
        m[:, -1] = c
        m[-1, -1] = c[:-1].dot(c[:-1]) - radius**2

        # normalize with abs(det(m))
        m = m / radius ** (2 / 3)

        kwargs["copy"] = False
        super().__init__(m, **kwargs)

    @property
    def center(self) -> Point:
        """The center of the sphere."""
        return Point(np.append(-self.array[:-1, -1], [self.array[0, 0]]), copy=None)  # type: ignore[misc]

    @property
    def radius(self) -> float:
        """The radius of the sphere."""
        c = self.array[:-1, -1] / self.array[0, 0]
        radius: float = np.sqrt(c.dot(c) - self.array[-1, -1] / self.array[0, 0])
        return radius

    @staticmethod
    def _alpha(n: int) -> float:
        alpha: float = math.pi ** (n / 2) / math.gamma(n / 2 + 1)
        return alpha

    @property
    def volume(self) -> float:
        """The volume of the sphere."""
        n = self.dim
        return self._alpha(n) * self.radius**n

    @property
    def area(self) -> float:
        """The surface area of the sphere."""
        n = self.dim
        return n * self._alpha(n) * self.radius ** (n - 1)


class Cone(Quadric):
    """A quadric that forms a circular double cone in 3D.

    Args:
        vertex: The vertex or apex of the cone. Default is (0, 0, 0).
        base_center: The center of the circle that forms the base of the cone. Default is (0, 0, 1)
        radius: The radius of the circle forming the base of the cone. Default is 1.
        **kwargs: Additional keyword arguments for the constructor of the numpy array as defined in `numpy.array`.

    """

    def __init__(
        self,
        vertex: Point = Point(0, 0, 0),
        base_center: Point = Point(0, 0, 1),
        radius: float = 1,
        **kwargs: Unpack[QuadricParameters],
    ) -> None:
        if radius == 0:
            raise ValueError("The radius of a cone can not be zero.")

        from geometer.operators import angle, dist  # noqa: PLC0415

        h = dist(vertex, base_center)
        c = (radius / h) ** 2

        # a cone with vertex at infinity is a cylinder with the center of the base as center
        v = base_center.normalized_array if np.isinf(h) else vertex.normalized_array

        # first build a cone with axis parallel to the z-axis
        m = np.eye(4, dtype=np.promote_types(v.dtype, type(c)))
        m[-1, :] = -v
        m[:, -1] = -v

        if np.isinf(c):
            # if h == 0 the quadric becomes a circle
            m[3, 3] = v[:3].dot(v[:3]) - radius**2
        else:
            m[2:, 2:] *= -c
            m[3, 3] = v[:2].dot(v[:2]) - (radius**2 if np.isinf(h) else v[2] ** 2 * c)

        # rotate the axis of the cone
        v = Point(v, copy=None)  # type: ignore[assignment]
        axis = Line(v, v + Point(0, 0, 1))
        new_axis = Line(vertex, base_center)

        if new_axis != axis:
            a = angle(axis, new_axis)
            e = axis.join(new_axis)
            t = rotation(a, axis=Point(*e.array[:3]))  # type: ignore[arg-type]
            t = translation(v) * t * translation(-v)
            m = t.array.T.dot(m).dot(t.array)

        kwargs["normalize_matrix"] = True
        super().__init__(m, **kwargs)


class Cylinder(Cone):
    """An infinite circular cylinder in 3D.

    Args:
        center: The center of the cylinder. Default is (0, 0, 0).
        direction: The direction of the axis of the cylinder. Default is (0, 0, 1).
        radius: The radius of the cylinder. Default is 1.
        **kwargs: Additional keyword arguments for the constructor of the numpy array as defined in `numpy.array`.

    """

    def __init__(
        self,
        center: Point = Point(0, 0, 0),
        direction: Point = Point(0, 0, 1),
        radius: float = 1,
        **kwargs: Unpack[NDArrayParameters],
    ) -> None:
        vertex = infty_plane.meet(Line(center, center + direction))
        super().__init__(vertex, center, radius, **kwargs)
