import numpy as np
import pytest

from geometer import (
    AlgebraicCurve,
    AlgebraicCurveCollection,
    AlgebraicSurface,
    AlgebraicSurfaceCollection,
    Line,
    LineCollection,
    Plane,
    PlaneCollection,
    Point,
    PointCollection,
    translation,
)
from geometer.exceptions import IncidenceError
from geometer.utils import polyval


def test_polynomial() -> None:
    c = np.zeros((2, 2, 2))
    c[1, 0, 0] = c[0, 1, 0] = c[0, 0, 1] = 1
    curve = AlgebraicCurve.from_polynomial(c)
    assert curve.degree == 1
    assert np.array_equal(curve.polynomial, c)
    assert curve.contains(Point(1, -2))
    assert curve.tangent(Point(1, -2)) == Line(1, 1, 1)
    assert curve.intersect(Line(1, 0, 0)) == [Point(0, -1)]


def test_cubic() -> None:
    c = np.zeros((4, 3, 1), dtype=complex)
    c[3, 0, 0], c[1, 1, 0], c[0, 2, 0] = 1, 6j, -1
    curve = AlgebraicCurve.from_polynomial(c)
    assert curve.tensor_shape == (0, 3)
    assert curve.array[2, 0, 1] == 1j
    assert curve.polynomial[0, 2, 1] == -1
    assert AlgebraicCurve.from_polynomial(curve.polynomial) == curve
    points = PointCollection([[2, 1, 3], [1, -1, 2]])
    assert np.allclose(curve.evaluate(points), polyval(points.array, curve.polynomial))
    assert np.allclose(curve.gradient(Point(1, 1)), [3 + 6j, 6j - 2, 6j - 1])


def test_circle() -> None:
    circle = AlgebraicCurve(np.diag([1, 1, -1]))
    tangent = Line(1, 0, -1)
    assert circle.tangent(Point(1, 0)) == tangent
    assert circle.is_tangent(tangent)
    assert circle.intersect(tangent) == [Point(1, 0)] * 2
    assert not circle.is_tangent(Line(1, 0, 0))
    assert Point([1, 1j, 0]) in circle.intersect(Line(0, 0, 1))
    assert (translation(1, 2) * circle).contains(Point(2, 2))


def test_cubic_intersection() -> None:
    c = np.zeros((4, 2, 1))
    c[3, 0, 0], c[0, 1, 0] = 1, -1
    curve = AlgebraicCurve.from_polynomial(c)
    hits = curve.intersect(Line(1, -1, 0))
    for x in (-1, 0, 1):
        assert Point(x, x) in hits
    assert curve.is_tangent(Line(0, 1, 0))
    assert curve.intersect(Line(1, 0, 0)).count(Point([0, 1, 0])) == 2


def test_collections() -> None:
    circles = AlgebraicCurveCollection([np.diag([1, 1, -r]) for r in (1, 4)])
    assert isinstance(circles[0], AlgebraicCurve)
    assert circles[0].degree == 2
    assert circles == AlgebraicCurveCollection.from_polynomial(circles.polynomial)
    pts = PointCollection([[1, 0, 1], [0, 2, 1]])
    assert np.array_equal(circles.expand_dims(1).contains(pts), np.eye(2))
    lines = LineCollection([[1, 0, -1], [0, 1, 0]])
    assert np.array_equal(circles.is_tangent(lines), [True, False])
    for result in circles.intersect(lines):
        assert isinstance(result, PointCollection)
        assert np.all(circles.contains(result))
        assert np.all(lines.contains(result))


def test_surface() -> None:
    sphere = AlgebraicSurface(np.diag([1, 1, 1, -1]))
    assert sphere.tangent(Point(1, 0, 0)) == Plane(1, 0, 0, -1)
    assert isinstance(sphere.tangent(PointCollection(np.eye(4))), PlaneCollection)
    hits = sphere.intersect(Line(Point(0, 0, 0), Point(0, 0, 1)))
    assert Point(0, 0, 1) in hits
    assert Point(0, 0, -1) in hits
    plane = AlgebraicSurface([1, 0, 0, 0])
    with pytest.raises(IncidenceError):
        plane.intersect(Line(Point(0, 0, 0), Point(0, 0, 1)))


def test_bezier() -> None:
    parabola = AlgebraicCurve.from_bezier(np.array([[0, 0], [0.5, 0], [1, 1]]), degree=2)
    assert parabola.contains(Point(2, 4))
    assert parabola.tangent(Point(1, 1)) == Line(2, -1, -1)
    circle = AlgebraicCurve.from_bezier(np.array([[1, 0, 1], [2**-0.5, 2**-0.5, 2**-0.5], [0, 1, 1]]), degree=2)
    assert circle == AlgebraicCurve(np.diag([1, 1, -1]))


def test_patch() -> None:
    patch = np.array([[[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 1]]])
    surfaces = AlgebraicSurfaceCollection.from_bezier([patch, patch + np.array([0, 0, 1])], degree=2)
    assert isinstance(surfaces[0], AlgebraicSurface)
    assert surfaces[0].contains(Point(2, 3, 6))
    assert surfaces[1].contains(Point(2, 3, 7))
    assert surfaces[0].tangent(Point(2, 3, 6)) == Plane(3, 2, -1, -6)
    with pytest.raises(ValueError, match="unique"):
        AlgebraicSurface.from_bezier(patch, degree=1)
    with pytest.raises(ValueError, match="unique"):
        AlgebraicSurface.from_bezier(patch, degree=3)


def test_invalid() -> None:
    with pytest.raises(ValueError, match="symmetric"):
        AlgebraicCurve(np.triu(np.ones((3, 3))))
    with pytest.raises(ValueError, match="axes"):
        AlgebraicSurface(np.eye(3))
    with pytest.raises(ValueError, match="degree"):
        AlgebraicCurve.from_polynomial(np.ones((3, 2, 1)), degree=2)
    with pytest.raises(ValueError, match="Dimension"):
        polyval([1], np.eye(3))


def test_curve_intersection() -> None:
    circle = AlgebraicCurve(np.diag([1, 1, -1]))
    assert Point(1, 0) in circle.intersect(AlgebraicCurve([0, 1, 0]))
    pair = AlgebraicCurve(np.diag([1, -1, 0]))
    hits = circle.intersect(pair)
    assert len(hits) == 4
    for x in (-1, 1):
        for y in (-1, 1):
            assert Point([x, y, np.sqrt(2)]) in hits
    with pytest.raises(IncidenceError):
        circle.intersect(circle)


def test_multidimensional_collection() -> None:
    curves = AlgebraicCurveCollection(np.tile(np.diag([1, 1, -1]), (2, 3, 1, 1)), degree=2)
    assert isinstance(curves[0], AlgebraicCurveCollection)
    assert isinstance(curves[1, 2], AlgebraicCurve)
    assert np.all(curves.contains(Point(1, 0)))
