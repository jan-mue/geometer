import numpy as np
import pytest

from geometer import AlgebraicCurve, AlgebraicSurface, BezierSurface, Line, Point, translation
from geometer.exceptions import IncidenceError, LinearDependenceError
from geometer.utils.polynomial import (
    approximate_implicitize,
    bernstein_product,
    coefficients_to_tensor,
    implicitization_matrix,
    implicitize,
)


def test_bernstein_product() -> None:
    u = np.array([[0], [1]])
    assert np.array_equal(bernstein_product(u, u.T), [[0, 0], [0, 1]])
    assert np.array_equal(bernstein_product(u, 1 - u), [[0.0], [0.5], [0.0]])
    matrix, powers = implicitization_matrix(np.ones((4, 4, 4)), 4)
    assert matrix.shape == (169, 35)
    assert powers.shape == (35, 4)
    assert np.allclose(matrix, 1)


def test_saddle() -> None:
    net = np.array([[[0, 0, 0, 1], [0, 1, 0, 1]], [[1, 0, 0, 1], [1, 1, 1, 1]]])
    patch = BezierSurface(net)
    powers, kernel = implicitize(net, degree=2)
    assert kernel.shape == (10, 1)
    saddle = patch.implicitize()
    assert saddle == AlgebraicSurface(coefficients_to_tensor(powers, kernel[:, 0]))
    assert saddle == AlgebraicSurface([[0, -1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    assert patch.evaluate(1, 0) == Point(1, 0, 0)
    assert patch.evaluate(0.25, 0.5) == Point(0.25, 0.5, 0.125)
    with pytest.raises(ValueError, match="unit square"):
        patch.evaluate(-1, 0.5)
    with pytest.raises(IncidenceError):
        saddle.intersect(Line(Point(0, 0, 0), Point(1, 0, 0)))
    transform = translation(1, 2, 3)
    assert (transform * patch).implicitize() == transform * saddle
    assert (transform * patch).evaluate(0, 0) == Point(1, 2, 3)


def test_plane_and_cubic() -> None:
    plane = BezierSurface([[[0, 0, 1], [0, 1, 1]], [[1, 0, 1], [1, 1, 1]]])
    assert plane.implicitize() == AlgebraicSurface([0, 0, 1, -1])
    patch = BezierSurface([[[i / 3, j, int(i == 3)] for j in range(2)] for i in range(4)])
    surface = patch.implicitize()
    assert surface.degree == 3
    assert surface.contains(Point(2, 0, 8))
    _, _, residual = approximate_implicitize(patch.control_points, 2)
    assert residual > 0
    _, _, residual = approximate_implicitize(patch.control_points, 3)
    assert np.isclose(residual, 0)


@pytest.mark.parametrize(("radius", "degree"), [(0, 2), (2, 4)])
def test_surface_of_revolution(radius: int, degree: int) -> None:
    # Products of two rational quarter circles give sphere and torus patches.
    h = np.sqrt(0.5)
    x, y, w = np.array([[1, h, 0], [0, h, 1], [1, h, 1]])
    r = radius * w + x
    patch = BezierSurface(np.stack([np.outer(x, r), np.outer(y, r), np.outer(w, y), np.outer(w, w)], axis=-1))
    surface = patch.implicitize(degree)
    u = np.linspace(0, 1, 7)
    assert np.all(surface.contains(patch.evaluate(u[:, None], u)))
    assert surface.contains(Point(-radius - 1, 0, 0))
    assert not surface.contains(Point(0, 0, 0))
    points = surface.intersect(Line(Point(0, 0, 0), Point(1, 0, 0)))
    assert len(points) == degree
    assert Point(radius + 1, 0, 0) in points


def test_cylinder() -> None:
    h = np.sqrt(0.5)
    arc = np.array([[1, 0, 0, 1], [h, h, 0, h], [0, 1, 0, 1]])
    patch = BezierSurface(np.stack([arc, arc[:, [0, 1, 3, 3]]]))
    assert patch.implicitize() == AlgebraicSurface(np.diag([1, 1, 0, -1]))


def test_singular_points() -> None:
    with pytest.raises(LinearDependenceError):
        AlgebraicCurve(np.diag([1, -1, 0])).tangent(Point(0, 0))
    with pytest.raises(LinearDependenceError):
        AlgebraicSurface(np.diag([1, 1, -1, 0])).tangent(Point(0, 0, 0))
