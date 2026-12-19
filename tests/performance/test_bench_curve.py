"""Benchmarks for conics and quadrics."""

from __future__ import annotations

from typing import TYPE_CHECKING

from geometer import Circle, Conic, Ellipse, Line, LineCollection, Point, PointCollection, Sphere

if TYPE_CHECKING:
    from numpy.random import Generator
    from pytest_codspeed import BenchmarkFixture

N = 1000


def test_conic_from_points(benchmark: BenchmarkFixture) -> None:
    a, b, c, d, e = Point(-1, 0), Point(0, 3), Point(1, 2), Point(2, 1), Point(0, -1)
    conic = benchmark(Conic.from_points, a, b, c, d, e)
    assert conic.contains(a)


def test_conic_from_foci(benchmark: BenchmarkFixture) -> None:
    benchmark(Conic.from_foci, Point(1, 2), Point(2, 1), Point(0, 3))


def test_conic_foci(benchmark: BenchmarkFixture) -> None:
    conic = Conic.from_foci(Point(1, 2), Point(2, 1), Point(0, 3))

    def run() -> tuple[Point, Point] | tuple[Point]:
        return conic.foci

    benchmark(run)


def test_conic_tangent(benchmark: BenchmarkFixture) -> None:
    c = Circle(Point(0, 0), 1)
    benchmark(c.tangent, at=Point(1, 0))


def test_circle_intersect_line(benchmark: BenchmarkFixture) -> None:
    c = Circle(Point(0, 1), 2)
    l = Line(Point(-1, 1), Point(1, 2))
    result = benchmark(c.intersect, l)
    assert len(result) == 2


def test_ellipse_intersect_line(benchmark: BenchmarkFixture) -> None:
    ellipse = Ellipse(Point(0, 0), 2, 1)
    l = Line(Point(-3, 0), Point(3, 1))
    result = benchmark(ellipse.intersect, l)
    assert len(result) == 2


def test_circle_intersect_circle(benchmark: BenchmarkFixture) -> None:
    c1 = Circle(Point(0, 0), 5)
    c2 = Circle(Point(8, 0), 5)
    result = benchmark(c1.intersect, c2)
    assert Point(4, 3) in result


def test_sphere_intersect_line(benchmark: BenchmarkFixture) -> None:
    s = Sphere(Point(0, 0, 2), 2)
    l = Line(Point(-1, 0, 2), Point(1, 0, 2))
    result = benchmark(s.intersect, l)
    assert result == [Point(-2, 0, 2), Point(2, 0, 2)]


def test_circle_contains_point_collection(benchmark: BenchmarkFixture, rng: Generator) -> None:
    c = Circle(Point(0, 0), 1)
    points = PointCollection(rng.uniform(-1, 1, (N, 2)), homogenize=True)
    benchmark(c.contains, points)


def test_circle_intersect_line_collection(benchmark: BenchmarkFixture, rng: Generator) -> None:
    c = Circle(Point(0, 0), 1)
    lines = LineCollection(PointCollection(rng.uniform(-0.5, 0.5, (N, 2)), homogenize=True), Point(0, 0))
    benchmark(c.intersect, lines)
