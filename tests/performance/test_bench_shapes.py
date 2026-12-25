"""Benchmarks for segments, polygons and polyhedra."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from geometer import (
    Cuboid,
    Line,
    Point,
    PointCollection,
    Polygon,
    PolygonCollection,
    Rectangle,
    RegularPolygon,
    Segment,
    SegmentCollection,
    Triangle,
    rotation,
)

if TYPE_CHECKING:
    import numpy.typing as npt
    from numpy.random import Generator
    from pytest_codspeed import BenchmarkFixture

N = 1000


def test_segment_intersect_2d(benchmark: BenchmarkFixture) -> None:
    s1 = Segment(Point(0, 0), Point(2, 2))
    s2 = Segment(Point(2, 0), Point(0, 2))
    result = benchmark(s1.intersect, s2)
    assert result == [Point(1, 1)]


def test_polygon_construction_2d(benchmark: BenchmarkFixture) -> None:
    vertices = [Point(0, 0), Point(2, 0), Point(3, 1), Point(2, 3), Point(0, 2)]
    benchmark(Polygon, *vertices)


def test_regular_polygon_construction(benchmark: BenchmarkFixture) -> None:
    benchmark(RegularPolygon, Point(0, 0), 1, 16)


@pytest.fixture
def polygon() -> RegularPolygon:
    return RegularPolygon(Point(2, 3), 1, 16)


@pytest.mark.benchmark
def test_regular_polygon_center(polygon: RegularPolygon) -> None:
    assert polygon.center == Point(2, 3)


@pytest.mark.benchmark
def test_regular_polygon_radius(polygon: RegularPolygon) -> None:
    assert np.isclose(polygon.radius, 1)


def test_polygon_area_2d(benchmark: BenchmarkFixture) -> None:
    r = Rectangle(Point(0, 0), Point(1, 0), Point(1, 1), Point(0, 1))

    def run() -> npt.NDArray[np.float64]:
        return r.area

    assert np.isclose(benchmark(run), 1)


def test_polygon_contains_point_2d(benchmark: BenchmarkFixture) -> None:
    polygon = RegularPolygon(Point(0, 0), 1, 16)
    assert benchmark(polygon.contains, Point(0.1, 0.2))


def test_polygon_contains_point_collection_2d(benchmark: BenchmarkFixture, rng: Generator) -> None:
    polygon = RegularPolygon(Point(0, 0), 1, 16)
    points = PointCollection(rng.uniform(-1, 1, (N, 2)), homogenize=True)
    benchmark(polygon.contains, points)


def test_polygon_intersect_line_2d(benchmark: BenchmarkFixture) -> None:
    polygon = RegularPolygon(Point(0, 0), 1, 16)
    l = Line(Point(-2, 0.1), Point(2, 0.2))
    result = benchmark(polygon.intersect, l)
    assert len(result) == 2


def test_polygon_contains_point_3d(benchmark: BenchmarkFixture) -> None:
    a, b, c, d = Point(0, 0, 1), Point(1, 0, 1), Point(1, 1, 1), Point(0, 1, 1)
    r = Rectangle(a, b, c, d)
    assert benchmark(r.contains, Point(0.5, 0.5, 1))


def test_triangle_contains_point_collection_2d(benchmark: BenchmarkFixture, rng: Generator) -> None:
    t = Triangle(Point(0, 0), Point(1, 0), Point(0, 1))
    points = PointCollection(rng.random((N, 2)), homogenize=True)
    benchmark(t.contains, points)


def test_cuboid_intersect_line(benchmark: BenchmarkFixture) -> None:
    cube = Cuboid(Point(0, 0, 0), Point(1, 0, 0), Point(0, 1, 0), Point(0, 0, 1))
    l = Line(Point(-1, 0.5, 0.5), Point(2, 0.5, 0.5))
    result = benchmark(cube.intersect, l)
    assert result == [Point(0, 0.5, 0.5), Point(1, 0.5, 0.5)]


def test_cuboid_rotate(benchmark: BenchmarkFixture) -> None:
    cube = Cuboid(Point(0, 0, 0), Point(1, 0, 0), Point(0, 1, 0), Point(0, 0, 1))
    t = rotation(np.pi / 4, axis=Point(1, 1, 1))
    benchmark(t.apply, cube)


def test_segment_collection_intersect_2d(benchmark: BenchmarkFixture, rng: Generator) -> None:
    a = PointCollection(rng.random((N, 2)), homogenize=True)
    b = PointCollection(rng.random((N, 2)), homogenize=True)
    c = PointCollection(rng.random((N, 2)), homogenize=True)
    d = PointCollection(rng.random((N, 2)), homogenize=True)
    s1, s2 = SegmentCollection(a, b), SegmentCollection(c, d)
    benchmark(s1.intersect, s2)


def test_polygon_collection_area(benchmark: BenchmarkFixture, rng: Generator) -> None:
    polygons = PolygonCollection(rng.random((100, 8, 3)))

    def run() -> npt.NDArray[np.float64]:
        return polygons.area

    benchmark(run)
