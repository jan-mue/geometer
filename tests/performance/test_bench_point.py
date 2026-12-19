"""Benchmarks for points, lines and planes: construction, join and meet."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from geometer import Line, LineCollection, Plane, PlaneCollection, Point, PointCollection, join, meet

if TYPE_CHECKING:
    from numpy.random import Generator
    from pytest_codspeed import BenchmarkFixture

    from geometer.point import LineTensor

N = 1000


def test_point_construction(benchmark: BenchmarkFixture) -> None:
    benchmark(Point, 2, 4)


def test_join_points_2d(benchmark: BenchmarkFixture) -> None:
    p, q = Point(2, 4), Point(3, 5)
    result = benchmark(join, p, q)
    assert result == Line(p, q)


def test_meet_lines_2d(benchmark: BenchmarkFixture) -> None:
    l, m = Line(Point(2, 4), Point(3, 5)), Line(0, 1, 0)
    result = benchmark(meet, l, m)
    assert result == Point(-2, 0)


def test_parallel_and_perpendicular_2d(benchmark: BenchmarkFixture) -> None:
    l = Line(Point(2, 4), Point(3, 5))
    p = Point(1, 1)

    def run() -> tuple[Line, LineTensor]:
        return l.parallel(through=p), l.perpendicular(through=p)

    benchmark(run)


def test_join_points_3d(benchmark: BenchmarkFixture) -> None:
    p, q = Point(1, 1, 0), Point(2, 1, 0)
    result = benchmark(join, p, q)
    assert result == Line(p, q)


def test_join_three_points_3d(benchmark: BenchmarkFixture) -> None:
    p1, p2, p3 = Point(1, 1, 0), Point(2, 1, 0), Point(3, 4, 0)
    result = benchmark(join, p1, p2, p3)
    assert result == Plane(0, 0, 1, 0)


def test_meet_plane_line_3d(benchmark: BenchmarkFixture) -> None:
    e = Plane(Point(1, 1, 0), Point(2, 1, 0), Point(3, 4, 0))
    l = Line(Point(1, 2, 3), Point(3, 4, 5))
    result = benchmark(meet, e, l)
    assert result == Point(-2, -1, 0)


def test_meet_planes_3d(benchmark: BenchmarkFixture) -> None:
    e, f = Plane(0, 0, 1, 0), Plane(1, 0, 0, 0)
    benchmark(meet, e, f)


def test_project_point_3d(benchmark: BenchmarkFixture) -> None:
    e = Plane(Point(1, 1, 0), Point(2, 1, 0), Point(3, 4, 0))
    p = Point(3, 4, 5)
    result = benchmark(e.project, p)
    assert result == Point(3, 4, 0)


def test_point_collection_from_array(benchmark: BenchmarkFixture, rng: Generator) -> None:
    coordinates = rng.random((N, 2))
    benchmark(PointCollection, coordinates, homogenize=True)


def test_join_point_collections_2d(benchmark: BenchmarkFixture, rng: Generator) -> None:
    p = PointCollection(rng.random((N, 2)), homogenize=True)
    q = PointCollection(rng.random((N, 2)), homogenize=True)
    result = benchmark(join, p, q)
    assert isinstance(result, LineCollection)


def test_meet_line_collections_2d(benchmark: BenchmarkFixture, rng: Generator) -> None:
    l = LineCollection(rng.random((N, 3)))
    m = LineCollection(rng.random((N, 3)))
    result = benchmark(meet, l, m)
    assert isinstance(result, PointCollection)


def test_meet_plane_collections_3d(benchmark: BenchmarkFixture, rng: Generator) -> None:
    e = PlaneCollection(rng.random((N, 4)))
    f = PlaneCollection(rng.random((N, 4)))
    result = benchmark(meet, e, f)
    assert isinstance(result, LineCollection)


def test_point_collection_equality(benchmark: BenchmarkFixture, rng: Generator) -> None:
    coordinates = rng.random((N, 2))
    p = PointCollection(coordinates, homogenize=True)
    q = PointCollection(2 * np.append(coordinates, np.ones((N, 1)), axis=1))
    result = benchmark(p.__eq__, q)
    assert result
