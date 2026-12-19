"""Benchmarks for the euclidean and projective operators (angles, distances, cross ratios)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from geometer import (
    Line,
    Point,
    PointCollection,
    angle,
    crossratio,
    dist,
    is_cocircular,
    is_collinear,
    is_perpendicular,
    rotation,
)

if TYPE_CHECKING:
    from numpy.random import Generator
    from pytest_codspeed import BenchmarkFixture

N = 1000


def test_angle_lines_2d(benchmark: BenchmarkFixture) -> None:
    l, m = Line(Point(0, 0), Point(1, 1)), Line(Point(0, 0), Point(1, 0))
    result = benchmark(angle, l, m)
    assert np.isclose(abs(result), np.pi / 4)


def test_angle_points_3d(benchmark: BenchmarkFixture) -> None:
    a, b, c = Point(0, 0, 0), Point(1, 0, 0), Point(0, 1, 1)
    benchmark(angle, a, b, c)


def test_dist_points_2d(benchmark: BenchmarkFixture) -> None:
    p, q = Point(2, 4), Point(3, 5)
    result = benchmark(dist, p, q)
    assert np.isclose(result, np.sqrt(2))


def test_dist_point_line_3d(benchmark: BenchmarkFixture) -> None:
    p = Point(1, 2, 3)
    l = Line(Point(0, 0, 0), Point(1, 0, 0))
    result = benchmark(dist, p, l)
    assert np.isclose(result, np.sqrt(13))


def test_crossratio_points_2d(benchmark: BenchmarkFixture) -> None:
    p, q = Point(2, 4), Point(3, 5)
    a, b, c, d = (rotation(k * np.pi / 16) * q for k in range(4))
    benchmark(crossratio, a, b, c, d, p)


def test_is_perpendicular_2d(benchmark: BenchmarkFixture) -> None:
    l = Line(Point(2, 4), Point(3, 5))
    m, n = l.parallel(through=Point(1, 1)), l.perpendicular(through=Point(1, 1))
    assert benchmark(is_perpendicular, m, n)


def test_is_collinear_2d(benchmark: BenchmarkFixture) -> None:
    a, b, c = Point(0, 0), Point(1, 1), Point(3, 3)
    assert benchmark(is_collinear, a, b, c)


def test_is_cocircular_2d(benchmark: BenchmarkFixture) -> None:
    a, b, c, d = (rotation(k * np.pi / 3) * Point(1, 0) for k in range(4))
    assert benchmark(is_cocircular, a, b, c, d)


def test_dist_point_collections_2d(benchmark: BenchmarkFixture, rng: Generator) -> None:
    p = PointCollection(rng.random((N, 2)), homogenize=True)
    q = PointCollection(rng.random((N, 2)), homogenize=True)
    benchmark(dist, p, q)


def test_angle_point_collections_3d(benchmark: BenchmarkFixture, rng: Generator) -> None:
    a = PointCollection(rng.random((N, 3)), homogenize=True)
    b = PointCollection(rng.random((N, 3)), homogenize=True)
    c = PointCollection(rng.random((N, 3)), homogenize=True)
    benchmark(angle, a, b, c)
