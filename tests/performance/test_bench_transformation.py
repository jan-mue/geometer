"""Benchmarks for projective transformations and their application to points and shapes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from geometer import (
    Line,
    Point,
    PointCollection,
    Transformation,
    affine_transform,
    reflection,
    rotation,
    translation,
)

if TYPE_CHECKING:
    from numpy.random import Generator
    from pytest_codspeed import BenchmarkFixture

N = 1000


def test_rotation_3d(benchmark: BenchmarkFixture) -> None:
    benchmark(rotation, np.pi / 3, axis=Point(1, 1, 1))


def test_reflection_2d(benchmark: BenchmarkFixture) -> None:
    benchmark(reflection, Line(Point(0, 0), Point(1, 1)))


def test_compose_and_apply_2d(benchmark: BenchmarkFixture) -> None:
    t1, t2 = translation(0, -1), rotation(-np.pi)
    p = Point(2, 4)

    def run() -> Point:
        return t1 * t2 * p

    assert benchmark(run) == Point(-2, -5)


def test_transformation_from_points_2d(benchmark: BenchmarkFixture) -> None:
    a, b, c, d = Point(0, 0), Point(1, 0), Point(1, 1), Point(0, 1)
    t = affine_transform(np.array([[2, 1], [0, 3]]), offset=[1, -1])
    pairs = [(p, t * p) for p in (a, b, c, d)]
    result = benchmark(Transformation.from_points, *pairs)
    assert result == t


def test_transformation_inverse_3d(benchmark: BenchmarkFixture) -> None:
    t = translation(1, 2, 3) * rotation(np.pi / 3, axis=Point(1, 1, 1))
    benchmark(t.inverse)


def test_transform_point_collection_2d(benchmark: BenchmarkFixture, rng: Generator) -> None:
    t = rotation(np.pi / 2)
    points = PointCollection(rng.random((N, 2)), homogenize=True)
    benchmark(t.apply, points)


def test_transform_line_collection_2d(benchmark: BenchmarkFixture, rng: Generator) -> None:
    t = rotation(np.pi / 2)
    p = PointCollection(rng.random((N, 2)), homogenize=True)
    lines = p.join(-p)
    benchmark(t.apply, lines)


def test_transform_point_collection_3d(benchmark: BenchmarkFixture, rng: Generator) -> None:
    t = translation(1, 2, 3) * rotation(np.pi / 3, axis=Point(1, 1, 1))
    points = PointCollection(rng.random((N, 3)), homogenize=True)
    benchmark(t.apply, points)
