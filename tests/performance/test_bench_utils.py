"""Benchmarks for linear algebra utilities."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from geometer.utils import det, inv

if TYPE_CHECKING:
    from numpy.random import Generator
    from pytest_codspeed import BenchmarkFixture

N = 1000


def test_det_3d(benchmark: BenchmarkFixture, rng: Generator) -> None:
    matrix = rng.random((3, 3))
    result = benchmark(det, matrix)
    assert np.isclose(result, np.linalg.det(matrix))


def test_det_batched_3d(benchmark: BenchmarkFixture, rng: Generator) -> None:
    matrices = rng.random((N, 3, 3))
    result = benchmark(det, matrices)
    assert np.allclose(result, np.linalg.det(matrices))


def test_inv_3d(benchmark: BenchmarkFixture, rng: Generator) -> None:
    matrix = rng.random((3, 3))
    result = benchmark(inv, matrix)
    assert np.allclose(result @ matrix, np.eye(3))


def test_inv_batched_3d(benchmark: BenchmarkFixture, rng: Generator) -> None:
    matrices = rng.random((N, 3, 3))
    result = benchmark(inv, matrices)
    assert np.allclose(result @ matrices, np.broadcast_to(np.eye(3), (N, 3, 3)))
