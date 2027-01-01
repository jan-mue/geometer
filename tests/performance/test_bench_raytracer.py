"""A single sphere and a point light, without recursion or image encoding."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from geometer import Point, PointCollection, Sphere, crossratio, dist, infty_plane

if TYPE_CHECKING:
    import numpy.typing as npt
    from pytest_codspeed import BenchmarkFixture


def test_raytrace_sphere(benchmark: BenchmarkFixture) -> None:
    sphere = Sphere()
    camera = Point(0, 0, -3)
    light = camera  # All visible points are lit; no shadow rays are needed.
    axis = np.linspace(-1, 1, 33)
    x, y = np.meshgrid(axis, axis)
    screen = PointCollection(np.column_stack([x.ravel(), y.ravel(), -np.ones(x.size)]), homogenize=True)
    origins = PointCollection(np.broadcast_to(camera.array, screen.shape), copy=False)

    def render() -> npt.NDArray[np.float64]:
        rays = origins.join(screen)
        ideal = rays.meet(infty_plane)
        nearest = np.full(x.size, np.inf)
        pixels = np.zeros(x.size)
        for points in sphere.intersect(rays):
            assert isinstance(points, PointCollection)
            t = crossratio(origins, ideal, points, screen).real
            visible = points.isreal & (t > 0) & (t < nearest)
            if not np.any(visible):
                continue
            nearest[visible] = t[visible]
            hits = PointCollection(points.normalized_array[visible].real, copy=False)
            tangent = sphere.tangent(at=hits)
            pixels[visible] = dist(light, tangent) / dist(light, hits)
        return pixels.reshape(x.shape)

    image = benchmark(render)
    assert image[0, 0] == 0
    assert np.isclose(image[16, 16], 1)
    assert 0 < image[16, 20] < 1
