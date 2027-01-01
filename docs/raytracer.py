"""A pinhole ray tracer using projective joins, meets and cross ratios."""

import numpy as np

from geometer import (
    Cuboid,
    Point,
    PointCollection,
    Polygon,
    Polyhedron,
    Quadric,
    Rectangle,
    Sphere,
    crossratio,
    dist,
    infty_plane,
    meet,
    rotation,
)


class Color:
    """RGB intensities in the range 0 to 255."""

    def __init__(self, r=0, g=0, b=0):
        self.array = np.array([r, g, b], dtype=float)


class Material:
    def __init__(self, color, specular=0.5, lambert=1.0, ambient=0.2):
        self.color = color
        self.specular = specular
        self.lambert = lambert
        self.ambient = ambient


class Scene:
    def __init__(self, camera, objects, materials, lights, width, height, view_height=4):
        self.camera = Point(camera.normalized_array)
        self.lights = [Point(light.normalized_array) for light in lights]
        self.width = width
        self.height = height
        self.view_height = view_height
        # Keep the face that supplied each hit, so its plane is also its tangent.
        self.surfaces = []
        for obj, material in zip(objects, materials, strict=True):
            if isinstance(obj, Polyhedron):
                self.surfaces.extend((face, material) for face in obj.faces)
            elif isinstance(obj, (Polygon, Quadric)):
                self.surfaces.append((obj, material))
            else:
                raise ValueError(f"Unsupported object: {obj!r}")

    def _intersect_rays(self, origins, targets, shadow=False):
        """Find the first surface along each oriented ray, or -1 for a miss."""
        a, b = np.broadcast_arrays(origins.array, targets.array)
        origins, targets = PointCollection(a, copy=False), PointCollection(b, copy=False)
        lines = origins.join(targets)
        ideal = lines.meet(infty_plane)
        nearest = np.full(len(lines), 1.0 if shadow else np.inf)
        indices = np.full(len(lines), -1)
        hits = np.zeros_like(a, dtype=float)

        for i, (surface, _) in enumerate(self.surfaces):
            if isinstance(surface, Quadric):
                intersections = surface.intersect(lines)
            else:
                # Coplanar lines have no isolated meet; the zero tensor, like a
                # parallel line's ideal point, has last coordinate zero.
                intersections = [meet(surface._plane, lines, _check_dependence=False)]

            for points in intersections:
                # On each line the cross ratio assigns 0 to the origin and 1
                # to the target. For shadows the target is the light itself.
                t = crossratio(origins, ideal, points, targets).real
                closer = points.isreal & ~points.isinf & (t > 1e-7) & (t < nearest - 1e-7)
                if not np.any(closer):
                    continue
                if isinstance(surface, Polygon):
                    closer[closer] = surface.contains(points[closer])
                nearest[closer] = t[closer]
                indices[closer] = i
                hits[closer] = points[closer].normalized_array.real

        return indices, hits

    def _trace_rays(self, origins, targets, depth):
        colors = np.zeros((len(targets), 3))
        if depth <= 0:
            return colors

        indices, hits = self._intersect_rays(origins, targets)
        for i, (surface, material) in enumerate(self.surfaces):
            mask = indices == i
            if not np.any(mask):
                continue
            points = PointCollection(hits[mask], copy=False)
            eye = origins if isinstance(origins, Point) else origins[mask]
            tangent = surface.tangent(at=points) if isinstance(surface, Quadric) else surface._plane

            intensity = np.full(len(points), material.ambient, dtype=float)
            side = (tangent * eye).array
            for light in self.lights:
                # Only lights on the viewer's side of the tangent contribute.
                lit = np.broadcast_to(side * (tangent * light).array > 0, intensity.shape)
                if not np.any(lit):
                    continue
                blockers, _ = self._intersect_rays(points[lit], light, shadow=True)
                # Lambert's cosine is the perpendicular distance to the plane
                # divided by the distance from the light to the surface point.
                planes = tangent[lit] if isinstance(surface, Quadric) else tangent
                cosine = dist(light, planes) / dist(light, points[lit])
                intensity[lit] += material.lambert * cosine * (blockers == -1)
            colors[mask] = intensity[:, None] * material.color.array

            if depth > 1 and material.specular:
                # Reflect a finite point beyond the hit. Unlike an ideal point,
                # it distinguishes the outgoing ray from its opposite.
                reflected = tangent.mirror(2 * points - eye)
                targets_out = PointCollection(reflected.normalized_array.real, copy=False)
                colors[mask] += material.specular * self._trace_rays(points, targets_out, depth - 1)
        return colors

    def render(self, max_depth=5):
        """Sample pixel centers on the z=0 image plane, centered on the origin."""
        pixels = np.empty((self.width * self.height, 3), dtype=np.uint8)
        scale = self.view_height / self.height
        # Bound the memory used by intermediate tensors, including reflections.
        batch = 16384
        for start in range(0, len(pixels), batch):
            stop = min(start + batch, len(pixels))
            y, x = np.divmod(np.arange(start, stop), self.width)
            x = (x + 0.5 - self.width / 2) * scale
            y = (self.height / 2 - y - 0.5) * scale
            screen = PointCollection(np.column_stack([x, y, np.zeros_like(x)]), homogenize=True)
            colors = self._trace_rays(self.camera, screen, max_depth)
            pixels[start:stop] = np.clip(colors, 0, 255).astype(np.uint8)
        return pixels.reshape(self.height, self.width, 3)


if __name__ == "__main__":
    from PIL import Image

    cube = Cuboid(Point(-1, -1, -1), Point(1, -1, -1), Point(-1, 1, -1), Point(-1, -1, 1))
    cube = rotation(np.pi / 6, Point(0, 1, 0)) * cube + Point(-1.25, 0, 1)
    floor = Rectangle(Point(-10, -1, -5), Point(10, -1, -5), Point(10, -1, 10), Point(-10, -1, 10))
    scene = Scene(
        camera=Point(0, 0.7, -6),
        objects=[cube, Sphere(Point(1.25, 0, 0), 1), floor],
        materials=[
            Material(Color(220, 45, 35), specular=0.1),
            Material(Color(45, 105, 175), specular=0.6),
            Material(Color(145, 145, 145), specular=0.2, lambert=0.6),
        ],
        lights=[Point(-3, 5, -4), Point(4, 3, -2)],
        width=600,
        height=400,
    )
    Image.fromarray(scene.render(max_depth=2)).save("out.png")
