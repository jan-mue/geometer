"""Render Newell's Utah teapot with cubic forms and an orthographic depth buffer."""

import struct
import zlib

import numpy as np

from geometer import AlgebraicSurfaceCollection, PointCollection


# Control nets adapted from freeglut src/fg_teapot_data.h
# https://github.com/freeglut/freeglut/blob/master/src/fg_teapot_data.h
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included
# in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
# OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
# PAWEL W. OLSZTA BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
NETS = np.array(
    [
        [  # Rim
            [[1.4, 0.0, 2.4], [1.4, -0.784, 2.4], [0.784, -1.4, 2.4], [0.0, -1.4, 2.4]],
            [[1.3375, 0.0, 2.53125], [1.3375, -0.749, 2.53125], [0.749, -1.3375, 2.53125], [0.0, -1.3375, 2.53125]],
            [[1.4375, 0.0, 2.53125], [1.4375, -0.805, 2.53125], [0.805, -1.4375, 2.53125], [0.0, -1.4375, 2.53125]],
            [[1.5, 0.0, 2.4], [1.5, -0.84, 2.4], [0.84, -1.5, 2.4], [0.0, -1.5, 2.4]],
        ],
        [  # Upper body
            [[1.5, 0.0, 2.4], [1.5, -0.84, 2.4], [0.84, -1.5, 2.4], [0.0, -1.5, 2.4]],
            [[1.75, 0.0, 1.875], [1.75, -0.98, 1.875], [0.98, -1.75, 1.875], [0.0, -1.75, 1.875]],
            [[2.0, 0.0, 1.35], [2.0, -1.12, 1.35], [1.12, -2.0, 1.35], [0.0, -2.0, 1.35]],
            [[2.0, 0.0, 0.9], [2.0, -1.12, 0.9], [1.12, -2.0, 0.9], [0.0, -2.0, 0.9]],
        ],
        [  # Lower body
            [[2.0, 0.0, 0.9], [2.0, -1.12, 0.9], [1.12, -2.0, 0.9], [0.0, -2.0, 0.9]],
            [[2.0, 0.0, 0.45], [2.0, -1.12, 0.45], [1.12, -2.0, 0.45], [0.0, -2.0, 0.45]],
            [[1.5, 0.0, 0.225], [1.5, -0.84, 0.225], [0.84, -1.5, 0.225], [0.0, -1.5, 0.225]],
            [[1.5, 0.0, 0.15], [1.5, -0.84, 0.15], [0.84, -1.5, 0.15], [0.0, -1.5, 0.15]],
        ],
        [  # Knob
            [[0.0, 0.0, 3.15], [0.0, -0.002, 3.15], [0.002, 0.0, 3.15], [0.0, 0.0, 3.15]],
            [[0.8, 0.0, 3.15], [0.8, -0.45, 3.15], [0.45, -0.8, 3.15], [0.0, -0.8, 3.15]],
            [[0.0, 0.0, 2.85], [0.0, 0.0, 2.85], [0.0, 0.0, 2.85], [0.0, 0.0, 2.85]],
            [[0.2, 0.0, 2.7], [0.2, -0.112, 2.7], [0.112, -0.2, 2.7], [0.0, -0.2, 2.7]],
        ],
        [  # Lid
            [[0.2, 0.0, 2.7], [0.2, -0.112, 2.7], [0.112, -0.2, 2.7], [0.0, -0.2, 2.7]],
            [[0.4, 0.0, 2.55], [0.4, -0.224, 2.55], [0.224, -0.4, 2.55], [0.0, -0.4, 2.55]],
            [[1.3, 0.0, 2.55], [1.3, -0.728, 2.55], [0.728, -1.3, 2.55], [0.0, -1.3, 2.55]],
            [[1.3, 0.0, 2.4], [1.3, -0.728, 2.4], [0.728, -1.3, 2.4], [0.0, -1.3, 2.4]],
        ],
        [  # Base
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, -1.425, 0.0], [0.798, -1.425, 0.0], [1.425, -0.798, 0.0], [1.425, 0.0, 0.0]],
            [[0.0, -1.5, 0.075], [0.84, -1.5, 0.075], [1.5, -0.84, 0.075], [1.5, 0.0, 0.075]],
            [[0.0, -1.5, 0.15], [0.84, -1.5, 0.15], [1.5, -0.84, 0.15], [1.5, 0.0, 0.15]],
        ],
        [  # Upper handle
            [[-1.6, 0.0, 2.025], [-1.6, -0.3, 2.025], [-1.5, -0.3, 2.25], [-1.5, 0.0, 2.25]],
            [[-2.3, 0.0, 2.025], [-2.3, -0.3, 2.025], [-2.5, -0.3, 2.25], [-2.5, 0.0, 2.25]],
            [[-2.7, 0.0, 2.025], [-2.7, -0.3, 2.025], [-3.0, -0.3, 2.25], [-3.0, 0.0, 2.25]],
            [[-2.7, 0.0, 1.8], [-2.7, -0.3, 1.8], [-3.0, -0.3, 1.8], [-3.0, 0.0, 1.8]],
        ],
        [  # Lower handle
            [[-2.7, 0.0, 1.8], [-2.7, -0.3, 1.8], [-3.0, -0.3, 1.8], [-3.0, 0.0, 1.8]],
            [[-2.7, 0.0, 1.575], [-2.7, -0.3, 1.575], [-3.0, -0.3, 1.35], [-3.0, 0.0, 1.35]],
            [[-2.5, 0.0, 1.125], [-2.5, -0.3, 1.125], [-2.65, -0.3, 0.9375], [-2.65, 0.0, 0.9375]],
            [[-2.0, 0.0, 0.9], [-2.0, -0.3, 0.9], [-1.9, -0.3, 0.6], [-1.9, 0.0, 0.6]],
        ],
        [  # Spout
            [[1.7, 0.0, 1.425], [1.7, -0.66, 1.425], [1.7, -0.66, 0.6], [1.7, 0.0, 0.6]],
            [[2.6, 0.0, 1.425], [2.6, -0.66, 1.425], [3.1, -0.66, 0.825], [3.1, 0.0, 0.825]],
            [[2.3, 0.0, 2.1], [2.3, -0.25, 2.1], [2.4, -0.25, 2.025], [2.4, 0.0, 2.025]],
            [[2.7, 0.0, 2.4], [2.7, -0.25, 2.4], [3.3, -0.25, 2.4], [3.3, 0.0, 2.4]],
        ],
        [  # Lip
            [[2.7, 0.0, 2.4], [2.7, -0.25, 2.4], [3.3, -0.25, 2.4], [3.3, 0.0, 2.4]],
            [[2.8, 0.0, 2.475], [2.8, -0.25, 2.475], [3.525, -0.25, 2.49375], [3.525, 0.0, 2.49375]],
            [[2.9, 0.0, 2.475], [2.9, -0.15, 2.475], [3.45, -0.15, 2.5125], [3.45, 0.0, 2.5125]],
            [[2.8, 0.0, 2.4], [2.8, -0.15, 2.4], [3.2, -0.15, 2.4], [3.2, 0.0, 2.4]],
        ],
    ]
)


def cubic_forms(net):
    # Convert the two Bernstein bases to powers of u and v.
    basis = np.array([[1, 0, 0, 0], [-3, 3, 0, 0], [3, -6, 3, 0], [-1, 3, -3, 1]])
    powers = basis @ net.transpose(2, 0, 1) @ basis.T
    coefficients = np.zeros((3, 4, 4, 4, 4))
    for i, j in np.ndindex(4, 4):
        k = min(i, j)
        coefficients[:, i - k, j - k, k, 3 - max(i, j)] = powers[:, i, j]
    return AlgebraicSurfaceCollection.from_polynomial(coefficients, degree=3)


def samples(net, scale):
    forms = cubic_forms(net)

    # Bound the spacing by the largest derivative control vector in each direction.
    def count(axis):
        speed = 3 * np.linalg.norm(np.diff(net, axis=axis), axis=-1).max()
        return int(1.6 * scale * speed) + 2

    rows = np.linspace(0, 1, count(0))
    columns = np.linspace(0, 1, count(1))
    for start in range(0, len(rows), 24):
        u, v = np.meshgrid(rows[start : start + 24], columns, indexing="ij")
        q = np.stack((u, v, u * v, np.ones_like(u)), axis=-1).reshape(-1, 1, 4)
        g = forms.gradient(PointCollection(q))
        # Euler's identity gives each coordinate from the same gradient.
        xyz = (g * q).sum(axis=-1) / 3
        du = g[..., 0] + q[..., 1] * g[..., 2]
        dv = g[..., 1] + q[..., 0] * g[..., 2]
        yield xyz, np.cross(du, dv)


def studio(x, y):
    wall = 203 + 1.8 * y - 1.3 * x
    table = 201 + 35 * np.clip((1.3 - y) / 1.9, 0, 1)
    tone = table + (wall - table) * np.clip((y - 1.15) / 0.23, 0, 1)
    tone -= 23 * np.exp(-(((x - 1.7) / 2.1) ** 2) - ((y - 0.20) / 0.16) ** 2)
    # Project the circular contact shadow with the same camera tilt as the pot.
    radius = np.hypot(x, y / 0.073)
    tone -= 92 * np.exp(-((radius / 1.49) ** 12))
    tone -= 16 * np.exp(-((radius / 1.85) ** 4))
    return tone[..., None] + np.array([2, 1, 2])


def porcelain(normal, height):
    n = normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-14)
    n *= np.where(n[:, 1:2] > 0, -1, 1)
    x, y, z = n.T
    light = np.clip(-0.65 * x - 0.48 * y + 0.59 * z, 0, 1)
    tone = 216 + 29 * light + 6 * z - 12 * np.exp(-height / 0.2)
    rgb = tone[:, None] + np.array([1, 0, -2])
    rgb += np.maximum(x, 0)[:, None] * [-18, -10, 17]
    # Rectangular studio windows reflected in the glaze.
    rx, rz = -2 * x * y, -2 * z * y
    for cx, cz, width, tall, strength in [
        (-0.51, 0.69, 0.24, 0.33, 19),
        (0.82, 0.48, 0.028, 0.36, 33),
        (0.695, 0.48, 0.059, 0.33, 24),
    ]:
        window = ((rx - cx + 0.24 * (rz - cz)) / width) ** 8 + ((rz - cz) / tall) ** 8
        rgb += (strength * np.exp(-window) * np.clip(-6 * y - 3.85, 0, 1))[:, None]
    return rgb


def profiles():
    # Keep the patch seams together while matching the taller ceramic silhouette.
    nets = NETS * [1, 1, 1.15]
    nets[0, 1:3, :, 2] = 2.781
    nets[3, 1, :, :2] *= 0.53
    nets[3, 2, :, :2] = nets[3, 3, :, :2] * 1.2
    nets[3, 2, :, 2] += 0.15
    nets[4, 1, :, :2] *= 0.60
    nets[6:8, ..., 2] -= 0.05
    nets[8, :3, :, 2] -= 0.10
    nets[8, 1:3, 2:, 0] += 0.32
    nets[8, 1, :, 0] -= 0.45
    nets[8, 2, :, 0] += 0.05
    nets[8:, ..., 0] *= 0.94
    nets[8:, ..., 2] -= 0.09
    return nets


def render(width=1500, height=1228):
    width, height = width * 2, height * 2
    scale = width / 7.72
    x = (np.arange(width) - width * 0.493) / scale
    y = (height * 0.759 - np.arange(height)) / scale
    image = studio(x[None, :], y[:, None])
    depth = np.full((height, width), -np.inf)
    normals = np.zeros_like(image)
    # Rotate body quadrants and mirror the handle and spout halves.
    for index, net in enumerate(profiles()):
        for p, n in samples(net, scale):
            for turn in range(4 if index < 6 else 2):
                if turn:
                    if index < 6:
                        for a in (p, n):
                            a[:, :2] = np.column_stack((-a[:, 1], a[:, 0]))
                    else:
                        p[:, 1] *= -1
                        n[:, 1] *= -1
                col = np.rint((p[:, 0] - x[0]) * scale).astype(int)
                row = np.rint((y[0] - p[:, 2] - 0.073 * p[:, 1]) * scale).astype(int)
                d = -p[:, 1]
                np.maximum.at(depth, (row, col), d)
                visible = depth[row, col] == d
                normals[row[visible], col[visible]] = n[visible]
    mask = np.isfinite(depth)
    image[mask] = porcelain(normals[mask], y[np.where(mask)[0]] + 0.073 * depth[mask])
    image = image.reshape(height // 2, 2, width // 2, 2, 3).mean(axis=(1, 3))
    return np.clip(image, 0, 255).astype(np.uint8)


def save_png(image):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    h, w, _ = image.shape
    header = struct.pack(">2I5B", w, h, 8, 2, 0, 0, 0)
    rows = b"".join(b"\0" + row.tobytes() for row in image)
    with open("teapot.png", "wb") as file:
        file.write(
            b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
        )


if __name__ == "__main__":
    save_png(render())
