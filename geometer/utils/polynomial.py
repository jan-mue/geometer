from __future__ import annotations

from itertools import combinations_with_replacement
from math import comb

import numpy as np
import numpy.typing as npt

from geometer.exceptions import IncidenceError
from geometer.utils.math import null_space


def polyval(x: npt.ArrayLike, c: npt.ArrayLike) -> np.ndarray:
    """Evaluate a multivariate polynomial, with one ascending power axis per coordinate."""
    points, coefficients = np.asarray(x), np.asarray(c)
    if points.shape[-1] != coefficients.ndim:
        raise ValueError("Dimension of point and polynomial do not match.")
    for i, coordinate in enumerate(np.moveaxis(points, -1, 0)):
        coefficients = np.polynomial.polynomial.polyval(coordinate, coefficients, tensor=i == 0)
    return np.asarray(coefficients)


def _powers(n: int, degree: int) -> np.ndarray:
    return np.array([np.bincount(term, minlength=n) for term in combinations_with_replacement(range(n), degree)])


def _indices(n: int, degree: int) -> tuple[np.ndarray, np.ndarray]:
    # Group ordered tensor indices by the monomial they represent.
    indices = np.indices((n,) * degree).reshape(degree, -1)
    powers = np.stack([(indices == i).sum(axis=0) for i in range(n)])
    unique, inverse = np.unique(powers, axis=1, return_inverse=True)
    return unique, inverse.reshape(-1)


def polynomial_to_tensor(c: npt.ArrayLike, n: int, degree: int | None = None) -> np.ndarray:
    """Homogenize the last n power axes and distribute each coefficient over its permutations."""
    a = np.asarray(c)
    if a.ndim < n:
        raise ValueError(f"Expected {n} polynomial variables.")
    terms = np.argwhere(np.any(a != 0, axis=tuple(range(a.ndim - n))))
    orders = terms.sum(axis=1)
    if degree is None:
        degree = int(orders.max(initial=0))
    if degree < 1 or np.any(orders > degree):
        raise ValueError("Expected a positive degree at least as large as the polynomial degree.")
    c_h = np.zeros((*a.shape[:-n], *((degree + 1,) * n)), dtype=a.dtype)
    for term, order in zip(terms, orders, strict=True):
        exponent = term.copy()
        exponent[-1] += degree - order
        c_h[(..., *exponent)] += a[(..., *term)]
    powers, inverse = _indices(n, degree)
    values = c_h[(..., *powers)] / np.bincount(inverse)
    return values[..., inverse].reshape(*a.shape[:-n], *((n,) * degree))


def tensor_to_polynomial(array: npt.ArrayLike, degree: int) -> np.ndarray:
    """Recover homogeneous power coefficients from a symmetric tensor or batch."""
    a = np.asarray(array)
    n = a.shape[-1]
    powers, inverse = _indices(n, degree)
    c = np.zeros((*a.shape[:-degree], *((degree + 1,) * n)), dtype=a.dtype)
    _, first, counts = np.unique(inverse, return_index=True, return_counts=True)
    c[(..., *powers)] = a.reshape(*a.shape[:-degree], -1)[..., first] * counts
    return c


def _weights(m: int, n: int) -> np.ndarray:
    return np.outer([float(comb(m, i)) for i in range(m + 1)], [float(comb(n, j)) for j in range(n + 1)])


def bernstein_product(a: npt.ArrayLike, b: npt.ArrayLike) -> np.ndarray:
    """Multiply bivariate Bernstein polynomials, broadcasting leading batch axes."""
    x, y = np.asarray(a), np.asarray(b)
    m, n = x.shape[-2:]
    p, q = y.shape[-2:]
    x = x * _weights(m - 1, n - 1)
    y = y * _weights(p - 1, q - 1)
    shape = np.broadcast_shapes(x.shape[:-2], y.shape[:-2])
    result = np.zeros((*shape, m + p - 1, n + q - 1), dtype=np.result_type(x, y))
    for i, j in np.ndindex(m, n):
        result[..., i : i + p, j : j + q] += x[..., i, j, None, None] * y
    result /= _weights(m + p - 2, n + q - 2)
    return result


def implicitization_matrix(control: npt.ArrayLike, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Return Bernstein coefficients of substituted monomials and their exponents.

    The last axes are (m+1, n+1, 4) for homogeneous surface control
    points or (n+1, 3) for homogeneous plane curve control points.
    """
    p = np.asarray(control)
    if p.ndim < 2 or degree < 1:
        raise ValueError("Expected control points and a positive degree.")
    n = p.shape[-1]
    if n == 3:
        p = p[..., None, :, :]
    elif n != 4 or p.ndim < 3:
        raise ValueError("Expected homogeneous control points in two or three dimensions.")
    # Each monomial is a coordinate times one monomial of the previous degree.
    # Multiply all columns together in a batch and keep only the latest layer.
    coordinates = np.moveaxis(p, -1, -3)
    columns = coordinates
    powers = _powers(n, 1)
    for d in range(2, degree + 1):
        previous = {tuple(term): i for i, term in enumerate(powers)}
        powers = _powers(n, d)
        factors = np.argmax(powers, axis=-1)
        rest = powers - np.eye(n, dtype=int)[factors]
        indices = [previous[tuple(term)] for term in rest]
        columns = bernstein_product(coordinates[..., factors, :, :], columns[..., indices, :, :])
    return columns.reshape(*columns.shape[:-2], -1).swapaxes(-1, -2), powers


def implicitize(control: npt.ArrayLike, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Return exponent tuples and a basis for the degree-d relations on homogeneous control points."""
    matrix, powers = implicitization_matrix(control, degree)
    # Thin QR avoids building a square matrix of left singular vectors for large grids.
    return powers, null_space(np.linalg.qr(matrix, mode="r"))


def approximate_implicitize(control: npt.ArrayLike, degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exponents, a unit coefficient vector and its Bernstein residual norm.

    The residual measures coefficient error, not geometric distance.
    """
    matrix, powers = implicitization_matrix(control, degree)
    _, _, vh = np.linalg.svd(matrix, full_matrices=matrix.shape[-2] < matrix.shape[-1])
    coefficients = vh[..., -1, :].conj()
    residual = np.linalg.norm(matrix @ coefficients[..., None], axis=(-2, -1))
    return powers, coefficients, residual


def homogeneous_control(control: npt.ArrayLike, n: int) -> np.ndarray:
    """Validate Cartesian or weighted homogeneous control points and return homogeneous coordinates."""
    p = np.asarray(control)
    if p.ndim < n - 1 or p.shape[-1] not in (n - 1, n) or min(p.shape[1 - n : -1]) < 2:
        raise ValueError("Expected at least two control points per parameter.")
    if p.shape[-1] == n - 1:
        p = np.concatenate((p, np.ones_like(p[..., :1])), axis=-1)
    return p


def coefficients_to_tensor(indices: npt.ArrayLike, coefficients: npt.ArrayLike) -> np.ndarray:
    """Expand homogeneous monomial coefficients to a dense symmetric tensor."""
    powers, values = np.asarray(indices), np.asarray(coefficients)
    degree = int(powers[0].sum())
    n = powers.shape[-1]
    if np.any(powers < 0) or not np.all(powers.sum(axis=1) == degree):
        raise ValueError("Expected homogeneous monomials.")
    c = np.zeros((*values.shape[:-1], *((degree + 1,) * n)), dtype=values.dtype)
    c[(..., *powers.T)] = values
    return polynomial_to_tensor(c, n, degree)


def intersect_curves(f: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Intersect homogeneous ternary forms using the Macaulay null space.

    At degree m+n-1 the multiples of the equations span the ideal in that
    degree. The kernel consists of evaluations at the mn intersections
    (and derivative functionals for multiple points).
    """
    m, n = f.shape[-1] - 1, g.shape[-1] - 1
    degree = m + n - 1
    powers = _powers(3, degree)
    index = np.empty((degree + 1,) * 3, dtype=int)
    index[tuple(powers.T)] = np.arange(len(powers))

    def multiples(c: np.ndarray, order: int) -> np.ndarray:
        terms = _powers(3, order)
        shifts = _powers(3, degree - order)
        columns = index[tuple(np.moveaxis(shifts[:, None] + terms, -1, 0))]
        rows = np.zeros((*c.shape[:-3], len(shifts), len(powers)), dtype=c.dtype)
        rows[..., np.arange(len(shifts))[:, None], columns] = c[(..., *terms.T)][..., None, :]
        return rows

    batch = np.broadcast_shapes(f.shape[:-3], g.shape[:-3])
    a, b = multiples(f, m), multiples(g, n)
    matrix = np.concatenate([np.broadcast_to(x, (*batch, *x.shape[-2:])) for x in (a, b)], axis=-2)
    kernel = null_space(matrix)
    if kernel.shape[-1] != m * n:
        raise IncidenceError("The curves have a common component.")

    # For an evaluation vector, the three shifted blocks are proportional
    # to x, y and w. Use two generic linear forms to separate the points
    # without excluding intersections at infinity.
    lower = _powers(3, degree - 1)
    blocks = np.stack([kernel[..., index[tuple((lower + e).T)], :] for e in np.eye(3, dtype=int)], axis=-3)
    forms = np.random.default_rng(0).normal(size=(2, 3))
    base, target = np.einsum("ij,...jkl->i...kl", forms, blocks)
    _, vectors = np.linalg.eig(np.linalg.pinv(base) @ target)
    values = blocks @ vectors[..., None, :, :]
    coordinates = np.einsum("...ij,...kij->...jk", (base @ vectors).conj(), values)
    return np.real_if_close(coordinates / np.linalg.norm(coordinates, axis=-1, keepdims=True))
