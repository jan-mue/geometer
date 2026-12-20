from __future__ import annotations

from collections.abc import Iterable, Sequence
from numbers import Number
from typing import TYPE_CHECKING, Literal, TypedDict, TypeVar

import numpy as np
from numpy import typing as npt

if TYPE_CHECKING:
    from typing import TypeAlias

IntegerIndex1D: TypeAlias = int | np.int_ | slice | Sequence[int] | Sequence[np.int_] | npt.NDArray[np.int_]
BooleanIndex1D: TypeAlias = bool | np.bool_ | slice | Sequence[bool] | Sequence[np.bool_] | npt.NDArray[np.bool_]
TensorIndex: TypeAlias = IntegerIndex1D | BooleanIndex1D | tuple[IntegerIndex1D, ...] | tuple[BooleanIndex1D, ...]
Shape: TypeAlias = tuple[int, ...]


class NDArrayParameters(TypedDict, total=False):
    dtype: npt.DTypeLike
    copy: bool | None
    order: Literal["K", "A", "C", "F"]
    subok: bool
    ndim: int
    like: npt.ArrayLike


class TensorParameters(NDArrayParameters, total=False):
    covariant: bool | Iterable[int]


class PolytopeParameters(NDArrayParameters, total=False):
    pdim: int


class QuadricParameters(NDArrayParameters, total=False):
    is_dual: bool
    normalize_matrix: bool


NumericalScalarType: TypeAlias = np.number | np.bool_
NumericalDType: TypeAlias = np.dtype[NumericalScalarType]
NumericalArray: TypeAlias = npt.NDArray[NumericalScalarType]
ScalarNumericalArray: TypeAlias = np.ndarray[tuple[()], NumericalDType]
NumericalScalar: TypeAlias = Number | np.number | np.bool_ | ScalarNumericalArray

ShapeT = TypeVar("ShapeT", bound=Shape)
Shape2T = TypeVar("Shape2T", bound=tuple[int, int, *tuple[int, ...]])
Shape3T = TypeVar("Shape3T", bound=tuple[int, int, int, *tuple[int, ...]])
DTypeT = TypeVar("DTypeT", bound=NumericalDType)
ScalarT = TypeVar("ScalarT", bound=np.number)
