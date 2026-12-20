"""Input validation and type coercion guards for public JolTree APIs.

Provides strict, zero-ambiguity validation for scalar TaxIDs, rank names,
and batch TaxID inputs (lists, tuples, NumPy arrays, and Polars Series).
In particular, booleans, floats, strings, nulls, and multidimensional arrays
are rejected explicitly rather than silently coerced, and 64-bit integer
TaxIDs are preserved without int32 wraparound.
"""

from typing import Any

import numpy as np
import polars as pl

from .constants import INT64_MAX, INT64_MIN


def is_valid_int_scalar(value: Any) -> bool:
    """Checks whether a scalar value is an integer (excluding booleans).

    In Python ``bool`` subclasses ``int`` (and ``np.bool_`` behaves similarly in
    some checks), so booleans must be excluded explicitly to prevent ``True``
    from silently querying TaxID 1.

    Args:
        value : Arbitrary Python object to inspect.

    Returns:
        True if ``value`` is a Python ``int`` or ``np.integer`` (not a boolean),
        False otherwise.
    """
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def validate_tax_id(tax_id: Any, param_name: str = "tax_id") -> int:
    """Validates that a scalar TaxID argument is a non-boolean integer.

    Args:
        tax_id     : Candidate scalar TaxID supplied by the caller.
        param_name : Parameter name included in the error message on failure.

    Returns:
        The validated TaxID converted to a standard Python ``int``.

    Raises:
        TypeError : If ``tax_id`` is not an integer or is a boolean.
    """
    if not is_valid_int_scalar(tax_id):
        raise TypeError(f"{param_name} must be an integer, got {type(tax_id).__name__}")
    return int(tax_id)


def validate_rank_name(rank_name: Any) -> str:
    """Validates that a taxonomic rank name argument is a string.

    Args:
        rank_name : Candidate rank name supplied by the caller.

    Returns:
        The validated rank name string.

    Raises:
        TypeError : If ``rank_name`` is not a ``str``.
    """
    if not isinstance(rank_name, str):
        raise TypeError(f"rank_name must be a string, got {type(rank_name).__name__}")
    return rank_name


def coerce_tax_id_array(
    tax_ids: Any,
    param_name: str = "tax_ids",
    *,
    allow_scalar: bool = False,
) -> np.ndarray:
    """Validates and converts a TaxID batch (or optional scalar) into a 1D integer array.

    Accepts ``list``, ``tuple``, 1D integer ``np.ndarray``, and non-null integer
    ``pl.Series`` (plus a single scalar integer when ``allow_scalar=True``).
    Existing 1D ``np.int32`` arrays and ``pl.Int32`` Series are kept as ``np.int32``
    for zero-overhead binary-search lookup; all other integer inputs are converted
    to ``np.int64`` so out-of-int32 TaxIDs never overflow or wrap around silently.

    Args:
        tax_ids      : Input TaxID sequence, array, Series, or scalar integer.
        param_name   : Parameter name included in raised error messages.
        allow_scalar : If True, also accept a single integer TaxID and wrap it
                       into a 1-element array.

    Returns:
        A 1D NumPy array of dtype ``np.int32`` or ``np.int64``.

    Raises:
        TypeError     : If the container type or any element/dtype is not an
                        integer (including booleans, floats, strings, or nulls).
        ValueError    : If a NumPy array is not 1-dimensional.
        OverflowError : If an integer value exceeds the signed 64-bit range.
    """
    if allow_scalar and is_valid_int_scalar(tax_ids):
        scalar_val = int(tax_ids)
        if scalar_val < INT64_MIN or scalar_val > INT64_MAX:
            raise OverflowError(
                f"{param_name} value {scalar_val} is outside the 64-bit signed integer range."
            )
        return np.array([scalar_val], dtype=np.int64)

    if isinstance(tax_ids, np.ndarray):
        return _coerce_numpy_array(tax_ids, param_name)

    if isinstance(tax_ids, pl.Series):
        return _coerce_polars_series(tax_ids, param_name)

    if isinstance(tax_ids, (list, tuple)):
        return _coerce_python_sequence(tax_ids, param_name)

    accepted = (
        "an integer, list, tuple, 1D numpy array, or Polars Series"
        if allow_scalar
        else "a list, tuple, 1D numpy array, or Polars Series"
    )
    raise TypeError(f"{param_name} must be {accepted}, got {type(tax_ids).__name__}")


def _coerce_numpy_array(arr: np.ndarray, param_name: str) -> np.ndarray:
    """Validates a NumPy array of TaxIDs and returns a 1D int32 or int64 view/copy."""
    if arr.ndim != 1:
        raise ValueError(
            f"{param_name} must be a 1D array, got {arr.ndim}D array with shape {arr.shape}."
        )

    # Allow empty default-created np.array([]) (which NumPy types as float64),
    # while still rejecting explicitly non-numeric empty arrays like bool or str.
    if arr.size == 0:
        if np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.float64:
            return np.array([], dtype=np.int64)
        raise TypeError(
            f"{param_name} must have an integer dtype, got {arr.dtype}."
        )

    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(
            f"{param_name} must have an integer dtype, got {arr.dtype}."
        )

    # Preserve int32 zero-copy so _get_indices can take the direct int32 searchsorted path.
    if arr.dtype == np.int32 or arr.dtype == np.int64:
        return arr

    if arr.dtype == np.uint64 and np.any(arr > INT64_MAX):
        raise OverflowError(
            f"{param_name} contains uint64 values exceeding the 64-bit signed integer range."
        )

    return arr.astype(np.int64, copy=False)


def _coerce_polars_series(series: pl.Series, param_name: str) -> np.ndarray:
    """Validates a Polars Series of TaxIDs and converts it to a 1D int32 or int64 array."""
    if len(series) == 0:
        if series.dtype.is_integer() or series.dtype in (pl.Null, pl.Float64):
            return np.array([], dtype=np.int64)
        raise TypeError(
            f"{param_name} must have an integer Polars dtype, got {series.dtype}."
        )

    if not series.dtype.is_integer():
        raise TypeError(
            f"{param_name} must have an integer Polars dtype, got {series.dtype}."
        )

    if series.null_count() > 0:
        raise TypeError(
            f"{param_name} contains null values; all TaxIDs must be non-null integers."
        )

    if series.dtype == pl.UInt64:
        max_val = series.max()
        if max_val is not None and max_val > INT64_MAX:
            raise OverflowError(
                f"{param_name} contains UInt64 values exceeding the 64-bit signed integer range."
            )

    if series.dtype == pl.Int32:
        return series.to_numpy()

    return series.cast(pl.Int64).to_numpy()


def _coerce_python_sequence(seq: list | tuple, param_name: str) -> np.ndarray:
    """Validates a Python list or tuple of integer TaxIDs and converts to int64."""
    if len(seq) == 0:
        return np.array([], dtype=np.int64)

    # Collecting element types via map(type, ...) runs in a tight C loop in CPython.
    # For the common case of a homogeneous list of Python ints, this validates every
    # element (rejecting booleans, floats, strings, None, and nested sequences) in ~2ms/100k.
    element_types = set(map(type, seq))
    if element_types != {int}:
        for elem_type in element_types:
            if not issubclass(elem_type, (int, np.integer)) or issubclass(
                elem_type, (bool, np.bool_)
            ):
                raise TypeError(
                    f"All elements of {param_name} must be integers, got {elem_type.__name__}."
                )

    try:
        arr = np.asarray(seq, dtype=np.int64)
    except OverflowError as exc:
        raise OverflowError(
            f"{param_name} contains an integer outside the 64-bit signed integer range."
        ) from exc

    if arr.ndim != 1:
        raise ValueError(
            f"{param_name} must be a 1D sequence, got {arr.ndim}D shape {arr.shape}."
        )
    return arr
