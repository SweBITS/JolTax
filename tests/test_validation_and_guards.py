"""Exhaustive type-guard and input-validation tests across all public JolTree methods."""

import numpy as np
import polars as pl
import pytest

from joltax import JolTree


INVALID_SCALAR_TAXIDS = [
    "562",
    562.0,
    None,
    True,
    False,
    np.bool_(True),
    [562],
    {"id": 562},
]


@pytest.mark.parametrize("bad_id", INVALID_SCALAR_TAXIDS)
def test_scalar_type_guards_all_methods(branching_tree: JolTree, bad_id: object) -> None:
    """Verify every scalar TaxID method rejects strings, floats, None, booleans, and containers."""
    with pytest.raises(TypeError):
        branching_tree.get_name(bad_id)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        branching_tree.get_common_name(bad_id)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        branching_tree.get_rank(bad_id)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        branching_tree.get_lineage(bad_id)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        branching_tree.get_clade(bad_id)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        branching_tree.get_clade_at_rank(bad_id, "species")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        branching_tree.get_lca(bad_id, 561)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        branching_tree.get_lca(561, bad_id)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        branching_tree.get_distance(bad_id, 561)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        branching_tree.get_distance(561, bad_id)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        branching_tree.is_descendant(bad_id, 543)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        branching_tree.is_descendant(562, bad_id)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_rank", [123, None, ["species"], True])
def test_get_clade_at_rank_rejects_non_string_rank(
    branching_tree: JolTree, bad_rank: object
) -> None:
    """Verify get_clade_at_rank validates rank_name as a str."""
    with pytest.raises(TypeError, match="rank_name must be a string"):
        branching_tree.get_clade_at_rank(2, bad_rank)  # type: ignore[arg-type]


INVALID_BATCH_TYPE_INPUTS = [
    {"id": 562},
    {562, 561},
    "562",
    None,
    True,
    [562, True],
    [562, 562.5],
    [562, "562"],
    [562, None],
    (562, False),
    np.array([562.5, 561.0], dtype=np.float64),
    np.array([True, False], dtype=bool),
    np.array(["562", "561"]),
    np.array([562, None], dtype=object),
    pl.Series("id", [562.5, 561.0], dtype=pl.Float64),
    pl.Series("id", [True, False], dtype=pl.Boolean),
    pl.Series("id", ["562", "561"], dtype=pl.String),
    pl.Series("id", [562, None], dtype=pl.Int64),
]


@pytest.mark.parametrize("bad_batch", INVALID_BATCH_TYPE_INPUTS)
def test_batch_and_annotate_type_guards(branching_tree: JolTree, bad_batch: object) -> None:
    """Verify batch methods and annotate reject invalid containers, dtypes, booleans, and nulls."""
    with pytest.raises(TypeError):
        branching_tree.annotate(bad_batch)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        branching_tree.get_lca_batch(bad_batch, [561, 2])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        branching_tree.get_lca_batch([561, 2], bad_batch)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        branching_tree.get_distance_batch(bad_batch, [561, 2])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        branching_tree.get_distance_batch([561, 2], bad_batch)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        branching_tree.is_descendant_batch(bad_batch, 543)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        branching_tree.is_descendant_batch([561, 2], bad_batch)  # type: ignore[arg-type]


def test_batch_rejects_scalar_int_and_invalid_shapes_and_int64_overflow(
    branching_tree: JolTree,
) -> None:
    """Verify batch methods reject bare ints, 2D arrays, mismatched shapes, and >int64 values."""
    # Bare scalar int rejected as first arg to batch methods (only annotate & ancestor_id allow scalars)
    with pytest.raises(TypeError):
        branching_tree.get_lca_batch(562, [561])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        branching_tree.get_distance_batch([561], 562)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        branching_tree.is_descendant_batch(562, 543)  # type: ignore[arg-type]

    # Multidimensional / 0D arrays rejected with ValueError
    arr_2d = np.array([[562, 561]], dtype=np.int32)
    arr_0d = np.array(562, dtype=np.int32)
    with pytest.raises(ValueError, match="1D"):
        branching_tree.annotate(arr_2d)
    with pytest.raises(ValueError, match="1D"):
        branching_tree.annotate(arr_0d)
    with pytest.raises(ValueError, match="1D"):
        branching_tree.get_lca_batch(arr_2d, arr_2d)
    with pytest.raises(ValueError, match="1D"):
        branching_tree.get_distance_batch(arr_2d, arr_2d)
    with pytest.raises(ValueError, match="1D"):
        branching_tree.is_descendant_batch(arr_2d, 543)
    with pytest.raises(ValueError, match="1D"):
        branching_tree.is_descendant_batch([562, 561], arr_2d)

    # Mismatched shapes rejected with ValueError
    with pytest.raises(ValueError, match="same shape"):
        branching_tree.get_lca_batch([562, 561], [562])
    with pytest.raises(ValueError, match="same shape"):
        branching_tree.get_distance_batch([562, 561], [562])
    with pytest.raises(ValueError, match="same shape"):
        branching_tree.is_descendant_batch([562, 561], [543])

    # Values exceeding signed 64-bit integer range raise OverflowError cleanly
    huge_int = 1 << 80
    uint64_overflow = np.array([(1 << 63) + 1], dtype=np.uint64)
    series_u64_overflow = pl.Series("id", [(1 << 63) + 1], dtype=pl.UInt64)
    for overflow_input in (huge_int, [huge_int], uint64_overflow, series_u64_overflow):
        with pytest.raises(OverflowError):
            branching_tree.annotate(overflow_input, strict=False)
