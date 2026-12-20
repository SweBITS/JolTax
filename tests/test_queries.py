"""Tests for JolTree container protocol, scalar queries, clades, and batch LCA/distance."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from joltax import JolTree, TaxIDNotFoundError
from tests.conftest import write_dmp_files


# ------------------------------------------------------------------
# Container Protocol & Introspection
# ------------------------------------------------------------------


def test_container_protocol_and_introspection(branching_tree: JolTree) -> None:
    """Verify len, membership, repr, read-only tax_ids, available_ranks, and summary."""
    assert len(branching_tree) == 31
    assert 562 in branching_tree
    assert np.int64(9606) in branching_tree
    assert 999999 not in branching_tree
    assert -1 not in branching_tree
    assert 9_999_999_999 not in branching_tree
    assert True not in branching_tree  # Booleans must never match TaxID 1
    assert "562" not in branching_tree

    assert "JolTree(" in repr(branching_tree)
    assert "top_rank='domain'" in repr(branching_tree)

    # tax_ids returns a read-only sorted int32 view
    tax_ids = branching_tree.tax_ids
    assert tax_ids.dtype == np.int32
    assert not tax_ids.flags.writeable
    with pytest.raises(ValueError):
        tax_ids[0] = 999

    # available_ranks returns a defensive copy
    ranks = branching_tree.available_ranks
    assert ranks == sorted(ranks)
    assert "species" in ranks and "domain" in ranks
    ranks.append("mutated_rank")
    assert "mutated_rank" not in branching_tree.available_ranks

    summary = branching_tree.summary
    assert summary["node_count"] == 31
    assert summary["top_rank"] == "domain"
    assert summary["max_depth"] == 9
    assert summary["ranks_present"] == len(branching_tree.available_ranks)


# ------------------------------------------------------------------
# Scalar Metadata, Lineage, and Clade Queries
# ------------------------------------------------------------------


def test_scalar_metadata_and_strict_safe_modes(branching_tree: JolTree) -> None:
    """Verify get_name, get_common_name, get_rank, and get_lineage across strict/safe modes."""
    assert branching_tree.get_name(562) == "Escherichia coli"
    assert branching_tree.get_name(np.int64(9606)) == "Homo sapiens"
    assert branching_tree.get_common_name(562) == "E. coli"
    # Valid TaxID without a common name returns None (no error even with strict=True)
    assert branching_tree.get_common_name(2) is None
    assert branching_tree.get_rank(562) == "species"
    assert branching_tree.get_rank(2) == "domain"

    assert branching_tree.get_lineage(1) == [1]
    assert branching_tree.get_lineage(562) == [1, 131567, 2, 1224, 1236, 91347, 543, 561, 562]

    # Missing IDs (including negative and > int32_max) under strict=True vs strict=False
    for missing_id in (999999, -5, 9_999_999_999):
        with pytest.raises(TaxIDNotFoundError):
            branching_tree.get_name(missing_id)
        with pytest.raises(TaxIDNotFoundError):
            branching_tree.get_common_name(missing_id)
        with pytest.raises(TaxIDNotFoundError):
            branching_tree.get_rank(missing_id)
        with pytest.raises(TaxIDNotFoundError):
            branching_tree.get_lineage(missing_id)

        assert branching_tree.get_name(missing_id, strict=False) is None
        assert branching_tree.get_common_name(missing_id, strict=False) is None
        assert branching_tree.get_rank(missing_id, strict=False) is None
        assert branching_tree.get_lineage(missing_id, strict=False) == []


def test_clade_isolation_dfs_preorder_and_rank_filtering(branching_tree: JolTree) -> None:
    """Verify O(k) Euler Tour clade slicing, DFS pre-order, and rank filtering."""
    entero = branching_tree.get_clade(543)
    assert entero[0] == 543
    assert set(entero) == {543, 561, 562, 564, 590, 28901, 59201}
    assert 1239 not in entero  # Sibling phylum excluded
    assert 9606 not in entero  # Other domain excluded

    # Every child appears strictly after its parent in DFS pre-order
    pos = {tid: i for i, tid in enumerate(entero)}
    assert pos[543] < pos[561] < pos[562]
    assert pos[561] < pos[564]
    assert pos[543] < pos[590] < pos[28901] < pos[59201]

    # Leaf clade contains only itself
    assert branching_tree.get_clade(562) == [562]

    # Clade rank filtering stays strictly within the requested clade
    bact_species = branching_tree.get_clade_at_rank(2, "species")
    assert set(bact_species) == {562, 564, 28901, 1423}
    assert branching_tree.get_clade_at_rank(562, "genus") == []
    assert branching_tree.get_clade_at_rank(2, "non_existent_rank") == []

    # Missing root TaxID under strict vs safe mode
    with pytest.raises(TaxIDNotFoundError):
        branching_tree.get_clade(999999)
    with pytest.raises(TaxIDNotFoundError):
        branching_tree.get_clade_at_rank(999999, "species")
    assert branching_tree.get_clade(999999, strict=False) == []
    assert branching_tree.get_clade_at_rank(999999, "species", strict=False) == []


def test_is_descendant_scalar_and_batch(branching_tree: JolTree) -> None:
    """Verify O(1) Euler-interval clade membership (inclusive/exclusive, broadcast/paired, strict/safe)."""
    # Scalar checks: inclusive vs strict descent, siblings, cross-domain, root
    assert branching_tree.is_descendant(562, 543) is True
    assert branching_tree.is_descendant(562, 2) is True
    assert branching_tree.is_descendant(562, 1) is True
    assert branching_tree.is_descendant(562, 562, inclusive=True) is True
    assert branching_tree.is_descendant(562, 562, inclusive=False) is False
    assert branching_tree.is_descendant(562, 543, inclusive=False) is True
    assert branching_tree.is_descendant(543, 562) is False   # Reversed direction
    assert branching_tree.is_descendant(562, 590) is False   # Sibling genus
    assert branching_tree.is_descendant(562, 2759) is False  # Other domain
    assert branching_tree.is_descendant(np.int64(59201), np.int32(543)) is True

    # Missing IDs in either argument under strict=True vs strict=False
    for pair in ((999999, 543), (562, 999999), (999999, 888888)):
        with pytest.raises(TaxIDNotFoundError):
            branching_tree.is_descendant(*pair)
        assert branching_tree.is_descendant(*pair, strict=False) is False

    # Broadcast batch mode must match get_clade() membership across every node in the tree
    all_ids = branching_tree.tax_ids
    for ancestor in (1, 131567, 2, 543, 33154, 2759, 10239, 562):
        clade_set = set(branching_tree.get_clade(ancestor))
        expected_inc = np.array([int(tid) in clade_set for tid in all_ids], dtype=bool)
        expected_exc = np.array(
            [int(tid) in clade_set and int(tid) != ancestor for tid in all_ids], dtype=bool
        )
        assert np.array_equal(branching_tree.is_descendant_batch(all_ids, ancestor), expected_inc)
        assert np.array_equal(
            branching_tree.is_descendant_batch(all_ids, ancestor, inclusive=False), expected_exc
        )

    # All supported container types (list, tuple, int32/int64 ndarray, Polars Series)
    sample = [562, 543, 590, 9606, 2697049]
    exp_entero = np.array([True, True, True, False, False], dtype=bool)
    for container in (
        lambda xs: xs,
        tuple,
        lambda xs: np.array(xs, dtype=np.int32),
        lambda xs: np.array(xs, dtype=np.int64),
        lambda xs: pl.Series("t_id", xs, dtype=pl.Int64),
        lambda xs: pl.Series("t_id", xs, dtype=pl.Int32),
    ):
        mask = branching_tree.is_descendant_batch(container(sample), 543)
        assert mask.dtype == np.bool_
        assert np.array_equal(mask, exp_entero)

    # Paired element-wise ancestor batch (inclusive & exclusive)
    paired_ancs = [543, 543, 543, 33154, 2759]
    assert np.array_equal(
        branching_tree.is_descendant_batch(sample, paired_ancs, inclusive=True),
        [True, True, True, True, False],
    )
    assert np.array_equal(
        branching_tree.is_descendant_batch(sample, paired_ancs, inclusive=False),
        [True, False, True, True, False],
    )

    # Empty batch with valid vs missing scalar ancestor
    assert np.array_equal(branching_tree.is_descendant_batch([], 543), np.array([], dtype=bool))
    assert np.array_equal(branching_tree.is_descendant_batch([], []), np.array([], dtype=bool))
    with pytest.raises(TaxIDNotFoundError):
        branching_tree.is_descendant_batch([], 999999, strict=True)
    assert np.array_equal(
        branching_tree.is_descendant_batch([], 999999, strict=False), np.array([], dtype=bool)
    )

    # Missing IDs and int64 wraparound trap (2^32 + 562) under strict vs safe mode
    wraparound_id = (1 << 32) + 562
    for bad_nodes, bad_anc in (
        ([562, 999999], 543),
        ([562, 561], 999999),
        ([wraparound_id], 543),
        ([562, 9606], [543, 999999]),
    ):
        with pytest.raises(TaxIDNotFoundError):
            branching_tree.is_descendant_batch(bad_nodes, bad_anc, strict=True)

    assert np.array_equal(
        branching_tree.is_descendant_batch(
            np.array([562, 999999, -5, wraparound_id], dtype=np.int64), 543, strict=False
        ),
        [True, False, False, False],
    )
    assert np.array_equal(
        branching_tree.is_descendant_batch([562, 9606], 999999, strict=False),
        [False, False],
    )
    assert np.array_equal(
        branching_tree.is_descendant_batch([562, 9606], [543, 999999], strict=False),
        [True, False],
    )


# ------------------------------------------------------------------
# LCA & Distance (Scalar & Vectorized Batch)
# ------------------------------------------------------------------


def test_lca_and_distance_scalar_and_batch(branching_tree: JolTree) -> None:
    """Verify binary-lifting LCA & distance across branching depths, containers, and int64 IDs."""
    pairs = [
        (562, 562, 562, 0),       # Self
        (562, 1, 1, 8),           # With root
        (562, 564, 561, 2),       # Sibling species
        (562, 59201, 543, 5),     # Unequal-depth cousins
        (562, 1423, 2, 9),        # Cross-phylum
        (562, 9606, 131567, 11),  # Cross-domain (cellular)
        (4932, 9606, 33154, 4),   # Fungi vs Metazoa -> Opisthokonta
        (4932, 3702, 2759, 5),    # Opisthokonta vs Viridiplantae -> Eukaryota
        (9606, 2697049, 1, 7),    # Cellular vs Virus -> root
        (59201, 590, 590, 2),     # Descendant & ancestor
    ]

    for a, b, expected_lca, expected_dist in pairs:
        assert branching_tree.get_lca(a, b) == expected_lca
        assert branching_tree.get_lca(b, a) == expected_lca
        assert branching_tree.get_distance(a, b) == expected_dist
        assert branching_tree.get_distance(b, a) == expected_dist

    # Missing IDs in first, second, or both positions
    for pair in ((999999, 562), (562, 999999), (999999, 888888)):
        with pytest.raises(TaxIDNotFoundError):
            branching_tree.get_lca(*pair)
        with pytest.raises(TaxIDNotFoundError):
            branching_tree.get_distance(*pair)
        assert branching_tree.get_lca(*pair, strict=False) is None
        assert branching_tree.get_distance(*pair, strict=False) is None

    ids1 = [p[0] for p in pairs]
    ids2 = [p[1] for p in pairs]
    exp_lcas = np.array([p[2] for p in pairs], dtype=np.int32)
    exp_dists = np.array([p[3] for p in pairs], dtype=np.int32)

    # Verify list, tuple, int32 ndarray, int64 ndarray, and Polars Series inputs
    for container in (
        lambda xs: xs,
        tuple,
        lambda xs: np.array(xs, dtype=np.int32),
        lambda xs: np.array(xs, dtype=np.int64),
        lambda xs: pl.Series("id", xs, dtype=pl.Int64),
        lambda xs: pl.Series("id", xs, dtype=pl.Int32),
    ):
        assert np.array_equal(branching_tree.get_lca_batch(container(ids1), container(ids2)), exp_lcas)
        assert np.array_equal(
            branching_tree.get_distance_batch(container(ids1), container(ids2)), exp_dists
        )

    # Empty batch on a non-empty tree
    assert len(branching_tree.get_lca_batch([], [])) == 0
    assert len(branching_tree.get_distance_batch(np.array([]), np.array([]))) == 0

    # Strict mode detects missing IDs in either ids1 or ids2 (including int64 wraparound trap 2^32 + 562)
    wraparound_id = (1 << 32) + 562  # 4294967858 wraps to 562 if wrongly cast to int32!
    for bad1, bad2 in (
        ([562, 999999], [561, 2]),
        ([562, 2], [561, 999999]),
        ([wraparound_id], [562]),
        (np.array([wraparound_id], dtype=np.int64), np.array([562], dtype=np.int64)),
    ):
        with pytest.raises(TaxIDNotFoundError):
            branching_tree.get_lca_batch(bad1, bad2, strict=True)
        with pytest.raises(TaxIDNotFoundError):
            branching_tree.get_distance_batch(bad1, bad2, strict=True)

    # Safe mode returns -1 for missing, negative, and >int32_max (no silent wraparound!)
    safe_ids1 = np.array([562, 999999, 562, -5, wraparound_id], dtype=np.int64)
    safe_ids2 = np.array([561, 2, 999999, 562, 562], dtype=np.int64)
    assert np.array_equal(
        branching_tree.get_lca_batch(safe_ids1, safe_ids2, strict=False),
        [561, -1, -1, -1, -1],
    )
    assert np.array_equal(
        branching_tree.get_distance_batch(safe_ids1, safe_ids2, strict=False),
        [1, -1, -1, -1, -1],
    )


# ------------------------------------------------------------------
# Single-Node & Empty Tree Edge Cases
# ------------------------------------------------------------------


def test_single_node_and_empty_tree_queries(tmp_path: Path, empty_tree: JolTree) -> None:
    """Verify single-node (max_depth == 0) and 0-node trees handle all query operations."""
    write_dmp_files(
        tmp_path,
        [(1, 1, "no rank")],
        [(1, "root", "scientific name")],
    )
    single = JolTree(tax_dir=str(tmp_path))
    assert len(single) == 1
    assert 1 in single
    assert single.get_lca(1, 1) == 1
    assert single.get_distance(1, 1) == 0
    assert np.array_equal(single.get_lca_batch([1], [1]), [1])
    assert np.array_equal(single.get_distance_batch([1], [1]), [0])
    assert single.get_clade(1) == [1]
    assert single.get_lineage(1) == [1]
    assert single.is_descendant(1, 1, inclusive=True) is True
    assert single.is_descendant(1, 1, inclusive=False) is False
    assert np.array_equal(single.is_descendant_batch([1], 1), [True])
    assert np.array_equal(single.is_descendant_batch([1], 1, inclusive=False), [False])

    assert len(empty_tree) == 0
    assert 1 not in empty_tree
    assert empty_tree.summary["node_count"] == 0
    assert empty_tree.summary["max_depth"] == 0
    assert empty_tree.get_name(1, strict=False) is None
    assert empty_tree.get_clade(1, strict=False) == []
    assert empty_tree.get_lca(1, 1, strict=False) is None
    assert empty_tree.is_descendant(1, 1, strict=False) is False
    assert len(empty_tree.get_lca_batch([], [])) == 0
    assert np.array_equal(empty_tree.get_lca_batch([1], [1], strict=False), [-1])
    assert np.array_equal(empty_tree.get_distance_batch([1], [1], strict=False), [-1])
    assert np.array_equal(empty_tree.is_descendant_batch([1], 1, strict=False), [False])
    assert np.array_equal(empty_tree.is_descendant_batch([1], [1], strict=False), [False])
