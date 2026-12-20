"""Tests for mass annotation, canonical rank propagation, macro groups, and root types."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from joltax import JolTree, TaxIDNotFoundError
from tests.conftest import write_dmp_files

EXPECTED_DOMAIN_COLUMNS = [
    "t_id",
    "t_macro_group",
    "t_root",
    "t_domain",
    "t_kingdom",
    "t_phylum",
    "t_class",
    "t_order",
    "t_family",
    "t_genus",
    "t_species",
    "t_scientific_name",
    "t_common_name",
    "t_rank",
]


def test_annotate_schema_macro_groups_roots_and_canonical_inheritance(
    branching_tree: JolTree,
) -> None:
    """Verify exact schema, Int64 t_id, all 8 macro groups, root types, and skipped ranks."""
    query_ids = [1, 131567, 2759, 33154, 562, 59201, 1423, 2158, 4932, 9606, 3702, 5820, 5833, 2697049]
    df = branching_tree.annotate(query_ids)

    assert df.columns == EXPECTED_DOMAIN_COLUMNS
    assert df["t_id"].dtype == pl.Int64
    for col in EXPECTED_DOMAIN_COLUMNS[1:]:
        assert df[col].dtype == pl.String

    rows = {row["t_id"]: row for row in df.to_dicts()}

    # Macro groups including eukaryotic trunk cleanup (root, cellular organisms, Eukaryota, Opisthokonta)
    assert rows[1]["t_macro_group"] == "Other"
    assert rows[131567]["t_macro_group"] == "Other"
    assert rows[2759]["t_macro_group"] == "Other"
    assert rows[33154]["t_macro_group"] == "Other"
    assert rows[562]["t_macro_group"] == "Bacteria"
    assert rows[2158]["t_macro_group"] == "Archaea"
    assert rows[4932]["t_macro_group"] == "Fungi"
    assert rows[9606]["t_macro_group"] == "Metazoa"
    assert rows[3702]["t_macro_group"] == "Viridiplantae"
    assert rows[5820]["t_macro_group"] == "Protists"
    assert rows[5833]["t_macro_group"] == "Protists"
    assert rows[2697049]["t_macro_group"] == "Viruses"

    # Root types
    assert rows[1]["t_root"] is None
    assert rows[131567]["t_root"] == "cellular"
    assert rows[562]["t_root"] == "cellular"
    assert rows[9606]["t_root"] == "cellular"
    assert rows[2697049]["t_root"] == "acellular"

    # Common names & canonical rank inheritance across sub-canonical and skipped ranks
    assert rows[9606]["t_common_name"] == "human"
    assert rows[4932]["t_common_name"] == "baker's yeast"
    assert rows[5833]["t_common_name"] is None
    assert rows[59201]["t_species"] == "Salmonella enterica"
    assert rows[59201]["t_rank"] == "subspecies"
    assert rows[1423]["t_phylum"] == "Bacillota"
    assert rows[1423]["t_class"] is None
    assert rows[1423]["t_genus"] == "Bacillus"


def test_annotate_superkingdom_schema(superkingdom_tree: JolTree) -> None:
    """Verify pre-2025 taxonomy uses t_superkingdom instead of t_domain."""
    df = superkingdom_tree.annotate([2, 562])
    assert "t_superkingdom" in df.columns
    assert "t_domain" not in df.columns
    row_bact = df.row(0, named=True)
    assert row_bact["t_superkingdom"] == "Bacteria"
    assert row_bact["t_genus"] is None
    assert row_bact["t_species"] is None


def test_annotate_input_containers_order_and_duplicates(branching_tree: JolTree) -> None:
    """Verify annotate accepts scalars, lists, tuples, arrays, Series, duplicates, and empty input."""
    # Single scalar int and np.integer
    df_scalar = branching_tree.annotate(562)
    assert df_scalar.shape == (1, len(EXPECTED_DOMAIN_COLUMNS))
    assert df_scalar.row(0, named=True)["t_scientific_name"] == "Escherichia coli"
    assert branching_tree.annotate(np.int64(562)).equals(df_scalar)

    # Order and duplicates preserved across all supported batch containers
    ids = [9606, 562, 9606, 2697049]
    expected = branching_tree.annotate(ids)
    assert expected["t_id"].to_list() == ids

    for variant in (
        tuple(ids),
        np.array(ids, dtype=np.int32),
        np.array(ids, dtype=np.int64),
        pl.Series("tax_id", ids, dtype=pl.Int64),
        pl.Series("tax_id", ids, dtype=pl.Int32),
    ):
        assert branching_tree.annotate(variant).equals(expected)

    # Empty input produces 0-row DataFrame with exact schema and dtypes
    empty_df = branching_tree.annotate([])
    assert empty_df.shape == (0, len(EXPECTED_DOMAIN_COLUMNS))
    assert empty_df.columns == EXPECTED_DOMAIN_COLUMNS
    assert empty_df["t_id"].dtype == pl.Int64


def test_annotate_strict_and_safe_nulls_and_int64_no_wraparound(
    branching_tree: JolTree, empty_tree: JolTree
) -> None:
    """Verify strict=False yields null for ALL metadata columns and preserves large Int64 IDs."""
    wraparound_id = (1 << 32) + 562  # Would silently wrap to E. coli (562) under int32 cast!
    large_id = 9_999_999_999

    with pytest.raises(TaxIDNotFoundError):
        branching_tree.annotate([562, 999999], strict=True)
    with pytest.raises(TaxIDNotFoundError):
        branching_tree.annotate(wraparound_id, strict=True)

    df = branching_tree.annotate([562, 999999, -5, large_id, wraparound_id], strict=False)
    assert df["t_id"].dtype == pl.Int64
    assert df["t_id"].to_list() == [562, 999999, -5, large_id, wraparound_id]

    assert df.row(0, named=True)["t_scientific_name"] == "Escherichia coli"
    # Every missing row must have null across ALL metadata columns (including t_rank & t_macro_group)
    for row_idx in (1, 2, 3, 4):
        row = df.row(row_idx, named=True)
        for col in EXPECTED_DOMAIN_COLUMNS[1:]:
            assert row[col] is None, f"Expected None for {col} on missing TaxID {row['t_id']}"

    # Empty tree annotate must never crash with KeyError
    with pytest.raises(TaxIDNotFoundError):
        empty_tree.annotate([1], strict=True)
    empty_safe = empty_tree.annotate([1, large_id], strict=False)
    assert empty_safe.columns == EXPECTED_DOMAIN_COLUMNS
    assert empty_safe["t_id"].to_list() == [1, large_id]
    assert all(empty_safe[col].null_count() == 2 for col in EXPECTED_DOMAIN_COLUMNS[1:])
    assert empty_tree.annotate([]).shape == (0, len(EXPECTED_DOMAIN_COLUMNS))


def test_gtdb_sequential_ids_and_merged_ncbi_gtdb_classification(tmp_path: Path) -> None:
    """Verify standalone GTDB with sequential IDs colliding with NCBI IDs (2, 2157) classifies cleanly."""
    # Standalone GTDB where sequential TaxID 2157 is a bacterial genus, NOT Archaea!
    gtdb_dir = tmp_path / "gtdb_standalone"
    gtdb_dir.mkdir()
    write_dmp_files(
        gtdb_dir,
        [
            (1, 1, "no rank"),
            (2, 1, "domain"),
            (2157, 2, "genus"),      # Collides with NCBI Archaea TaxID!
            (2158, 2157, "species"),
            (5000, 1, "domain"),     # Actual GTDB Archaea
            (5001, 5000, "species"),
        ],
        [
            (1, "root", "scientific name"),
            (2, "d__Bacteria", "scientific name"),
            (2157, "g__Bacillus", "scientific name"),
            (2158, "s__Bacillus subtilis", "scientific name"),
            (5000, "d__Archaea", "scientific name"),
            (5001, "s__Methanobrevibacter", "scientific name"),
        ],
    )
    gtdb_tree = JolTree(tax_dir=str(gtdb_dir))
    rows = {r["t_id"]: r for r in gtdb_tree.annotate([1, 2157, 2158, 5000, 5001]).to_dicts()}
    assert rows[1]["t_macro_group"] == "Other"
    assert rows[1]["t_root"] is None
    assert rows[2157]["t_macro_group"] == "Bacteria"  # NOT hijacked as Archaea!
    assert rows[2158]["t_macro_group"] == "Bacteria"
    assert rows[2158]["t_root"] == "cellular"         # Inferred from cellular domain
    assert rows[5000]["t_macro_group"] == "Archaea"
    assert rows[5001]["t_macro_group"] == "Archaea"
    assert rows[5001]["t_root"] == "cellular"

    # Merged NCBI + GTDB structure (like master_db_2025: 131567 -> 2759, 5000002, 5016879)
    merged_dir = tmp_path / "merged"
    merged_dir.mkdir()
    write_dmp_files(
        merged_dir,
        [
            (1, 1, "no rank"),
            (131567, 1, "cellular root"),
            (10239, 1, "acellular root"),
            (2759, 131567, "domain"),
            (5000002, 131567, "domain"),
            (5000003, 5000002, "species"),
            (5016879, 131567, "domain"),
            (5016880, 5016879, "species"),
            (2697049, 10239, "species"),
        ],
        [
            (1, "root", "scientific name"),
            (131567, "cellular organisms", "scientific name"),
            (10239, "Viruses", "scientific name"),
            (2759, "Eukaryota", "scientific name"),
            (5000002, "d__Archaea", "scientific name"),
            (5000003, "s__Arch sp", "scientific name"),
            (5016879, "d__Bacteria", "scientific name"),
            (5016880, "s__Bact sp", "scientific name"),
            (2697049, "SARS-CoV-2", "scientific name"),
        ],
    )
    merged_tree = JolTree(tax_dir=str(merged_dir))
    mrows = {
        r["t_id"]: r
        for r in merged_tree.annotate([1, 131567, 2759, 5000003, 5016880, 2697049]).to_dicts()
    }
    assert mrows[2759]["t_macro_group"] == "Other"  # Eukaryota domain itself is trunk, even without kingdoms!
    assert mrows[5000003]["t_macro_group"] == "Archaea"
    assert mrows[5000003]["t_root"] == "cellular"
    assert mrows[5016880]["t_macro_group"] == "Bacteria"
    assert mrows[2697049]["t_macro_group"] == "Viruses"
    assert mrows[2697049]["t_root"] == "acellular"


def test_rank_guard_prevents_homonym_genus_misclassification(tmp_path: Path) -> None:
    """Verify a genus named 'Bacteria' (like stick insects) is never treated as domain Bacteria."""
    write_dmp_files(
        tmp_path,
        [
            (1, 1, "no rank"),
            (2759, 1, "domain"),
            (33208, 2759, "kingdom"),
            (629395, 33208, "genus"),    # Stick-insect genus named 'Bacteria'
            (629396, 629395, "species"),
            (5833, 2759, "species"),     # Protist directly under Eukaryota
        ],
        [
            (1, "root", "scientific name"),
            (2759, "Eukaryota", "scientific name"),
            (33208, "Metazoa", "scientific name"),
            (629395, "Bacteria", "scientific name"),
            (629396, "Bacteria ferula", "scientific name"),
            (5833, "Plasmodium falciparum", "scientific name"),
        ],
    )
    tree = JolTree(tax_dir=str(tmp_path))
    rows = {r["t_id"]: r for r in tree.annotate([2759, 629395, 629396, 5833]).to_dicts()}
    assert rows[2759]["t_macro_group"] == "Other"
    assert rows[629395]["t_macro_group"] == "Metazoa"
    assert rows[629396]["t_macro_group"] == "Metazoa"
    assert rows[5833]["t_macro_group"] == "Protists"


def test_vectorized_cache_preparation_is_idempotent(branching_tree: JolTree) -> None:
    """Ensure repeated _prepare_vectorized_caches calls never mutate primary name series."""
    branching_tree._prepare_vectorized_caches()
    branching_tree._prepare_vectorized_caches()
    assert len(branching_tree._scientific_names) == len(branching_tree)
    assert len(branching_tree._common_names) == len(branching_tree)
    assert len(branching_tree._sci_names_lookup) == len(branching_tree) + 1
    assert len(branching_tree._com_names_lookup) == len(branching_tree) + 1
    assert branching_tree.get_name(562) == "Escherichia coli"
