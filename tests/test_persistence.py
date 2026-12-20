"""Tests for binary cache persistence, version checks, stale cleanup, and load validation."""

import json
from pathlib import Path

import numpy as np
import pytest

from joltax import JolTree, TaxonomyIntegrityError
from tests.conftest import write_dmp_files


def test_save_load_full_parity(branching_tree: JolTree, tmp_path: Path) -> None:
    """Verify v0.6.0 save/load layout and complete query/annotation parity."""
    cache_dir = tmp_path / "branching_cache"
    branching_tree.save(str(cache_dir))

    assert (cache_dir / "metadata.json").exists()
    assert (cache_dir / "names.ipc").exists()
    assert (cache_dir / "euler_order.npy").exists()
    assert not (cache_dir / "metadata.pkl").exists()
    assert not (cache_dir / "scientific_names.ipc").exists()
    assert not (cache_dir / "common_names.ipc").exists()

    reloaded = JolTree.load(str(cache_dir))
    all_ids = branching_tree.tax_ids

    assert len(reloaded) == len(branching_tree)
    assert reloaded.top_rank == branching_tree.top_rank
    assert reloaded.summary == branching_tree.summary
    assert reloaded.annotate(all_ids).equals(branching_tree.annotate(all_ids))
    assert reloaded.get_clade(2) == branching_tree.get_clade(2)
    assert reloaded.get_clade_at_rank(2, "species") == branching_tree.get_clade_at_rank(
        2, "species"
    )
    assert np.array_equal(
        reloaded.get_lca_batch([562, 4932, 9606], [59201, 9606, 2697049]),
        branching_tree.get_lca_batch([562, 4932, 9606], [59201, 9606, 2697049]),
    )
    assert np.array_equal(
        reloaded.get_distance_batch([562, 4932, 9606], [59201, 9606, 2697049]),
        branching_tree.get_distance_batch([562, 4932, 9606], [59201, 9606, 2697049]),
    )


def test_save_load_empty_single_and_zero_taxid_trees(
    tmp_path: Path, empty_tree: JolTree
) -> None:
    """Verify roundtrip save/load for empty, single-node, and non-zero _root_idx trees."""
    # Empty tree
    empty_dir = tmp_path / "empty_cache"
    empty_tree.save(str(empty_dir))
    reloaded_empty = JolTree.load(str(empty_dir))
    assert len(reloaded_empty) == 0
    assert reloaded_empty.annotate([1], strict=False).height == 1

    # Tree containing TaxID 0 (root TaxID 1 sits at internal index 1)
    zero_src = tmp_path / "zero_src"
    zero_src.mkdir()
    write_dmp_files(
        zero_src,
        [(0, 1, "no rank"), (1, 1, "no rank"), (2, 1, "domain")],
        [(0, "unclassified", "scientific name"), (1, "root", "scientific name"), (2, "Bacteria", "scientific name")],
    )
    zero_tree = JolTree(tax_dir=str(zero_src))
    zero_cache = tmp_path / "zero_cache"
    zero_tree.save(str(zero_cache))
    reloaded_zero = JolTree.load(str(zero_cache))
    assert reloaded_zero._root_idx == 1
    assert reloaded_zero.get_lineage(0) == [1, 0]
    assert reloaded_zero.get_lca(0, 2) == 1


def test_save_over_existing_cache_cleans_stale_canonical_maps(
    superkingdom_tree: JolTree, branching_tree: JolTree, tmp_path: Path
) -> None:
    """Verify overwriting a superkingdom cache with a domain tree removes stale superkingdom.npy."""
    cache_dir = tmp_path / "reused_cache"
    superkingdom_tree.save(str(cache_dir))
    assert (cache_dir / "canonical_maps" / "superkingdom.npy").exists()

    branching_tree.save(str(cache_dir))
    assert (cache_dir / "canonical_maps" / "domain.npy").exists()
    assert not (cache_dir / "canonical_maps" / "superkingdom.npy").exists()

    reloaded = JolTree.load(str(cache_dir))
    assert reloaded.top_rank == "domain"
    assert "superkingdom" not in reloaded._canonical_maps


def test_load_version_and_legacy_pickle_rejection(
    branching_tree: JolTree, tmp_path: Path
) -> None:
    """Verify incompatible cache versions and legacy pickle metadata raise RuntimeError."""
    # Legacy pickle metadata without metadata.json
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    (legacy_dir / "metadata.pkl").write_bytes(b"not even valid pickle bytes")
    with pytest.raises(RuntimeError, match="legacy pickle metadata"):
        JolTree.load(str(legacy_dir))

    # Outdated and malformed package_version in metadata.json
    cache_dir = tmp_path / "old_version"
    branching_tree.save(str(cache_dir))
    meta_path = cache_dir / "metadata.json"

    for bad_version in ("0.5.0", "0.4.0", "not-a-version"):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["provenance"]["package_version"] = bad_version
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        with pytest.raises(RuntimeError, match="Incompatible taxonomy cache"):
            JolTree.load(str(cache_dir))


def test_load_missing_and_corrupt_files_detected(
    branching_tree: JolTree, tmp_path: Path
) -> None:
    """Verify load() validates missing files, corrupt JSON, shape mismatches, and bad root."""
    with pytest.raises(FileNotFoundError):
        JolTree.load(str(tmp_path / "nonexistent_cache"))

    # Missing required array file
    missing_arr_dir = tmp_path / "missing_arr"
    branching_tree.save(str(missing_arr_dir))
    (missing_arr_dir / "parents.npy").unlink()
    with pytest.raises(FileNotFoundError, match="parents.npy"):
        JolTree.load(str(missing_arr_dir))

    # Missing names.ipc
    missing_names_dir = tmp_path / "missing_names"
    branching_tree.save(str(missing_names_dir))
    (missing_names_dir / "names.ipc").unlink()
    with pytest.raises(FileNotFoundError, match="names.ipc"):
        JolTree.load(str(missing_names_dir))

    # Missing canonical map
    missing_cmap_dir = tmp_path / "missing_cmap"
    branching_tree.save(str(missing_cmap_dir))
    (missing_cmap_dir / "canonical_maps" / "species.npy").unlink()
    with pytest.raises(FileNotFoundError, match="species.npy"):
        JolTree.load(str(missing_cmap_dir))

    # Corrupt JSON metadata
    bad_json_dir = tmp_path / "bad_json"
    branching_tree.save(str(bad_json_dir))
    (bad_json_dir / "metadata.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(TaxonomyIntegrityError, match="Corrupt taxonomy cache metadata"):
        JolTree.load(str(bad_json_dir))

    # Length mismatch in parents.npy
    bad_len_dir = tmp_path / "bad_len"
    branching_tree.save(str(bad_len_dir))
    np.save(bad_len_dir / "parents.npy", np.array([0, 1], dtype=np.int32))
    with pytest.raises(TaxonomyIntegrityError, match="length mismatch"):
        JolTree.load(str(bad_len_dir))

    # Missing root TaxID 1 in index_to_id.npy
    no_root_dir = tmp_path / "no_root"
    branching_tree.save(str(no_root_dir))
    shifted_ids = branching_tree.tax_ids.copy()
    shifted_ids[0] = 2  # Overwrite TaxID 1
    # Keep strictly ascending so root check triggers specifically
    shifted_ids = np.arange(10, 10 + len(branching_tree), dtype=np.int32)
    np.save(no_root_dir / "index_to_id.npy", shifted_ids)
    with pytest.raises(TaxonomyIntegrityError, match="TaxID 1 \\(root\\) is missing"):
        JolTree.load(str(no_root_dir))

    # Out-of-range parent index in parents.npy
    bad_parent_dir = tmp_path / "bad_parent"
    branching_tree.save(str(bad_parent_dir))
    corrupt_parents = np.full(len(branching_tree), 9999, dtype=np.int32)
    np.save(bad_parent_dir / "parents.npy", corrupt_parents)
    with pytest.raises(TaxonomyIntegrityError, match="out-of-range node indices"):
        JolTree.load(str(bad_parent_dir))
