import json
import os
import sys
import pytest
import numpy as np
import polars as pl
import shutil
import tempfile

# Add the project root to sys.path to ensure joltax is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from joltax.joltree import JolTree
from joltax.exceptions import TaxIDNotFoundError

@pytest.fixture(scope="module")
def taxonomy_data():
    return {
        "names": 'tests/data/names.dmp',
        "nodes": 'tests/data/nodes.dmp',
        "dir": 'tests/data/'
    }

@pytest.fixture(scope="module")
def tree(taxonomy_data):
    if not os.path.exists(taxonomy_data["names"]):
        pytest.fail(f"Missing test data: {taxonomy_data['names']}")
    return JolTree(nodes=taxonomy_data["nodes"], names=taxonomy_data["names"])

def test_directory_init(taxonomy_data, tree):
    """Test initializing JolTree by passing a directory."""
    new_tree = JolTree(tax_dir=taxonomy_data["dir"])
    assert new_tree.get_lineage(562) == tree.get_lineage(562)

def test_missing_files_error():
    """Test that FileNotFoundError is raised when files are missing."""
    with pytest.raises(FileNotFoundError):
        JolTree(nodes='non_existent_nodes.dmp', names='non_existent_names.dmp')
    
    with tempfile.TemporaryDirectory() as tmp_dir:
        with pytest.raises(FileNotFoundError):
            JolTree(tax_dir=tmp_dir)

def test_lca_batch(tree):
    """Test vectorized LCA batch calculation."""
    ids1 = [562, 562, 2, 1]
    ids2 = [561, 2, 562, 1]
    expected = [561, 2, 2, 1]
    
    results = tree.get_lca_batch(ids1, ids2)
    assert np.array_equal(results, expected)
    
    # Test with NumPy arrays
    results_np = tree.get_lca_batch(np.array(ids1), np.array(ids2))
    assert np.array_equal(results_np, expected)

def test_distance_batch(tree):
    """Test vectorized distance batch calculation."""
    ids1 = [562, 562]
    ids2 = [561, 2]
    expected = [1, 6]
    
    results = tree.get_distance_batch(ids1, ids2)
    assert np.array_equal(results, expected)

def test_get_clade_at_rank(tree):
    """Test get_clade_at_rank with valid and invalid ranks."""
    # 2 (Bacteria) has 562 (species)
    species_in_bacteria = tree.get_clade_at_rank(2, 'species')
    assert 562 in species_in_bacteria
    
    # Test invalid rank
    assert tree.get_clade_at_rank(2, 'non_existent_rank') == []
    
    # Test node with no descendants at that rank
    assert tree.get_clade_at_rank(562, 'genus') == []

def test_get_indices(tree):
    """Test vectorized index lookup with valid, invalid, and out-of-int32-range IDs."""
    ids = np.array([1, 562, 999999, -5, 9_999_999_999], dtype=np.int64)
    indices = tree._get_indices(ids)
    assert len(indices) == 5
    assert indices[0] != -1
    assert indices[1] != -1
    assert indices[2] == -1
    assert indices[3] == -1
    assert indices[4] == -1

    # Scalar _get_index must handle negative and >int32_max cleanly without OverflowError
    assert tree._get_index(-1) == -1
    assert tree._get_index(9_999_999_999) == -1
    assert tree.get_name(9_999_999_999, strict=False) is None

def test_lca_special_cases(tree):
    """Test LCA with root, same node, and missing nodes."""
    # LCA of node and itself
    assert tree.get_lca(562, 562) == 562
    # LCA with root
    assert tree.get_lca(562, 1) == 1

def test_annotate_missing_ranks(tree):
    """Test mass annotation when nodes are missing certain canonical ranks."""
    # 2 (Bacteria) is a superkingdom, so it should have None for kingdom, phylum, etc.
    df = tree.annotate([2])
    row = df.row(0, named=True)
    assert row['t_superkingdom'] == 'Bacteria'
    assert row['t_genus'] is None
    assert row['t_species'] is None

def test_vectorized_cache_idempotency(tree):
    """Ensure _prepare_vectorized_caches can be called multiple times without mutating metadata series."""
    tree._prepare_vectorized_caches()
    tree._prepare_vectorized_caches()
    # Metadata series must not grow on repeated calls
    assert len(tree._scientific_names) == len(tree._index_to_id)
    assert len(tree._common_names) == len(tree._index_to_id)
    assert len(tree._sci_names_lookup) == len(tree._index_to_id) + 1
    assert len(tree._com_names_lookup) == len(tree._index_to_id) + 1
    # Should still work
    assert tree.get_name(562) == 'Escherichia coli'

def test_lineage(tree):
    # 562 (E. coli) -> 561 (Escherichia) -> 543 -> 91347 -> 1236 -> 1224 -> 2 -> 1
    lineage = tree.get_lineage(562)
    expected = [1, 2, 1224, 1236, 91347, 543, 561, 562]
    assert lineage == expected

def test_clade(tree):
    # Clade of 561 (genus) should contain 561 and 562 (species)
    clade = tree.get_clade(561)
    assert 561 in clade
    assert 562 in clade
    assert len(clade) == 2

def test_lca(tree):
    # LCA of 562 and 561 is 561
    assert tree.get_lca(562, 561) == 561
    
    # LCA of 562 and 2 (Bacteria) is 2
    assert tree.get_lca(562, 2) == 2

def test_distance(tree):
    # 562 to 561 is 1 step
    assert tree.get_distance(562, 561) == 1
    # 562 to 2 is 6 steps
    assert tree.get_distance(562, 2) == 6

def test_get_name_and_rank(tree):
    assert tree.get_name(562) == 'Escherichia coli'
    assert tree.get_rank(562) == 'species'
    assert tree.get_name(2) == 'Bacteria'
    assert tree.get_rank(2) == 'superkingdom'

def test_annotate(tree):
    tax_ids = [562, 561, 2]
    df = tree.annotate(tax_ids)
    assert isinstance(df, pl.DataFrame)
    assert len(df) == 3
    assert 't_species' in df.columns
    assert 't_genus' in df.columns
    
    # Check first row (562)
    row0 = df.row(0, named=True)
    assert row0['t_species'] == 'Escherichia coli'
    assert row0['t_genus'] == 'Escherichia'
    assert row0['t_scientific_name'] == 'Escherichia coli'

def test_annotate_single_id(tree):
    """Test that annotate handles a single integer correctly."""
    df = tree.annotate(562)
    assert isinstance(df, pl.DataFrame)
    assert len(df) == 1
    assert df.row(0, named=True)['t_scientific_name'] == 'Escherichia coli'

def test_tree_helpers(tree):
    """Test the available_ranks and summary properties."""
    ranks = tree.available_ranks
    assert 'species' in ranks
    assert 'genus' in ranks
    
    summary = tree.summary
    assert summary['node_count'] == 8
    assert summary['top_rank'] == 'superkingdom'
    assert isinstance(summary['max_depth'], int)

def test_save_load(tree):
    cache_dir = os.path.join(tempfile.gettempdir(), 'cache_test_pytest')
    if os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)
        
    tree.save(cache_dir)
    assert not os.path.exists(os.path.join(cache_dir, "search_index.ipc"))
    new_tree = JolTree.load(cache_dir)
    
    assert new_tree.get_lineage(562) == tree.get_lineage(562)
    assert new_tree.get_name(562) == 'Escherichia coli'
    assert new_tree.annotate([562, 561, 2]).equals(tree.annotate([562, 561, 2]))
    
    shutil.rmtree(cache_dir)

def test_version_validation(tree):
    cache_dir = os.path.join(tempfile.gettempdir(), 'version_test_pytest')
    if os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)
        
    tree.save(cache_dir)
    
    # Manually corrupt metadata with old version
    meta_path = os.path.join(cache_dir, "metadata.json")
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    
    meta["provenance"]["package_version"] = "0.4.0" # Older than 0.5.0
    
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f)
        
    # Should raise RuntimeError
    with pytest.raises(RuntimeError, match="Incompatible taxonomy cache"):
        JolTree.load(cache_dir)
    
    shutil.rmtree(cache_dir)

def test_legacy_pickle_cache_rejected(tmp_path):
    """Verify that pre-0.5.0 caches with metadata.pkl raise a clear RuntimeError without unpickling."""
    (tmp_path / "metadata.pkl").write_bytes(b"not even valid pickle bytes")
    with pytest.raises(RuntimeError, match="legacy pickle metadata"):
        JolTree.load(str(tmp_path))

# --- Error Handling Tests ---

def test_invalid_taxid_raises_error(tree):
    """Verify that invalid TaxIDs raise TaxIDNotFoundError by default."""
    invalid_id = 999999
    with pytest.raises(TaxIDNotFoundError):
        tree.get_name(invalid_id)
    with pytest.raises(TaxIDNotFoundError):
        tree.get_rank(invalid_id)
    with pytest.raises(TaxIDNotFoundError):
        tree.get_lineage(invalid_id)
    with pytest.raises(TaxIDNotFoundError):
        tree.get_clade(invalid_id)
    with pytest.raises(TaxIDNotFoundError):
        tree.get_lca(562, invalid_id)

def test_valid_taxid_missing_common_name_returns_none(tree):
    """Verify that valid TaxIDs with missing common names return None (no error)."""
    # ID 2 (Bacteria) has no common name in the test data
    assert tree.get_common_name(2) is None
    # It should still raise error if the ID itself is missing
    with pytest.raises(TaxIDNotFoundError):
        tree.get_common_name(999999)

def test_safe_mode_returns_defaults(tree):
    """Verify that strict=False returns standardized safe defaults."""
    invalid_id = 999999
    assert tree.get_name(invalid_id, strict=False) is None
    assert tree.get_rank(invalid_id, strict=False) is None
    assert tree.get_lineage(invalid_id, strict=False) == []
    assert tree.get_clade(invalid_id, strict=False) == []
    assert tree.get_lca(562, invalid_id, strict=False) is None
    assert tree.get_distance(562, invalid_id, strict=False) is None

def test_batch_strict_mode(tree):
    """Verify that batch methods raise error if any ID is missing in strict mode."""
    ids1 = [562, 999999]
    ids2 = [561, 2]
    with pytest.raises(TaxIDNotFoundError):
        tree.get_lca_batch(ids1, ids2, strict=True)
    with pytest.raises(TaxIDNotFoundError):
        tree.get_distance_batch(ids1, ids2, strict=True)
    with pytest.raises(TaxIDNotFoundError):
        tree.annotate(ids1, strict=True)

def test_batch_safe_mode(tree):
    """Verify that batch methods return -1 or null in safe mode."""
    ids1 = [562, 999999]
    ids2 = [561, 2]
    
    lcas = tree.get_lca_batch(ids1, ids2, strict=False)
    assert lcas[0] == 561
    assert lcas[1] == -1
    
    dists = tree.get_distance_batch(ids1, ids2, strict=False)
    assert dists[0] == 1
    assert dists[1] == -1

def test_macro_groups(tree):
    """Verify macro group assignment in mass annotation."""
    # 562 (E. coli) should be classified as 'Bacteria'
    df = tree.annotate([562, 1])
    
    # Check E. coli
    ec_row = df.filter(pl.col('t_id') == 562).to_dicts()[0]
    assert ec_row['t_macro_group'] == 'Bacteria'
    
    # Check Root (TaxID 1) - should be 'Other'
    root_row = df.filter(pl.col('t_id') == 1).to_dicts()[0]
    assert root_row['t_macro_group'] == 'Other'
    
    # Test safe mode with missing IDs
    ids_to_test = [562, 999999]
    df = tree.annotate(ids_to_test, strict=False)
    assert len(df) == 2
    assert df.row(0, named=True)['t_scientific_name'] == 'Escherichia coli'
    assert df.row(1, named=True)['t_scientific_name'] is None
    assert df.row(1, named=True)['t_macro_group'] == 'Other'

# --- Type Guard Tests ---

def test_scalar_type_guards(tree):
    """Verify that scalar methods raise TypeError for non-integer TaxIDs."""
    invalid_input = "562" # String instead of int
    with pytest.raises(TypeError):
        tree.get_name(invalid_input)
    with pytest.raises(TypeError):
        tree.get_rank(invalid_input)
    with pytest.raises(TypeError):
        tree.get_lineage(invalid_input)
    with pytest.raises(TypeError):
        tree.get_clade(invalid_input)
    with pytest.raises(TypeError):
        tree.get_clade_at_rank(invalid_input, 'species')
    with pytest.raises(TypeError):
        tree.get_lca(invalid_input, 561)
    with pytest.raises(TypeError):
        tree.get_lca(561, invalid_input)

def test_batch_type_guards(tree):
    """Verify that batch methods raise TypeError for non-iterable inputs."""
    invalid_input = 562 # int instead of list/array
    with pytest.raises(TypeError):
        tree.get_lca_batch(invalid_input, [561])
    with pytest.raises(TypeError):
        tree.get_distance_batch([561], invalid_input)

def test_annotate_type_guard(tree):
    """Verify that annotate raises TypeError for invalid types."""
    invalid_input = {"id": 562} # dict instead of int/list/array
    with pytest.raises(TypeError):
        tree.annotate(invalid_input)


# --- Branching Tree & Edge-Case Tests ---

@pytest.fixture(scope="module")
def branching_tree(tmp_path_factory):
    """Build a multi-branch 2025-style ('domain') taxonomy covering all major clades and ranks."""
    tax_dir = tmp_path_factory.mktemp("branching_tax")
    nodes_data = [
        (1, 1, "no rank"),
        (131567, 1, "no rank"),
        # Bacteria branch (two phyla, sibling genera, sibling species, subspecies, skipped ranks)
        (2, 131567, "domain"),
        (1224, 2, "phylum"),
        (1236, 1224, "class"),
        (91347, 1236, "order"),
        (543, 91347, "family"),
        (561, 543, "genus"),
        (562, 561, "species"),
        (564, 561, "species"),
        (590, 543, "genus"),
        (28901, 590, "species"),
        (59201, 28901, "subspecies"),
        (1239, 2, "phylum"),
        (1386, 1239, "genus"),
        (1423, 1386, "species"),
        # Archaea branch
        (2157, 131567, "domain"),
        (28890, 2157, "phylum"),
        (2158, 28890, "species"),
        # Eukaryota branch (trunk + Fungi, Metazoa, Viridiplantae, Protist)
        (2759, 131567, "domain"),
        (33154, 2759, "clade"),
        (4751, 33154, "kingdom"),
        (4932, 4751, "species"),
        (33208, 33154, "kingdom"),
        (9606, 33208, "species"),
        (33090, 2759, "kingdom"),
        (3702, 33090, "species"),
        (5820, 2759, "genus"),
        (5833, 5820, "species"),
        # Viruses branch
        (10239, 1, "no rank"),
        (2697049, 10239, "species"),
    ]
    names_data = [
        (1, "root", "scientific name"),
        (131567, "cellular organisms", "scientific name"),
        (2, "Bacteria", "scientific name"),
        (1224, "Pseudomonadota", "scientific name"),
        (1236, "Gammaproteobacteria", "scientific name"),
        (91347, "Enterobacterales", "scientific name"),
        (543, "Enterobacteriaceae", "scientific name"),
        (561, "Escherichia", "scientific name"),
        (562, "Escherichia coli", "scientific name"),
        (562, "E. coli", "genbank common name"),
        (564, "Escherichia fergusonii", "scientific name"),
        (590, "Salmonella", "scientific name"),
        (28901, "Salmonella enterica", "scientific name"),
        (59201, "Salmonella enterica subsp. enterica", "scientific name"),
        (1239, "Bacillota", "scientific name"),
        (1386, "Bacillus", "scientific name"),
        (1423, "Bacillus subtilis", "scientific name"),
        (2157, "Archaea", "scientific name"),
        (28890, "Euryarchaeota", "scientific name"),
        (2158, "Methanobacterium formicicum", "scientific name"),
        (2759, "Eukaryota", "scientific name"),
        (33154, "Opisthokonta", "scientific name"),
        (4751, "Fungi", "scientific name"),
        (4932, "Saccharomyces cerevisiae", "scientific name"),
        (4932, "baker's yeast", "genbank common name"),
        (33208, "Metazoa", "scientific name"),
        (9606, "Homo sapiens", "scientific name"),
        (9606, "human", "genbank common name"),
        (33090, "Viridiplantae", "scientific name"),
        (3702, "Arabidopsis thaliana", "scientific name"),
        (3702, "thale cress", "genbank common name"),
        (5820, "Plasmodium", "scientific name"),
        (5833, "Plasmodium falciparum", "scientific name"),
        (10239, "Viruses", "scientific name"),
        (2697049, "Severe acute respiratory syndrome coronavirus 2", "scientific name"),
        (2697049, "SARS-CoV-2", "genbank common name"),
    ]
    with open(tax_dir / "nodes.dmp", "w", encoding="utf-8") as f:
        for tid, pid, rank in nodes_data:
            f.write(f"{tid}\t|\t{pid}\t|\t{rank}\t|\t\t|\n")
    with open(tax_dir / "names.dmp", "w", encoding="utf-8") as f:
        for tid, name, ntype in names_data:
            f.write(f"{tid}\t|\t{name}\t|\t\t|\t{ntype}\t|\n")
    return JolTree(tax_dir=str(tax_dir))


def test_branching_lca_and_distance(branching_tree):
    """Exercise the binary-lifting upward-jump loops across sibling and cross-domain branches."""
    # Sibling species, cousin subspecies across unequal depths, cross-phylum, cross-domain, cellular vs virus
    pairs = [
        (562, 564, 561, 2),       # E. coli & E. fergusonii -> Escherichia (dist 1 + 1)
        (562, 59201, 543, 5),     # E. coli (depth 8) & Salmonella subsp. (depth 9) -> Enterobacteriaceae (depth 6)
        (562, 1423, 2, 9),        # Proteobacteria (depth 8) & Bacillota (depth 5) -> Bacteria (depth 2)
        (562, 9606, 131567, 11),  # E. coli (depth 8) & Human (depth 5) -> cellular organisms (depth 1)
        (4932, 9606, 33154, 4),   # Yeast & Human -> Opisthokonta
        (4932, 3702, 2759, 5),    # Yeast (depth 5) & Arabidopsis (depth 4) -> Eukaryota (depth 2)
        (9606, 2697049, 1, 7),    # Human (depth 5) & SARS-CoV-2 (depth 2) -> root (depth 0)
        (59201, 590, 590, 2),     # Descendant & ancestor
    ]
    for a, b, expected_lca, expected_dist in pairs:
        assert branching_tree.get_lca(a, b) == expected_lca
        assert branching_tree.get_lca(b, a) == expected_lca
        assert branching_tree.get_distance(a, b) == expected_dist
        assert branching_tree.get_distance(b, a) == expected_dist

    ids1 = [p[0] for p in pairs] + [999999]
    ids2 = [p[1] for p in pairs] + [562]
    exp_lcas = [p[2] for p in pairs] + [-1]
    exp_dists = [p[3] for p in pairs] + [-1]

    assert np.array_equal(branching_tree.get_lca_batch(ids1, ids2, strict=False), exp_lcas)
    assert np.array_equal(branching_tree.get_distance_batch(ids1, ids2, strict=False), exp_dists)


def test_branching_clade_isolation_and_dfs_preorder(branching_tree):
    """Verify O(k) euler_order clade slicing excludes sibling clades and yields DFS pre-order."""
    entero_clade = branching_tree.get_clade(543)
    # Root of clade comes first in DFS pre-order
    assert entero_clade[0] == 543
    assert set(entero_clade) == {543, 561, 562, 564, 590, 28901, 59201}
    # Sibling phylum Bacillota and other domains must not appear
    assert 1239 not in entero_clade
    assert 9606 not in entero_clade
    # Every node in DFS pre-order appears after its parent
    pos = {tid: i for i, tid in enumerate(entero_clade)}
    assert pos[543] < pos[561] < pos[562]
    assert pos[561] < pos[564]
    assert pos[543] < pos[590] < pos[28901] < pos[59201]

    # get_clade_at_rank filters only within the requested clade
    bact_species = branching_tree.get_clade_at_rank(2, "species")
    assert set(bact_species) == {562, 564, 28901, 1423}
    assert 2158 not in bact_species  # Archaea excluded
    assert 9606 not in bact_species  # Eukaryota excluded
    assert 2697049 not in bact_species  # Viruses excluded


def test_branching_annotate_all_macro_groups_roots_and_domain(branching_tree):
    """Verify 2025 'domain' top_rank, t_root, t_common_name, canonical inheritance, and all macro groups."""
    assert branching_tree.top_rank == "domain"
    query_ids = [1, 131567, 2759, 33154, 562, 59201, 1423, 2158, 4932, 9606, 3702, 5820, 5833, 2697049]
    df = branching_tree.annotate(query_ids)

    assert "t_domain" in df.columns
    assert "t_superkingdom" not in df.columns
    rows = {r["t_id"]: r for r in df.to_dicts()}

    # Macro groups (including eukaryotic trunk cleanup for Eukaryota & Opisthokonta)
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

    # Root types (cellular / acellular / None)
    assert rows[1]["t_root"] is None
    assert rows[562]["t_root"] == "cellular"
    assert rows[9606]["t_root"] == "cellular"
    assert rows[2697049]["t_root"] == "acellular"

    # Common names & canonical rank inheritance across skipped/sub-canonical ranks
    assert rows[9606]["t_common_name"] == "human"
    assert rows[4932]["t_common_name"] == "baker's yeast"
    assert rows[5833]["t_common_name"] is None
    assert rows[59201]["t_species"] == "Salmonella enterica"
    assert rows[59201]["t_rank"] == "subspecies"
    assert rows[1423]["t_phylum"] == "Bacillota"
    assert rows[1423]["t_class"] is None
    assert rows[1423]["t_genus"] == "Bacillus"


def test_branching_save_load_full_parity(branching_tree, tmp_path):
    """Verify full save/load roundtrip with JSON metadata and euler_order preserves all query outputs."""
    cache_dir = str(tmp_path / "branching_cache")
    branching_tree.save(cache_dir)

    assert os.path.exists(os.path.join(cache_dir, "metadata.json"))
    assert os.path.exists(os.path.join(cache_dir, "euler_order.npy"))
    assert not os.path.exists(os.path.join(cache_dir, "metadata.pkl"))

    reloaded = JolTree.load(cache_dir)
    all_ids = branching_tree._index_to_id.tolist()

    assert reloaded.annotate(all_ids).equals(branching_tree.annotate(all_ids))
    assert reloaded.get_clade(2) == branching_tree.get_clade(2)
    assert reloaded.get_clade_at_rank(2, "species") == branching_tree.get_clade_at_rank(2, "species")
    assert np.array_equal(
        reloaded.get_lca_batch([562, 4932, 9606], [59201, 9606, 2697049]),
        branching_tree.get_lca_batch([562, 4932, 9606], [59201, 9606, 2697049]),
    )
    assert np.array_equal(
        reloaded.get_distance_batch([562, 4932, 9606], [59201, 9606, 2697049]),
        branching_tree.get_distance_batch([562, 4932, 9606], [59201, 9606, 2697049]),
    )


def test_gtdb_prefixed_macro_group_fallback(tmp_path):
    """Verify name-based d__ prefix fallback assigns macro groups for GTDB-style taxonomies."""
    with open(tmp_path / "nodes.dmp", "w", encoding="utf-8") as f:
        f.write("1\t|\t1\t|\tno rank\t|\t\t|\n")
        f.write("100\t|\t1\t|\tdomain\t|\t\t|\n")
        f.write("101\t|\t100\t|\tspecies\t|\t\t|\n")
        f.write("200\t|\t1\t|\tdomain\t|\t\t|\n")
        f.write("201\t|\t200\t|\tspecies\t|\t\t|\n")
    with open(tmp_path / "names.dmp", "w", encoding="utf-8") as f:
        f.write("1\t|\troot\t|\t\t|\tscientific name\t|\n")
        f.write("100\t|\td__Bacteria\t|\t\t|\tscientific name\t|\n")
        f.write("101\t|\ts__Escherichia coli\t|\t\t|\tscientific name\t|\n")
        f.write("200\t|\td__Archaea\t|\t\t|\tscientific name\t|\n")
        f.write("201\t|\ts__Methanobrevibacter\t|\t\t|\tscientific name\t|\n")

    gtdb_tree = JolTree(tax_dir=str(tmp_path))
    rows = {r["t_id"]: r for r in gtdb_tree.annotate([1, 101, 201]).to_dicts()}
    assert rows[1]["t_macro_group"] == "Other"
    assert rows[101]["t_macro_group"] == "Bacteria"
    assert rows[201]["t_macro_group"] == "Archaea"


def test_taxid_zero_nonzero_root_index(tmp_path):
    """Verify trees containing TaxID 0 (so root TaxID 1 is not at index 0) work end-to-end."""
    with open(tmp_path / "nodes.dmp", "w", encoding="utf-8") as f:
        f.write("0\t|\t1\t|\tno rank\t|\t\t|\n")
        f.write("1\t|\t1\t|\tno rank\t|\t\t|\n")
        f.write("2\t|\t1\t|\tdomain\t|\t\t|\n")
        f.write("562\t|\t2\t|\tspecies\t|\t\t|\n")
    with open(tmp_path / "names.dmp", "w", encoding="utf-8") as f:
        f.write("0\t|\tunclassified\t|\t\t|\tscientific name\t|\n")
        f.write("1\t|\troot\t|\t\t|\tscientific name\t|\n")
        f.write("2\t|\tBacteria\t|\t\t|\tscientific name\t|\n")
        f.write("562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n")

    t = JolTree(tax_dir=str(tmp_path))
    assert t._root_idx == 1
    assert t.get_lineage(0) == [1, 0]
    assert t.get_lineage(562) == [1, 2, 562]
    assert t.get_lca(0, 562) == 1
    assert t.get_distance(0, 562) == 3
    assert np.array_equal(t.get_lca_batch([0, 562, 999], [562, 2, 0], strict=False), [1, 2, -1])
    assert np.array_equal(t.get_distance_batch([0, 562, 999], [562, 2, 0], strict=False), [3, 1, -1])
    assert set(t.get_clade(1)) == {0, 1, 2, 562}
    assert t.get_clade(2) == [2, 562]

    # Roundtrip save/load preserves _root_idx
    cache_dir = str(tmp_path / "zero_cache")
    t.save(cache_dir)
    reloaded = JolTree.load(cache_dir)
    assert reloaded._root_idx == 1
    assert reloaded.get_lineage(562) == [1, 2, 562]
    assert reloaded.get_lca(0, 562) == 1


def test_single_node_and_empty_tree_edge_cases(tmp_path):
    """Verify single-node and empty JolTree instances handle LCA, clade, annotate, and save/load."""
    # Single-node tree (only TaxID 1, max_depth == 0)
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    (single_dir / "nodes.dmp").write_text("1\t|\t1\t|\tno rank\t|\t\t|\n", encoding="utf-8")
    (single_dir / "names.dmp").write_text("1\t|\troot\t|\t\t|\tscientific name\t|\n", encoding="utf-8")

    single = JolTree(tax_dir=str(single_dir))
    assert single.get_lca(1, 1) == 1
    assert single.get_distance(1, 1) == 0
    assert np.array_equal(single.get_lca_batch([1], [1]), [1])
    assert np.array_equal(single.get_distance_batch([1], [1]), [0])
    assert single.get_clade(1) == [1]
    assert single.annotate(1).row(0, named=True)["t_scientific_name"] == "root"

    single_cache = str(tmp_path / "single_cache")
    single.save(single_cache)
    reloaded_single = JolTree.load(single_cache)
    assert reloaded_single.get_lca(1, 1) == 1

    # Empty tree (0 nodes)
    empty = JolTree()
    assert empty.summary["node_count"] == 0
    assert empty.summary["max_depth"] == 0
    assert len(empty.get_lca_batch([], [])) == 0
    assert len(empty.get_distance_batch([], [])) == 0
    empty_cache = str(tmp_path / "empty_cache")
    empty.save(empty_cache)
    reloaded_empty = JolTree.load(empty_cache)
    assert reloaded_empty.summary["node_count"] == 0


def test_rebuild_invalidates_up_table(tmp_path):
    """Verify calling build_from_dmp on an existing tree resets any cached binary lifting table."""
    dir1 = tmp_path / "tree1"
    dir2 = tmp_path / "tree2"
    dir1.mkdir()
    dir2.mkdir()
    (dir1 / "nodes.dmp").write_text("1\t|\t1\t|\tno rank\t|\t\t|\n2\t|\t1\t|\tdomain\t|\t\t|\n", encoding="utf-8")
    (dir1 / "names.dmp").write_text(
        "1\t|\troot\t|\t\t|\tscientific name\t|\n2\t|\tBacteria\t|\t\t|\tscientific name\t|\n",
        encoding="utf-8",
    )
    (dir2 / "nodes.dmp").write_text(
        "1\t|\t1\t|\tno rank\t|\t\t|\n2\t|\t1\t|\tdomain\t|\t\t|\n"
        "3\t|\t2\t|\tgenus\t|\t\t|\n4\t|\t3\t|\tspecies\t|\t\t|\n",
        encoding="utf-8",
    )
    (dir2 / "names.dmp").write_text(
        "1\t|\troot\t|\t\t|\tscientific name\t|\n2\t|\tBacteria\t|\t\t|\tscientific name\t|\n"
        "3\t|\tGen\t|\t\t|\tscientific name\t|\n4\t|\tSp\t|\t\t|\tscientific name\t|\n",
        encoding="utf-8",
    )

    t = JolTree(tax_dir=str(dir1))
    assert t.get_lca(2, 1) == 1
    assert t._up_table is not None

    t.build_from_dmp(str(dir2 / "nodes.dmp"), str(dir2 / "names.dmp"))
    assert t._up_table is None
    assert t.get_lca(4, 3) == 3
    assert t.get_distance(4, 1) == 3


def test_superkingdom_and_domain_mutually_exclusive(tmp_path):
    """Verify mixed superkingdom and domain ranks raise ValueError."""
    (tmp_path / "nodes.dmp").write_text(
        "1\t|\t1\t|\tno rank\t|\t\t|\n"
        "2\t|\t1\t|\tsuperkingdom\t|\t\t|\n"
        "2157\t|\t1\t|\tdomain\t|\t\t|\n",
        encoding="utf-8",
    )
    (tmp_path / "names.dmp").write_text(
        "1\t|\troot\t|\t\t|\tscientific name\t|\n"
        "2\t|\tBacteria\t|\t\t|\tscientific name\t|\n"
        "2157\t|\tArchaea\t|\t\t|\tscientific name\t|\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Found both 'superkingdom' and 'domain'"):
        JolTree(tax_dir=str(tmp_path))
