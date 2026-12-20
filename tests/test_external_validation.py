"""Opt-in full-scale validation tests against a real NCBI/GTDB dump and ``taxonkit``.

Marked with ``@pytest.mark.slow`` and skipped by default during fast unit test
runs. Invoke explicitly when ``nodes.dmp`` and ``names.dmp`` are present in the
repository root::

    TAXONKIT_BIN=/path/to/taxonkit pytest -m slow -v
"""

from collections import deque
import os
from pathlib import Path
import shutil
import subprocess
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

from joltax import JolTree
from joltax.constants import LOWER_CANONICAL_RANKS

REPO_ROOT = Path(__file__).resolve().parent.parent
NODES_DMP = REPO_ROOT / "nodes.dmp"
NAMES_DMP = REPO_ROOT / "names.dmp"


def _select_stratified_taxids(tree: JolTree, count: int, seed: int) -> List[int]:
    """Selects deterministic TaxIDs spanning top-level anchors and random nodes."""
    rng = np.random.default_rng(seed)
    anchors = [
        tid
        for tid in (
            1, 131567, 10239, 2759, 33154, 4751, 33208, 33090,
            9606, 4932, 3702, 2697049, 5000002, 5016879,
        )
        if tid in tree
    ]
    random_picks = rng.choice(
        tree.tax_ids, size=max(0, count - len(anchors)), replace=False
    ).tolist()
    seen: set[int] = set()
    ordered: List[int] = []
    for tid in anchors + random_picks:
        if tid not in seen:
            seen.add(tid)
            ordered.append(int(tid))
    return ordered


def _resolve_taxonkit() -> Optional[str]:
    """Locates the ``taxonkit`` binary from ``TAXONKIT_BIN`` or ``PATH``."""
    env_bin = os.environ.get("TAXONKIT_BIN")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    return shutil.which("taxonkit")


@pytest.fixture(scope="module")
def full_ncbi_tree() -> JolTree:
    """Builds a JolTree from the local full taxonomy dump if present."""
    if not NODES_DMP.exists() or not NAMES_DMP.exists():
        pytest.skip("Full nodes.dmp / names.dmp dump not present in repository root.")
    return JolTree(nodes=str(NODES_DMP), names=str(NAMES_DMP))


@pytest.mark.slow
def test_full_dump_against_pure_python_reference(full_ncbi_tree: JolTree) -> None:
    """Cross-checks JolTree against an independent pure-Python graph parser."""
    ref_parents: Dict[int, int] = {}
    ref_ranks: Dict[int, str] = {}
    ref_children: Dict[int, List[int]] = {}
    with open(NODES_DMP, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            parts = line.split("|")
            tid = int(parts[0].strip())
            pid = int(parts[1].strip())
            ref_parents[tid] = pid
            ref_ranks[tid] = parts[2].strip()
            if tid != pid:
                ref_children.setdefault(pid, []).append(tid)

    ref_sci: Dict[int, str] = {}
    ref_com: Dict[int, str] = {}
    with open(NAMES_DMP, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            parts = line.split("|")
            ntype = parts[3].strip()
            if ntype == "scientific name":
                ref_sci[int(parts[0].strip())] = parts[1].strip()
            elif ntype == "genbank common name":
                ref_com[int(parts[0].strip())] = parts[1].strip()

    assert len(full_ncbi_tree) == len(ref_parents)

    def ref_lineage(tid: int) -> List[int]:
        path: List[int] = []
        curr = tid
        while True:
            path.append(curr)
            parent = ref_parents[curr]
            if curr == parent:
                break
            curr = parent
        return path[::-1]

    def ref_lca_and_dist(a: int, b: int) -> Tuple[int, int]:
        lin_a = ref_lineage(a)
        lin_b = ref_lineage(b)
        common = 0
        for x, y in zip(lin_a, lin_b):
            if x == y:
                common += 1
            else:
                break
        return lin_a[common - 1], (len(lin_a) - common) + (len(lin_b) - common)

    def ref_clade_set(root_tid: int) -> set[int]:
        visited: set[int] = set()
        queue = deque([root_tid])
        while queue:
            node = queue.popleft()
            visited.add(node)
            queue.extend(ref_children.get(node, ()))
        return visited

    sample_ids = _select_stratified_taxids(full_ncbi_tree, count=2000, seed=123)
    canonical_ranks = (full_ncbi_tree.top_rank, *LOWER_CANONICAL_RANKS)
    ann_df = full_ncbi_tree.annotate(sample_ids)

    for row, tid in zip(ann_df.iter_rows(named=True), sample_ids):
        lin = ref_lineage(tid)
        assert full_ncbi_tree.get_lineage(tid) == lin
        assert full_ncbi_tree.get_name(tid) == ref_sci.get(tid, f"Unknown_{tid}") == row["t_scientific_name"]
        assert full_ncbi_tree.get_common_name(tid) == ref_com.get(tid) == row["t_common_name"]
        assert full_ncbi_tree.get_rank(tid) == ref_ranks[tid] == row["t_rank"]

        rank_map = {ref_ranks[n]: ref_sci.get(n, f"Unknown_{n}") for n in lin}
        for crank in canonical_ranks:
            assert row[f"t_{crank}"] == rank_map.get(crank)

    rng = np.random.default_rng(77)
    pair_a = rng.choice(sample_ids, size=2000).tolist()
    pair_b = rng.choice(sample_ids, size=2000).tolist()
    batch_lcas = full_ncbi_tree.get_lca_batch(pair_a, pair_b)
    batch_dists = full_ncbi_tree.get_distance_batch(pair_a, pair_b)
    for i, (a, b) in enumerate(zip(pair_a, pair_b)):
        exp_lca, exp_dist = ref_lca_and_dist(a, b)
        assert int(batch_lcas[i]) == exp_lca
        assert int(batch_dists[i]) == exp_dist

    for root_tid in [tid for tid in (10239, 4751, 33090, 5000002, 9606, 4932) if tid in full_ncbi_tree]:
        ref_set = ref_clade_set(root_tid)
        got_clade = full_ncbi_tree.get_clade(root_tid)
        assert len(got_clade) == len(ref_set) and set(got_clade) == ref_set
        assert got_clade[0] == root_tid
        pos = {tid: idx for idx, tid in enumerate(got_clade)}
        for tid in got_clade[1:]:
            assert pos[ref_parents[tid]] < pos[tid]

        ref_species = {tid for tid in ref_set if ref_ranks[tid] == "species"}
        got_species = full_ncbi_tree.get_clade_at_rank(root_tid, "species")
        assert len(got_species) == len(ref_species) and set(got_species) == ref_species

        # Cross-check O(1) is_descendant & is_descendant_batch against BFS clade set
        got_mask = full_ncbi_tree.is_descendant_batch(sample_ids, root_tid)
        exp_mask = np.array([tid in ref_set for tid in sample_ids], dtype=bool)
        assert np.array_equal(got_mask, exp_mask)
        got_strict_mask = full_ncbi_tree.is_descendant_batch(sample_ids, root_tid, inclusive=False)
        exp_strict_mask = np.array([tid in ref_set and tid != root_tid for tid in sample_ids], dtype=bool)
        assert np.array_equal(got_strict_mask, exp_strict_mask)
        for tid in sample_ids[:50]:
            assert full_ncbi_tree.is_descendant(tid, root_tid) is (tid in ref_set)


@pytest.mark.slow
def test_full_dump_against_taxonkit(full_ncbi_tree: JolTree) -> None:
    """Cross-checks JolTree against external ``taxonkit`` lineage, reformat2, lca, and list."""
    tk_bin = _resolve_taxonkit()
    if tk_bin is None:
        pytest.skip("taxonkit binary not found on PATH or TAXONKIT_BIN.")

    data_dir = str(REPO_ROOT)
    sample_ids = _select_stratified_taxids(full_ncbi_tree, count=1000, seed=99)
    stdin_ids = "\n".join(str(tid) for tid in sample_ids) + "\n"

    # 1. taxonkit lineage (-t TaxIDs, -r rank, -n scientific name)
    proc_lin = subprocess.run(
        [tk_bin, "lineage", "--data-dir", data_dir, "-t", "-r", "-n"],
        input=stdin_ids,
        text=True,
        capture_output=True,
        check=True,
    )
    lin_lines = [line for line in proc_lin.stdout.splitlines() if line.strip()]
    assert len(lin_lines) == len(sample_ids)
    for line, tid in zip(lin_lines, sample_ids):
        cols = line.split("\t")
        tk_ids = [int(x) for x in cols[2].split(";") if x]
        expected_lineage = [1] if tid == 1 else ([1] + tk_ids)
        assert full_ncbi_tree.get_lineage(tid) == expected_lineage
        assert full_ncbi_tree.get_name(tid) == cols[3]
        assert full_ncbi_tree.get_rank(tid) == cols[4]

    # 2. taxonkit reformat2 canonical columns
    canonical_ranks = (full_ncbi_tree.top_rank, *LOWER_CANONICAL_RANKS)
    fmt = "\t".join(f"{{{rank}}}" for rank in canonical_ranks)
    sentinel = "__JOLTAX_NONE__"
    proc_ref = subprocess.run(
        [
            tk_bin, "reformat2", "--data-dir", data_dir,
            "-I", "1", "-f", fmt, "--miss-rank-repl", sentinel,
        ],
        input=stdin_ids,
        text=True,
        capture_output=True,
        check=True,
    )
    ref_lines = [line for line in proc_ref.stdout.splitlines() if line.strip()]
    assert len(ref_lines) == len(sample_ids)
    ann_df = full_ncbi_tree.annotate(sample_ids)
    for line, row in zip(ref_lines, ann_df.iter_rows(named=True)):
        cols = line.split("\t")
        for rank, tk_val in zip(canonical_ranks, cols[1:]):
            expected = None if tk_val == sentinel else tk_val
            assert row[f"t_{rank}"] == expected

    # 3. taxonkit lca
    rng = np.random.default_rng(2026)
    pair_a = rng.choice(sample_ids, size=500).tolist()
    pair_b = rng.choice(sample_ids, size=500).tolist()
    proc_lca = subprocess.run(
        [tk_bin, "lca", "--data-dir", data_dir, "-s", ","],
        input="\n".join(f"{a},{b}" for a, b in zip(pair_a, pair_b)) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    lca_lines = [line for line in proc_lca.stdout.splitlines() if line.strip()]
    got_lcas = full_ncbi_tree.get_lca_batch(pair_a, pair_b)
    for idx, line in enumerate(lca_lines):
        assert int(got_lcas[idx]) == int(line.split("\t")[1])

    # 4. taxonkit list (clade membership)
    for target in [tid for tid in (9606, 4932, 3702, 5000002, 10239) if tid in full_ncbi_tree]:
        proc_list = subprocess.run(
            [tk_bin, "list", "--data-dir", data_dir, "--ids", str(target), "--indent", ""],
            text=True,
            capture_output=True,
            check=True,
        )
        tk_clade = [int(line.strip()) for line in proc_list.stdout.splitlines() if line.strip()]
        got_clade = full_ncbi_tree.get_clade(target)
        assert len(got_clade) == len(tk_clade) and set(got_clade) == set(tk_clade)
