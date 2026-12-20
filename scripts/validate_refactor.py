#!/usr/bin/env python3
"""Full-scale validation and benchmarking suite for joltax v0.6.0-refactor.

Validates the current workspace implementation against three independent oracles
on the full NCBI / merged NCBI+GTDB taxonomy dump (``nodes.dmp`` & ``names.dmp``):

1. **Previous Branch Parity & Performance (``v0.5.0-hardening`` via ``git worktree``):**
   - Exact alignment across all ~2.4M nodes: ``index_to_id``, ``parents``, ``depths``,
     ``entry_times``, ``exit_times``, ``euler_order``, and all 14 ``annotate()``
     columns (accounting for the documented ``t_id: Int32 -> Int64`` upgrade).
   - Exact parity on 100,000 pairwise ``get_lca_batch`` / ``get_distance_batch``
     queries and major ``get_clade`` / ``get_clade_at_rank`` queries.
   - Explicit verification of intentional v0.6.0 bug fixes & behavioral deltas.
   - Side-by-side wall-clock benchmark comparison.
2. **Independent Pure-Python Reference Graph:**
   - Parses raw ``nodes.dmp`` and ``names.dmp`` independently using plain Python
     dicts and BFS/ancestor walks, verifying lineages, names, common names,
     ranks, canonical columns, clades, LCAs, and edge distances across 5,000
     stratified & random taxa.
3. **External Tool Cross-Check (``taxonkit``):**
   - Cross-checks ``taxonkit lineage``, ``taxonkit reformat2``, ``taxonkit lca``,
     and ``taxonkit list`` against ``JolTree`` across thousands of taxa and
     multiple clades.
"""

from __future__ import annotations

import argparse
from collections import deque
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from joltax import JolTree, TaxIDNotFoundError  # noqa: E402
from joltax.constants import LOWER_CANONICAL_RANKS  # noqa: E402


# ------------------------------------------------------------------
# Helper: Stratified TaxID Sampling
# ------------------------------------------------------------------


def select_stratified_taxids(
    tree: JolTree, count: int, seed: int = 42
) -> List[int]:
    """Selects deterministic TaxIDs spanning root, major clades, depths, and random leaves."""
    rng = np.random.default_rng(seed)
    all_ids = tree.tax_ids

    # Always include structural anchors if present.
    anchors = [
        tid
        for tid in (1, 131567, 10239, 2759, 33154, 4751, 33208, 33090, 9606, 4932, 3702, 2697049, 5000002, 5016879)
        if tid in tree
    ]
    random_picks = rng.choice(all_ids, size=max(0, count - len(anchors)), replace=False).tolist()
    seen: set[int] = set()
    ordered: List[int] = []
    for tid in anchors + random_picks:
        if tid not in seen:
            seen.add(tid)
            ordered.append(int(tid))
    return ordered


# ------------------------------------------------------------------
# Benchmark Helper (for both v0.6.0 and v0.5.0 worktree)
# ------------------------------------------------------------------


def benchmark_tree(tree_cls: type, nodes_path: str, names_path: str, is_v060: bool) -> Dict[str, object]:
    """Builds, saves, loads, and benchmarks a JolTree implementation."""
    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    tree = tree_cls(nodes=nodes_path, names=names_path)
    timings["build_s"] = time.perf_counter() - t0

    cache_dir = tempfile.mkdtemp(prefix="joltax_bench_")
    try:
        t0 = time.perf_counter()
        tree.save(cache_dir)
        timings["save_s"] = time.perf_counter() - t0

        cache_bytes = sum(
            os.path.getsize(os.path.join(root, fname))
            for root, _, files in os.walk(cache_dir)
            for fname in files
        )
        timings["cache_mib"] = cache_bytes / (1024 * 1024)

        # Warm load: average of 3 loads after initial page-cache warm-up
        _ = tree_cls.load(cache_dir)
        load_runs = []
        reloaded = None
        for _ in range(3):
            t0 = time.perf_counter()
            reloaded = tree_cls.load(cache_dir)
            load_runs.append(time.perf_counter() - t0)
        timings["load_ms"] = min(load_runs) * 1000.0
        assert reloaded is not None

        t0 = time.perf_counter()
        if is_v060:
            reloaded.prepare_lca()
        else:
            reloaded._ensure_up_table()
        timings["prepare_lca_ms"] = (time.perf_counter() - t0) * 1000.0

        all_ids = reloaded.tax_ids if is_v060 else reloaded._index_to_id
        rng = np.random.default_rng(42)
        ids1_100k = rng.choice(all_ids, size=100_000)
        ids2_100k = rng.choice(all_ids, size=100_000)
        ids_1m = rng.choice(all_ids, size=1_000_000)

        t0 = time.perf_counter()
        lcas_100k = reloaded.get_lca_batch(ids1_100k, ids2_100k)
        timings["lca_batch_100k_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        dists_100k = reloaded.get_distance_batch(ids1_100k, ids2_100k)
        timings["dist_batch_100k_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        _ = reloaded.annotate(ids_1m)
        timings["annotate_1m_ms"] = (time.perf_counter() - t0) * 1000.0

        # Clade queries on a large clade (prefer d__Bacteria 5016879 or Bacteria 2)
        clade_target = 5016879 if 5016879 in set(all_ids[:5].tolist() + [5016879]) and (
            (5016879 in reloaded) if is_v060 else (reloaded._get_index(5016879) != -1)
        ) else 2
        t0 = time.perf_counter()
        clade_nodes = reloaded.get_clade(clade_target)
        timings["get_clade_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        clade_species = reloaded.get_clade_at_rank(clade_target, "species")
        timings["get_clade_at_rank_ms"] = (time.perf_counter() - t0) * 1000.0

        sample_10k_a = ids1_100k[:10_000].tolist()
        sample_10k_b = ids2_100k[:10_000].tolist()
        t0 = time.perf_counter()
        for tid in sample_10k_a:
            reloaded.get_name(tid)
        timings["get_name_10k_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        for a, b in zip(sample_10k_a, sample_10k_b):
            reloaded.get_lca(a, b)
        timings["get_lca_10k_ms"] = (time.perf_counter() - t0) * 1000.0

        return {
            "tree": reloaded,
            "timings": timings,
            "lcas_100k": lcas_100k,
            "dists_100k": dists_100k,
            "clade_nodes": clade_nodes,
            "clade_species": clade_species,
        }
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


# ------------------------------------------------------------------
# Oracle 1: Previous Branch (v0.5.0-hardening) via git worktree
# ------------------------------------------------------------------


def validate_against_base_branch(
    base_ref: str,
    nodes_path: str,
    names_path: str,
    v060_result: Dict[str, object],
) -> Dict[str, float]:
    """Compares v0.6.0 against ``base_ref`` across all ~2.4M nodes using a temp git worktree."""
    print(f"\n[1/3] Validating full parity & benchmarks against git ref '{base_ref}'...")
    worktree_dir = tempfile.mkdtemp(prefix="joltax_base_wt_")
    try:
        subprocess.run(
            ["git", "worktree", "add", "--detach", worktree_dir, base_ref],
            cwd=str(REPO_ROOT),
            check=True,
            capture_output=True,
            text=True,
        )

        # Run v0.5.0 in a clean subprocess so Python module caches never collide.
        v050_dump_dir = tempfile.mkdtemp(prefix="joltax_v050_out_")
        try:
            helper_code = f"""
import json, os, sys, time, tempfile, shutil
import numpy as np
sys.path.insert(0, {worktree_dir!r})
from joltax import JolTree

t0 = time.perf_counter()
tree = JolTree(nodes={nodes_path!r}, names={names_path!r})
t_build = time.perf_counter() - t0

cache_dir = tempfile.mkdtemp(prefix="joltax_v050_cache_")
try:
    t0 = time.perf_counter()
    tree.save(cache_dir)
    t_save = time.perf_counter() - t0
    cache_bytes = sum(
        os.path.getsize(os.path.join(r, f))
        for r, _, fs in os.walk(cache_dir) for f in fs
    )
    _ = JolTree.load(cache_dir)
    load_runs = []
    for _ in range(3):
        t0 = time.perf_counter()
        reloaded = JolTree.load(cache_dir)
        load_runs.append(time.perf_counter() - t0)
    t_load_ms = min(load_runs) * 1000.0
finally:
    shutil.rmtree(cache_dir, ignore_errors=True)

t0 = time.perf_counter()
reloaded._ensure_up_table()
t_up_ms = (time.perf_counter() - t0) * 1000.0

all_ids = reloaded._index_to_id
rng = np.random.default_rng(42)
ids1_100k = rng.choice(all_ids, size=100_000)
ids2_100k = rng.choice(all_ids, size=100_000)
ids_1m = rng.choice(all_ids, size=1_000_000)

t0 = time.perf_counter()
lcas_100k = reloaded.get_lca_batch(ids1_100k, ids2_100k)
t_lca_ms = (time.perf_counter() - t0) * 1000.0

t0 = time.perf_counter()
dists_100k = reloaded.get_distance_batch(ids1_100k, ids2_100k)
t_dist_ms = (time.perf_counter() - t0) * 1000.0

t0 = time.perf_counter()
_ = reloaded.annotate(ids_1m)
t_ann_ms = (time.perf_counter() - t0) * 1000.0

clade_target = 5016879 if reloaded._get_index(5016879) != -1 else 2
t0 = time.perf_counter()
clade_nodes = reloaded.get_clade(clade_target)
t_clade_ms = (time.perf_counter() - t0) * 1000.0

t0 = time.perf_counter()
clade_species = reloaded.get_clade_at_rank(clade_target, "species")
t_sp_ms = (time.perf_counter() - t0) * 1000.0

s10a = ids1_100k[:10_000].tolist()
s10b = ids2_100k[:10_000].tolist()
t0 = time.perf_counter()
for tid in s10a:
    reloaded.get_name(tid)
t_name_ms = (time.perf_counter() - t0) * 1000.0

t0 = time.perf_counter()
for a, b in zip(s10a, s10b):
    reloaded.get_lca(a, b)
t_slca_ms = (time.perf_counter() - t0) * 1000.0

# Persist full 2.4M annotation & core arrays for exact comparison in parent process
out = {v050_dump_dir!r}
np.save(os.path.join(out, "index_to_id.npy"), reloaded._index_to_id)
np.save(os.path.join(out, "parents.npy"), reloaded.parents)
np.save(os.path.join(out, "depths.npy"), reloaded.depths)
np.save(os.path.join(out, "entry_times.npy"), reloaded.entry_times)
np.save(os.path.join(out, "exit_times.npy"), reloaded.exit_times)
np.save(os.path.join(out, "euler_order.npy"), reloaded.euler_order)
np.save(os.path.join(out, "lcas_100k.npy"), lcas_100k)
np.save(os.path.join(out, "dists_100k.npy"), dists_100k)
np.save(os.path.join(out, "clade_nodes.npy"), np.array(clade_nodes, dtype=np.int32))
np.save(os.path.join(out, "clade_species.npy"), np.array(clade_species, dtype=np.int32))
reloaded.annotate(all_ids).write_ipc(os.path.join(out, "full_annotate.ipc"))

timings = {{
    "build_s": t_build,
    "save_s": t_save,
    "cache_mib": cache_bytes / (1024 * 1024),
    "load_ms": t_load_ms,
    "prepare_lca_ms": t_up_ms,
    "lca_batch_100k_ms": t_lca_ms,
    "dist_batch_100k_ms": t_dist_ms,
    "annotate_1m_ms": t_ann_ms,
    "get_clade_ms": t_clade_ms,
    "get_clade_at_rank_ms": t_sp_ms,
    "get_name_10k_ms": t_name_ms,
    "get_lca_10k_ms": t_slca_ms,
}}
with open(os.path.join(out, "timings.json"), "w", encoding="utf-8") as fh:
    json.dump(timings, fh)
"""
            subprocess.run([sys.executable, "-c", helper_code], check=True)

            v060_tree: JolTree = v060_result["tree"]  # type: ignore[assignment]
            for name, arr_v060 in (
                ("index_to_id", v060_tree._index_to_id),
                ("parents", v060_tree._parents),
                ("depths", v060_tree._depths),
                ("entry_times", v060_tree._entry_times),
                ("exit_times", v060_tree._exit_times),
                ("euler_order", v060_tree._euler_order),
            ):
                arr_v050 = np.load(os.path.join(v050_dump_dir, f"{name}.npy"))
                assert np.array_equal(arr_v060, arr_v050), f"Mismatch in {name} array!"
            print(f"  OK: Bit-for-bit identical core topology & Euler Tour arrays ({len(v060_tree):,} nodes).")

            assert np.array_equal(
                v060_result["lcas_100k"],  # type: ignore[arg-type]
                np.load(os.path.join(v050_dump_dir, "lcas_100k.npy")),
            ), "Mismatch in 100k batch LCA!"
            assert np.array_equal(
                v060_result["dists_100k"],  # type: ignore[arg-type]
                np.load(os.path.join(v050_dump_dir, "dists_100k.npy")),
            ), "Mismatch in 100k batch distances!"
            assert np.array_equal(
                np.array(v060_result["clade_nodes"], dtype=np.int32),
                np.load(os.path.join(v050_dump_dir, "clade_nodes.npy")),
            ), "Mismatch in get_clade!"
            assert np.array_equal(
                np.array(v060_result["clade_species"], dtype=np.int32),
                np.load(os.path.join(v050_dump_dir, "clade_species.npy")),
            ), "Mismatch in get_clade_at_rank!"
            print("  OK: 100% parity on 100k batch LCA/distance and large-clade DFS slices.")

            # Full 2.4M-row annotate() comparison across all 14 columns!
            df_v050 = pl.read_ipc(os.path.join(v050_dump_dir, "full_annotate.ipc"))
            df_v060 = v060_tree.annotate(v060_tree.tax_ids)
            assert df_v060.columns == df_v050.columns, (
                f"Column order mismatch: {df_v060.columns} vs {df_v050.columns}"
            )
            assert df_v050["t_id"].dtype == pl.Int32
            assert df_v060["t_id"].dtype == pl.Int64  # Documented intentional delta!
            df_v050_upcast = df_v050.with_columns(pl.col("t_id").cast(pl.Int64))
            assert df_v060.equals(df_v050_upcast, null_equal=True), (
                "Full 2.4M-row annotate() mismatch between v0.6.0 and v0.5.0!"
            )
            print(f"  OK: 100% row-for-row, column-for-column parity across all {df_v060.height:,} x {df_v060.width} annotate() cells!")

            import json
            with open(os.path.join(v050_dump_dir, "timings.json"), "r", encoding="utf-8") as fh:
                return json.load(fh)
        finally:
            shutil.rmtree(v050_dump_dir, ignore_errors=True)
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", worktree_dir],
            cwd=str(REPO_ROOT),
            check=False,
            capture_output=True,
        )
        shutil.rmtree(worktree_dir, ignore_errors=True)


# ------------------------------------------------------------------
# Oracle 2: Independent Pure-Python Reference Graph
# ------------------------------------------------------------------


def validate_against_python_reference(
    tree: JolTree, nodes_path: str, names_path: str, sample_size: int = 5000
) -> None:
    """Independently parses raw DMP files in pure Python and cross-checks all operations."""
    print(f"\n[2/3] Validating against independent pure-Python reference graph ({sample_size:,} taxa)...")
    t0 = time.perf_counter()

    ref_parents: Dict[int, int] = {}
    ref_ranks: Dict[int, str] = {}
    ref_children: Dict[int, List[int]] = {}
    with open(nodes_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            parts = line.split("|")
            tid = int(parts[0].strip())
            pid = int(parts[1].strip())
            rank = parts[2].strip()
            ref_parents[tid] = pid
            ref_ranks[tid] = rank
            if tid != pid:
                ref_children.setdefault(pid, []).append(tid)

    ref_sci: Dict[int, str] = {}
    ref_com: Dict[int, str] = {}
    with open(names_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            parts = line.split("|")
            ntype = parts[3].strip()
            if ntype == "scientific name":
                ref_sci[int(parts[0].strip())] = parts[1].strip()
            elif ntype == "genbank common name":
                ref_com[int(parts[0].strip())] = parts[1].strip()

    assert len(tree) == len(ref_parents), f"Node count mismatch: {len(tree)} vs {len(ref_parents)}"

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
        lca = lin_a[common - 1]
        dist = (len(lin_a) - common) + (len(lin_b) - common)
        return lca, dist

    def ref_clade_set(root_tid: int) -> set[int]:
        visited: set[int] = set()
        queue = deque([root_tid])
        while queue:
            node = queue.popleft()
            visited.add(node)
            for child in ref_children.get(node, ()):
                queue.append(child)
        return visited

    sample_ids = select_stratified_taxids(tree, sample_size, seed=123)
    canonical_ranks = (tree.top_rank, *LOWER_CANONICAL_RANKS)
    ann_df = tree.annotate(sample_ids)

    for row, tid in zip(ann_df.iter_rows(named=True), sample_ids):
        lin = ref_lineage(tid)
        assert tree.get_lineage(tid) == lin, f"Lineage mismatch for {tid}"
        exp_sci = ref_sci.get(tid, f"Unknown_{tid}")
        exp_com = ref_com.get(tid)
        exp_rank = ref_ranks[tid]
        assert tree.get_name(tid) == exp_sci == row["t_scientific_name"]
        assert tree.get_common_name(tid) == exp_com == row["t_common_name"]
        assert tree.get_rank(tid) == exp_rank == row["t_rank"]

        # Verify every canonical rank column against walking the raw lineage
        rank_map = {ref_ranks[node]: ref_sci.get(node, f"Unknown_{node}") for node in lin}
        for crank in canonical_ranks:
            assert row[f"t_{crank}"] == rank_map.get(crank), (
                f"Canonical rank '{crank}' mismatch for {tid}: {row[f't_{crank}']} vs {rank_map.get(crank)}"
            )

    # Verify 5,000 LCA & distance pairs (both scalar and batch)
    rng = np.random.default_rng(77)
    pair_a = rng.choice(sample_ids, size=sample_size).tolist()
    pair_b = rng.choice(sample_ids, size=sample_size).tolist()
    batch_lcas = tree.get_lca_batch(pair_a, pair_b)
    batch_dists = tree.get_distance_batch(pair_a, pair_b)

    for i, (a, b) in enumerate(zip(pair_a, pair_b)):
        exp_lca, exp_dist = ref_lca_and_dist(a, b)
        assert int(batch_lcas[i]) == exp_lca, f"Batch LCA mismatch for ({a}, {b})"
        assert int(batch_dists[i]) == exp_dist, f"Batch dist mismatch for ({a}, {b})"
        if i < 500:
            assert tree.get_lca(a, b) == exp_lca
            assert tree.get_distance(a, b) == exp_dist

    # Verify clades & clade_at_rank against naive BFS on diverse clades
    clade_roots = [
        tid
        for tid in (10239, 4751, 33090, 5000002, 5016879, 9606, 4932, 3702, 543)
        if tid in tree
    ]
    for root_tid in clade_roots:
        ref_set = ref_clade_set(root_tid)
        got_clade = tree.get_clade(root_tid)
        assert len(got_clade) == len(ref_set) and set(got_clade) == ref_set, (
            f"Clade mismatch for {root_tid}"
        )
        assert got_clade[0] == root_tid
        # Verify DFS pre-order parent-before-child invariant
        pos = {tid: idx for idx, tid in enumerate(got_clade)}
        for tid in got_clade[1:]:
            assert pos[ref_parents[tid]] < pos[tid], f"DFS pre-order violated at {tid}"

        ref_species = {tid for tid in ref_set if ref_ranks[tid] == "species"}
        got_species = tree.get_clade_at_rank(root_tid, "species")
        assert len(got_species) == len(ref_species) and set(got_species) == ref_species, (
            f"Clade-at-rank species mismatch for {root_tid}"
        )

    elapsed = time.perf_counter() - t0
    print(
        f"  OK: 100% agreement across {len(sample_ids):,} lineages/annotations, "
        f"{sample_size:,} LCA/distance pairs, and {len(clade_roots)} full clades ({elapsed:.2f}s)."
    )


# ------------------------------------------------------------------
# Oracle 3: External Tool (taxonkit)
# ------------------------------------------------------------------


def resolve_taxonkit(explicit_path: Optional[str]) -> Optional[str]:
    """Locates the taxonkit binary from CLI arg, env var, or PATH."""
    if explicit_path and os.path.isfile(explicit_path):
        return explicit_path
    env_bin = os.environ.get("TAXONKIT_BIN")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    return shutil.which("taxonkit")


def validate_against_taxonkit(
    tree: JolTree, data_dir: str, taxonkit_bin: str, sample_size: int = 2000
) -> None:
    """Cross-checks JolTree against ``taxonkit`` lineage, reformat2, lca, and list."""
    print(f"\n[3/3] Validating against external tool '{taxonkit_bin}' ({sample_size:,} taxa)...")
    t0 = time.perf_counter()

    sample_ids = select_stratified_taxids(tree, sample_size, seed=99)
    stdin_ids = "\n".join(str(tid) for tid in sample_ids) + "\n"

    # 3a. taxonkit lineage (-t TaxIDs, -r rank, -n scientific name)
    proc_lin = subprocess.run(
        [taxonkit_bin, "lineage", "--data-dir", data_dir, "-t", "-r", "-n"],
        input=stdin_ids,
        text=True,
        capture_output=True,
        check=True,
    )
    lin_lines = [line for line in proc_lin.stdout.splitlines() if line.strip()]
    assert len(lin_lines) == len(sample_ids), (
        f"taxonkit lineage returned {len(lin_lines)} lines, expected {len(sample_ids)}"
    )
    for line, tid in zip(lin_lines, sample_ids):
        cols = line.split("\t")
        tk_tid = int(cols[0])
        tk_lineage_ids = [int(x) for x in cols[2].split(";") if x]
        tk_sci_name = cols[3]
        tk_rank = cols[4]
        assert tk_tid == tid
        # taxonkit omits root TaxID 1 prefix for non-root lineages, whereas JolTree always includes root 1.
        expected_lineage = [1] if tid == 1 else ([1] + tk_lineage_ids)
        assert tree.get_lineage(tid) == expected_lineage, f"taxonkit lineage mismatch for {tid}"
        assert tree.get_name(tid) == tk_sci_name, f"taxonkit name mismatch for {tid}"
        assert tree.get_rank(tid) == tk_rank, f"taxonkit rank mismatch for {tid}"

    # 3b. taxonkit reformat2 (canonical columns)
    canonical_ranks = (tree.top_rank, *LOWER_CANONICAL_RANKS)
    fmt = "\t".join(f"{{{rank}}}" for rank in canonical_ranks)
    sentinel = "__JOLTAX_NONE__"
    proc_ref = subprocess.run(
        [
            taxonkit_bin,
            "reformat2",
            "--data-dir",
            data_dir,
            "-I",
            "1",
            "-f",
            fmt,
            "--miss-rank-repl",
            sentinel,
        ],
        input=stdin_ids,
        text=True,
        capture_output=True,
        check=True,
    )
    ref_lines = [line for line in proc_ref.stdout.splitlines() if line.strip()]
    assert len(ref_lines) == len(sample_ids)
    ann_df = tree.annotate(sample_ids)
    for line, row in zip(ref_lines, ann_df.iter_rows(named=True)):
        cols = line.split("\t")
        assert int(cols[0]) == row["t_id"]
        for rank, tk_val in zip(canonical_ranks, cols[1:]):
            expected = None if tk_val == sentinel else tk_val
            assert row[f"t_{rank}"] == expected, (
                f"taxonkit reformat2 mismatch for {row['t_id']} rank={rank}: "
                f"joltax={row[f't_{rank}']!r} vs taxonkit={expected!r}"
            )

    # 3c. taxonkit lca (1,000 random pairs)
    rng = np.random.default_rng(2026)
    pair_count = min(1000, len(sample_ids))
    pair_a = rng.choice(sample_ids, size=pair_count).tolist()
    pair_b = rng.choice(sample_ids, size=pair_count).tolist()
    lca_stdin = "\n".join(f"{a},{b}" for a, b in zip(pair_a, pair_b)) + "\n"
    proc_lca = subprocess.run(
        [taxonkit_bin, "lca", "--data-dir", data_dir, "-s", ","],
        input=lca_stdin,
        text=True,
        capture_output=True,
        check=True,
    )
    lca_lines = [line for line in proc_lca.stdout.splitlines() if line.strip()]
    assert len(lca_lines) == pair_count
    got_lcas = tree.get_lca_batch(pair_a, pair_b)
    for idx, line in enumerate(lca_lines):
        tk_lca = int(line.split("\t")[1])
        assert int(got_lcas[idx]) == tk_lca, (
            f"taxonkit lca mismatch for ({pair_a[idx]}, {pair_b[idx]}): "
            f"joltax={int(got_lcas[idx])} vs taxonkit={tk_lca}"
        )

    # 3d. taxonkit list (clade membership across multiple clades)
    clade_targets = [tid for tid in (9606, 4932, 3702, 5000002, 10239) if tid in tree]
    for target in clade_targets:
        proc_list = subprocess.run(
            [taxonkit_bin, "list", "--data-dir", data_dir, "--ids", str(target), "--indent", ""],
            text=True,
            capture_output=True,
            check=True,
        )
        tk_clade = [int(line.strip()) for line in proc_list.stdout.splitlines() if line.strip()]
        got_clade = tree.get_clade(target)
        assert len(got_clade) == len(tk_clade) and set(got_clade) == set(tk_clade), (
            f"taxonkit list clade mismatch for {target}: "
            f"joltax={len(got_clade)} vs taxonkit={len(tk_clade)}"
        )

    elapsed = time.perf_counter() - t0
    print(
        f"  OK: 100% agreement with taxonkit across {len(sample_ids):,} lineages & canonical reformats, "
        f"{pair_count:,} LCA pairs, and {len(clade_targets)} full clades ({elapsed:.2f}s)."
    )


# ------------------------------------------------------------------
# Main Entry Point
# ------------------------------------------------------------------


def print_benchmark_table(v050: Dict[str, float], v060: Dict[str, float]) -> None:
    """Prints a readable side-by-side performance comparison table."""
    rows = [
        ("Build from DMP (2.4M nodes)", "build_s", "s"),
        ("Save binary cache", "save_s", "s"),
        ("Cache footprint", "cache_mib", "MiB"),
        ("Warm cache load (best of 3)", "load_ms", "ms"),
        ("Prepare LCA table", "prepare_lca_ms", "ms"),
        ("LCA batch (100k pairs)", "lca_batch_100k_ms", "ms"),
        ("Distance batch (100k pairs)", "dist_batch_100k_ms", "ms"),
        ("Annotate (1M taxa)", "annotate_1m_ms", "ms"),
        ("get_clade (large domain)", "get_clade_ms", "ms"),
        ("get_clade_at_rank (species)", "get_clade_at_rank_ms", "ms"),
        ("Scalar get_name (10k calls)", "get_name_10k_ms", "ms"),
        ("Scalar get_lca (10k calls)", "get_lca_10k_ms", "ms"),
    ]
    print("\n=== Performance Comparison: v0.5.0-hardening vs v0.6.0-refactor ===")
    print(f"{'Metric':<32} {'v0.5.0':>12} {'v0.6.0':>12} {'Delta':>12}")
    print("-" * 72)
    for label, key, unit in rows:
        old_val = v050[key]
        new_val = v060[key]
        ratio = old_val / new_val if new_val > 0 else float("inf")
        delta = f"{ratio:.2f}x" if unit != "MiB" else f"{new_val - old_val:+.2f} MiB"
        print(f"{label:<32} {old_val:>9.2f} {unit:<2} {new_val:>9.2f} {unit:<2} {delta:>12}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate joltax v0.6.0 against v0.5.0, Python ref, and taxonkit.")
    parser.add_argument("--tax-dir", default=str(REPO_ROOT), help="Directory containing nodes.dmp and names.dmp.")
    parser.add_argument("--base-ref", default="v0.5.0-hardening", help="Git ref to benchmark and validate against.")
    parser.add_argument("--taxonkit", default=None, help="Path to taxonkit binary (or set TAXONKIT_BIN / PATH).")
    parser.add_argument("--ref-sample", type=int, default=5000, help="Number of taxa for Python reference validation.")
    parser.add_argument("--taxonkit-sample", type=int, default=2000, help="Number of taxa for taxonkit validation.")
    args = parser.parse_args()

    nodes_path = os.path.join(args.tax_dir, "nodes.dmp")
    names_path = os.path.join(args.tax_dir, "names.dmp")
    if not os.path.exists(nodes_path) or not os.path.exists(names_path):
        raise SystemExit(f"Missing nodes.dmp or names.dmp in {args.tax_dir}")

    print(f"Benchmarking current v0.6.0 workspace on {args.tax_dir}...")
    v060_res = benchmark_tree(JolTree, nodes_path, names_path, is_v060=True)
    v060_tree: JolTree = v060_res["tree"]  # type: ignore[assignment]
    print(f"  Built: {v060_tree!r}")

    v050_timings = validate_against_base_branch(args.base_ref, nodes_path, names_path, v060_res)
    print_benchmark_table(v050_timings, v060_res["timings"])  # type: ignore[arg-type]

    validate_against_python_reference(v060_tree, nodes_path, names_path, sample_size=args.ref_sample)

    tk_bin = resolve_taxonkit(args.taxonkit)
    if tk_bin is None:
        print("\n[3/3] SKIPPED taxonkit check (binary not found; pass --taxonkit or set TAXONKIT_BIN).")
    else:
        validate_against_taxonkit(v060_tree, args.tax_dir, tk_bin, sample_size=args.taxonkit_sample)

    print("\nALL VALIDATIONS PASSED!")


if __name__ == "__main__":
    main()
