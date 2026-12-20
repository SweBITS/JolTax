# JolTax: User Guide & API Documentation

This guide provides a deep dive into the `joltax` package, its core algorithms, and typical workflows.

## Table of Contents
1. [Core Concepts](#core-concepts)
2. [Workflow: How-To Guide](#workflow-how-to-guide)
3. [Command-Line Interface (CLI)](#command-line-interface-cli)
4. [API Reference](#api-reference)
5. [The 2025 Taxonomy Standard & GTDB Support](#the-2025-taxonomy-standard--gtdb-support)

---

## Core Concepts

### Vectorization
`joltax` maps all TaxIDs into a dense, sorted 0-based `int32` index space backed by contiguous NumPy arrays, enabling $O(\log N)$ binary-search lookups and hardware-accelerated batch operations.

### Metadata Storage
Scientific and GenBank common names are stored in a consolidated **Apache Arrow IPC** table (`names.ipc`) via Polars, reducing RAM usage and enabling ~25–35 ms cache loading from disk.

### Euler Tour Indexing
During build, `joltax` builds a Compressed Sparse Row (CSR) child index and runs a single iterative DFS to assign **Entry** and **Exit** timestamps alongside a DFS pre-order array (`euler_order`). A node $v$ is a descendant of $u$ if and only if $\text{entry}[u] \le \text{entry}[v] \le \text{exit}[u]$, allowing clade retrieval via a direct $O(k)$ slice of `euler_order[entry[u] : exit[u] + 1]` in DFS pre-order rather than scanning the entire tree.

### Binary Lifting (Skip Tables)
Finding the Lowest Common Ancestor (LCA) uses binary lifting. Each node stores its $2^k$-th ancestor in a transposed skip table (`(max_log, N)`) so vectorized batch jumps read contiguous memory and resolve hundreds of thousands of pairs in milliseconds.

---

## Workflow: How-To Guide

A typical research workflow involving `joltax` consists of three stages: **Build**, **Query**, and **Annotate**.

### 1. The Build-and-Cache Phase
You only need to build the tree once from NCBI, GTDB, or merged NCBI+GTDB `.dmp` files. Currently, JolTax does not download taxonomy dumps automatically.

```python
import logging
from joltax import JolTree

# Enable logging to see build progress
logging.getLogger("joltax").setLevel(logging.INFO)

# Initial build (~5 seconds for a full 2.4M-node taxonomy)
# Option 1: Point to individual nodes.dmp and names.dmp files
tree = JolTree(
    nodes="taxonomy/nodes.dmp",
    names="taxonomy/names.dmp",
)

# Option 2: Point to a directory containing nodes.dmp and names.dmp
tree = JolTree("taxonomy/")

# Save to a binary cache directory for later use
tree.save("ncbi_cache")
```

### 2. The Daily Research Phase (Fast Loading)
In your daily scripts, you can load the processed cache in tens of milliseconds. `joltax` automatically validates cache version, array lengths, sorting, and root integrity on load.

```python
from joltax import JolTree

# Load the taxonomy
tree = JolTree.load("ncbi_cache")
print(tree)            # JolTree(nodes=2,402,152, top_rank='domain', max_depth=38)
print(len(tree))       # 2402152
print(9606 in tree)    # True

# PERFORMANCE TIP: For latency-sensitive LCA/distance workloads, pre-warm the skip table
tree.prepare_lca()
```

### 3. Analyzing a Clade
Suppose you are studying the diversity of a specific genus or domain.

```python
# 1. Get all nodes within a clade in DFS pre-order (root first)
entero_nodes = tree.get_clade(543)
print(f"Total nodes in Enterobacteriaceae: {len(entero_nodes):,}")

# 2. Get only the TaxIDs of rank "species" within that clade
entero_species = tree.get_clade_at_rank(543, "species")
print(f"Total species in Enterobacteriaceae: {len(entero_species):,}")

# 3. O(1) clade membership test (filter any table to an arbitrary or non-canonical clade)
assert tree.is_descendant(562, 543)  # True (inclusive=True by default)
mask = tree.is_descendant_batch(df["t_id"], 33154, strict=False)  # Opisthokonta mask
opisthokonta_df = df.filter(mask)
```

### 4. Batch LCA & Distance
For large-scale comparisons (tens of thousands to millions of pairs), avoid Python loops and use the vectorized batch methods. Lists, tuples, 1D integer NumPy arrays, and non-null integer Polars `Series` are all accepted. On a full 2.4M-node taxonomy, 100,000 pairs resolve in ~75 ms (~1.3M pairs/second).

```python
import numpy as np

# Resolve 100,000 LCA and distance pairs in ~75 ms each
rng = np.random.default_rng(42)
ids1 = rng.choice(tree.tax_ids, size=100_000)
ids2 = rng.choice(tree.tax_ids, size=100_000)

lcas = tree.get_lca_batch(ids1, ids2)
dists = tree.get_distance_batch(ids1, ids2)
```

### 5. Annotating a Table
Turning a column of TaxIDs into a full taxonomic table uses **Polars** for fast mass annotation.

All output columns are prefixed with `t_` (e.g., `t_phylum`, `t_scientific_name`) to avoid collisions during joins. The `t_id` column is always `pl.Int64` so it joins seamlessly with standard Polars DataFrames without `int32` overflow.

#### Macro Groups & Root Types
`annotate()` includes `t_macro_group` (coarse-grained classification useful for plotting metagenomics datasets) and `t_root` (`"cellular"`, `"acellular"`, or `null`):

- **Bacteria**
- **Archaea**
- **Viruses**
- **Fungi**
- **Metazoa**
- **Viridiplantae**
- **Protists** (any Eukaryote outside Fungi, Metazoa, and Viridiplantae, excluding the eukaryotic taxonomic trunk)
- **Other** (root, cellular organisms, eukaryotic trunk nodes like *Opisthokonta*, unclassified entries, etc.)

Major clade anchors are discovered by `(scientific_name, rank)` rather than hardcoded NCBI TaxIDs, so official NCBI, merged NCBI+GTDB, and standalone sequential-ID GTDB dumps all work identically without TaxID collisions or genus-level homonyms.

```python
import numpy as np
import polars as pl

# Mass annotation: 1,000,000 TaxIDs in < 1 second (~780 ms on a 2.4M-node tree)
tax_ids = np.random.default_rng(42).choice(tree.tax_ids, size=1_000_000)
df = tree.annotate(tax_ids)

# Or annotate a Polars Series directly and join cleanly on Int64 t_id
my_table = pl.DataFrame({"tax_id": [9606, 562, 4932, 2697049], "reads": [120, 450, 85, 310]})
annotated = my_table.join(
    tree.annotate(my_table["tax_id"]),
    left_on="tax_id",
    right_on="t_id",
)
```

Example output for `tree.annotate([9606, 562, 4932, 2697049])` (`t_class`, `t_order`, and `t_family` omitted below for width):

| `t_id` (`i64`) | `t_macro_group` | `t_root` | `t_domain` | `t_kingdom` | `t_phylum` | `t_genus` | `t_species` | `t_scientific_name` | `t_common_name` | `t_rank` |
| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `9606` | Metazoa | cellular | Eukaryota | Metazoa | Chordata | Homo | Homo sapiens | Homo sapiens | human | species |
| `562` | Bacteria | cellular | Bacteria | `null` | Pseudomonadota | Escherichia | Escherichia coli | Escherichia coli | `null` | species |
| `4932` | Fungi | cellular | Eukaryota | Fungi | Ascomycota | Saccharomyces | Saccharomyces cerevisiae | Saccharomyces cerevisiae | brewer's yeast | species |
| `2697049` | Viruses | acellular | `null` | Orthornavirae | Pisuviricota | Betacoronavirus | Betacoronavirus pandemicum | Severe acute respiratory syndrome coronavirus 2 | `null` | no rank |

### 6. Chaining Operations
Because `joltax` methods return standardized Python lists and Polars DataFrames, you can chain operations cleanly:

```python
(
    tree.annotate(tree.get_clade_at_rank(2, "genus"))
    .filter(pl.col("t_family").str.starts_with("Entero"))
    .write_csv("entero_genera.csv")
)
```

### 7. Error Handling (Strict vs. Safe Mode)
By default, `joltax` operates in **Strict Mode** (`strict=True`).

#### `TaxIDNotFoundError`
Raised when a queried TaxID is not present in the tree and `strict=True`.

#### `TaxonomyIntegrityError`
Raised during `build_from_dmp()` or `load()` when structural invariants fail (missing or non-self-parented root, orphan parents, duplicate TaxIDs, cycles, negative or `> int32_max` TaxIDs, `> 255` distinct ranks, duplicate or inverted canonical ranks in a lineage, or corrupt cache arrays).

Non-fatal mismatches between `nodes.dmp` and `names.dmp` (nodes missing a scientific name—assigned `Unknown_<tax_id>`—duplicate name rows, or stray TaxIDs absent from `nodes.dmp`) are surfaced via summary `WARNING` logs under the `joltax.parser` logger.

#### Safe Mode (`strict=False`)
To handle deprecated or missing TaxIDs gracefully, pass `strict=False`:

```python
from joltax import TaxIDNotFoundError

# Default (Strict)
try:
    name = tree.get_name(999999)
except TaxIDNotFoundError:
    print("TaxID missing from taxonomy!")

# Safe Mode (Standardized Defaults)
name = tree.get_name(999999, strict=False)          # None
lineage = tree.get_lineage(999999, strict=False)    # []
lca = tree.get_lca(562, 999999, strict=False)       # None
lcas = tree.get_lca_batch([562, 999999], [561, 2], strict=False)  # array([561, -1])
df = tree.annotate([562, 999999], strict=False)     # All metadata columns are null for 999999
```

**Note:** `strict=True` only triggers when the **TaxID itself is missing**. A valid TaxID without a GenBank common name returns `None` from `get_common_name()` without raising an error.

---

## Command-Line Interface (CLI)

JolTax provides a lightweight, zero-dependency `joltax` CLI (also invokable via `python -m joltax`). All progress logs go to `stderr` so `stdout` remains cleanly pipeable.

### Setting the Taxonomy Source
All query subcommands (`info`, `annotate`, `clade`, `filter`) resolve the taxonomy in this order:
1. `-c` / `--cache <dir>` (explicit cache path—loads in ~25 ms)
2. `--tax-dir <dir>` (one-off build from `nodes.dmp` + `names.dmp`)
3. `JOLTAX_CACHE` environment variable (add `export JOLTAX_CACHE=/path/to/cache` to `~/.bashrc` / `~/.zshrc` to switch defaults across databases)
4. Default user cache directory: **`$XDG_CACHE_HOME/joltax`** (defaults to **`~/.cache/joltax`**)

### Subcommands

#### `joltax build` & `joltax info`
```bash
# Build into the default cache (~/.cache/joltax) so future commands need no flags
joltax build /path/to/taxonomy/

# Or build into a custom directory (useful when keeping multiple databases, e.g., NCBI & GTDB)
joltax build /path/to/gtdb/ -o ~/caches/gtdb_cache/

# Inspect cache provenance, node count, top_rank, and available ranks
joltax info --ranks
joltax info -c ~/caches/gtdb_cache/ --json
```

#### `joltax annotate`
Annotates positional TaxIDs, piped TaxID lists, or `.tsv` / `.csv` / `.parquet` tables (with automatic `.gz` read/write support).

- **Column resolution (`--col`):** Accepts a column name or a 1-based column index (`--col 1`). If omitted on a multi-column table, auto-detects `t_id`, `tax_id`, or `taxid` (case-insensitively).
- **Layout:** By default prepends `[<taxid_col>, t_macro_group .. t_rank, <remaining input cols>]` (replacing any pre-existing colliding `t_*` metadata columns). Pass `--append` to place `t_*` at the right end, or `--annotations-only` to emit only the 14 `t_*` columns.
- **Missing TaxIDs:** Strict by default (exits with status `1` on unknown IDs, matching the Python API). Pass `--allow-missing` (or `--no-strict`) to emit `null` metadata for missing IDs such as Kraken TaxID `0`.

```bash
# Annotate a gzipped TSV table and write gzipped TSV output
joltax annotate counts.tsv.gz --allow-missing -o annotated.tsv.gz

# Annotate positional TaxIDs directly to stdout (TSV)
joltax annotate 9606 562 4932 2697049

# Pipe directly from `joltax clade`
joltax clade 561 | joltax annotate -
```

#### `joltax clade`
Lists all TaxIDs in a clade in DFS pre-order (or an annotated table with `--annotate`):

```bash
joltax clade 543 --rank species
joltax clade 543 --rank genus --annotate -o entero_genera.tsv
```

#### `joltax filter`
Filters a `.tsv` / `.csv` / `.parquet` / `.gz` table (or plain TaxID stream) by $O(1)$ Euler-interval clade membership:

```bash
# Keep only Opisthokonta rows (TaxID 33154)
joltax filter 33154 counts.tsv.gz --allow-missing -o opisthokonta.tsv.gz

# Remove all human (9606) rows using --invert
joltax filter 9606 counts.tsv.gz --invert --allow-missing -o no_human.tsv.gz

# Keep strict descendants only (excluding the ancestor TaxID itself)
joltax filter 543 counts.tsv.gz --exclusive --allow-missing -o entero_children.tsv.gz
```

#### Piping & Chaining in the Shell
Because `stdout` emits clean TSV (or bare TaxIDs) and logs go to `stderr`, `joltax` subcommands compose cleanly with each other and standard Unix tools:

```bash
# Remove human reads (9606), keep only cellular taxa (131567), and annotate into a gzipped TSV
joltax filter 9606 counts.tsv.gz --invert --allow-missing \
  | joltax filter 131567 - --allow-missing \
  | joltax annotate - --allow-missing -o cellular_non_human.tsv.gz

# Extract all genera in Enterobacteriaceae (543), annotate them, and preview the top 10 rows
joltax clade 543 --rank genus | joltax annotate - | head -n 10

# Annotate an ad-hoc TaxID stream directly from another tool
cut -f1 kraken_report.tsv | joltax annotate - --no-header --allow-missing -o kraken_annotated.tsv
```

#### `joltax completion` (Shell Tab-Completion)
Prints or installs static shell tab-completion scripts for `bash`, `zsh`, or `fish` (zero Python startup latency on `<TAB>`):

```bash
# Install to your standard user completion directory
joltax completion bash --install   # ~/.local/share/bash-completion/completions/joltax
joltax completion zsh --install    # ~/.zfunc/_joltax
joltax completion fish --install   # ~/.config/fish/completions/joltax.fish

# Or evaluate directly in your current shell session
eval "$(joltax completion bash)"
```

---

## API Reference

### Initialization, Persistence & Introspection

- **`JolTree(tax_dir=None, nodes=None, names=None)`**: Build a tree from `.dmp` files or initialize an empty tree.
- **`build_from_dmp(nodes: str, names: str) -> None`**: Parse and validate `.dmp` files, atomically replacing internal state.
- **`save(directory: str) -> None`**: Save binary cache (`.npy`, `names.ipc`, `canonical_maps/*.npy`, atomic `metadata.json`).
- **`JolTree.load(directory: str) -> JolTree`**: Load and integrity-check a binary cache (requires cache version `>= 0.6.0`).
- **`len(tree)` / `tax_id in tree` / `repr(tree)`**: Standard Python container size, membership check, and summary string.
- **`tree.tax_ids -> np.ndarray`**: Read-only sorted `int32` view of all TaxIDs in the tree.
- **`tree.top_rank -> str`**: Active top canonical rank (`'domain'` or `'superkingdom'`).
- **`tree.available_ranks -> List[str]`**: Sorted copy of all rank strings present in the tree.
- **`tree.summary -> Dict[str, Any]`**: Provenance and structural summary dictionary.
- **`tree.prepare_lca() -> None`**: Pre-compute the binary-lifting table used by LCA and distance methods.

### Queries & Mass Operations

- **`get_name(tax_id: int, strict: bool = True) -> Optional[str]`**: Scientific name of `tax_id`.
- **`get_common_name(tax_id: int, strict: bool = True) -> Optional[str]`**: GenBank common name, or `None` if unrecorded.
- **`get_rank(tax_id: int, strict: bool = True) -> Optional[str]`**: Taxonomic rank name of `tax_id`.
- **`get_lineage(tax_id: int, strict: bool = True) -> List[int]`**: Full TaxID path from root (`1`) to `tax_id`.
- **`get_clade(tax_id: int, strict: bool = True) -> List[int]`**: All TaxIDs in the clade rooted at `tax_id` in DFS pre-order.
- **`get_clade_at_rank(tax_id: int, rank_name: str, strict: bool = True) -> List[int]`**: All clade descendants matching `rank_name` in DFS pre-order.
- **`is_descendant(tax_id: int, ancestor_id: int, strict: bool = True, inclusive: bool = True) -> bool`**: O(1) Euler-interval check for whether `tax_id` belongs to the clade rooted at `ancestor_id` (`False` if missing when `strict=False`).
- **`is_descendant_batch(tax_ids, ancestor_id, strict: bool = True, inclusive: bool = True) -> np.ndarray`**: Vectorized boolean clade-membership mask against either a single broadcast `ancestor_id` or a paired 1D batch of ancestor IDs (`False` for missing entries when `strict=False`).
- **`get_lca(tax_id_1: int, tax_id_2: int, strict: bool = True) -> Optional[int]`**: Lowest Common Ancestor TaxID of two nodes.
- **`get_distance(tax_id_1: int, tax_id_2: int, strict: bool = True) -> Optional[int]`**: Number of edges between two nodes.
- **`get_lca_batch(ids1, ids2, strict: bool = True) -> np.ndarray`**: Vectorized pairwise LCA (`int32`, `-1` for missing pairs when `strict=False`).
- **`get_distance_batch(ids1, ids2, strict: bool = True) -> np.ndarray`**: Vectorized pairwise edge distance (`int32`, `-1` for missing pairs when `strict=False`).
- **`annotate(tax_ids, strict: bool = True) -> pl.DataFrame`**: Mass-annotate a scalar or 1D batch (`list`, `tuple`, `np.ndarray`, `pl.Series`). Returns `t_id` (`Int64`) plus `t_`-prefixed string metadata columns; missing TaxIDs under `strict=False` receive `null` across all metadata columns.

---

## The 2025 Taxonomy Standard & GTDB Support
As of early 2025, NCBI Taxonomy shifted from `superkingdom` to `domain` and introduced `cellular root` / `acellular root` ranks.

`joltax` handles pre-2025 NCBI, 2025+ NCBI, merged NCBI+GTDB, and standalone GTDB databases uniformly:
1. **Auto-Detection & Mutual Exclusivity:** Enforces that a taxonomy uses either `superkingdom` or `domain` (not both) and names the top canonical column `t_superkingdom` or `t_domain` accordingly.
2. **TaxID-Agnostic Clade Discovery:** Resolves macro-group and root-type anchors by `(scientific_name, rank)` (supporting both standard names and GTDB `d__` / `k__` prefixes), and infers `t_root = "cellular"` from cellular domain clades when standalone GTDB omits a `cellular organisms` node.
