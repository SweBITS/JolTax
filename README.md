<p align="center">
  <img src="https://raw.githubusercontent.com/SweBiTS/JolTax/main/assets/logo.png" alt="joltax logo" width="300">
</p>

<p align="center">
  <a href="https://anaconda.org/bioconda/joltax"><img src="https://img.shields.io/badge/install%20with-bioconda-brightgreen.svg?style=flat-square" alt="Bioconda"></a>
  <a href="https://pypi.org/project/joltax/"><img src="https://img.shields.io/pypi/v/joltax.svg?style=flat-square" alt="PyPI version"></a>
</p>

# JolTax

**A vectorized taxonomy library for Python.**

JolTax is built for working with full-scale taxonomies like NCBI and GTDB (2M+ nodes). It stores the entire tree in contiguous NumPy arrays and Arrow string columns, enabling fast (like a *jolt*) clade queries, batch LCA/distance calculations, and million-row table annotation with Polars.

## Key Features
- **Million-Row Annotation:** Annotate 1,000,000 TaxIDs into a join-safe Polars DataFrame (`t_`-prefixed columns, `Int64` `t_id`) in under 1 second.
- **High-Throughput Batch LCA & Distance:** Compute Lowest Common Ancestor (LCA) and edge distances for hundreds of thousands of TaxID pairs in tens of milliseconds (~75 ms for 100k pairs) via transposed binary lifting.
- **O(k) Clade Queries & O(1) Membership:** Slice all descendants of a TaxID in DFS pre-order in milliseconds, or test clade membership across 1,000,000 rows (`is_descendant_batch`) without materializing the clade.
- **Fast Build & Instant Reload:** Build a full ~2.4M-node taxonomy in ~5 seconds, save a compact binary cache, and reload it in ~25 milliseconds.
- **Lightweight CLI with Tab-Completion:** Annotate or clade-filter `.tsv`, `.csv`, `.parquet`, and `.gz` tables directly from the terminal (`joltax build`, `annotate`, `clade`, `filter`, `info`, `completion`) with zero extra dependencies.
- **NCBI 2025 & GTDB Ready:** Automatically handles `domain` vs. `superkingdom`, cellular/acellular root types, and TaxID-agnostic macro-group classification across NCBI, GTDB, and merged databases.

## Installation

### From Bioconda (Recommended)
```bash
conda install -c bioconda joltax
```

### From PyPI
```bash
pip install joltax
```

Requires: Python `>=3.10`, `numpy`, `polars`.

## Quick Start

```python
import numpy as np
from joltax import JolTree

# Build from NCBI/GTDB DMP files (directory containing nodes.dmp and names.dmp)
tree = JolTree("/path/to/taxonomy/")

# Save a binary cache and reload in ~25 ms
tree.save("taxonomy_cache")
tree = JolTree.load("taxonomy_cache")

# Membership and size checks
assert 9606 in tree
print(f"Loaded {len(tree):,} taxa")

# Annotate scalars, lists, NumPy arrays, or Polars Series (1M rows in < 1 s)
df = tree.annotate([9606, 562, 4932, 2697049])

# Batch LCA & distance across 100,000 TaxID pairs (~75 ms)
rng = np.random.default_rng(42)
ids1 = rng.choice(tree.tax_ids, size=100_000)
ids2 = rng.choice(tree.tax_ids, size=100_000)
lcas = tree.get_lca_batch(ids1, ids2)
dists = tree.get_distance_batch(ids1, ids2)
```

### Example `annotate()` Output

`tree.annotate([9606, 562, 4932, 2697049])` produces a Polars DataFrame with join-safe `t_`-prefixed columns (shown abbreviated for readability; all 8 canonical ranks `t_domain`..`t_species` are included):

| `t_id` (`i64`) | `t_macro_group` | `t_root` | `t_domain` | `t_kingdom` | `t_phylum` | `t_genus` | `t_species` | `t_scientific_name` | `t_common_name` | `t_rank` |
| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `9606` | Metazoa | cellular | Eukaryota | Metazoa | Chordata | Homo | Homo sapiens | Homo sapiens | human | species |
| `562` | Bacteria | cellular | Bacteria | `null` | Pseudomonadota | Escherichia | Escherichia coli | Escherichia coli | `null` | species |
| `4932` | Fungi | cellular | Eukaryota | Fungi | Ascomycota | Saccharomyces | Saccharomyces cerevisiae | Saccharomyces cerevisiae | brewer's yeast | species |
| `2697049` | Viruses | acellular | `null` | Orthornavirae | Pisuviricota | Betacoronavirus | Betacoronavirus pandemicum | Severe acute respiratory syndrome coronavirus 2 | `null` | no rank |

## Command-Line Interface

JolTax ships with a zero-dependency `joltax` CLI (also runnable as `python -m joltax`) supporting `.tsv`, `.csv`, `.parquet`, `.gz`, and Unix stdin/stdout pipes:

```bash
# Build the default cache once (stored in ~/.cache/joltax; override with -o / -c / $JOLTAX_CACHE)
joltax build /path/to/taxonomy/

# Annotate a gzipped TSV table (prepends t_* columns by default)
joltax annotate counts.tsv.gz --allow-missing -o annotated.tsv.gz

# Pipe commands together: strip human hits (9606), then annotate into a gzipped TSV
joltax filter 9606 counts.tsv.gz --invert --allow-missing \
  | joltax annotate - --allow-missing -o non_human_annotated.tsv.gz

# Pipe a clade directly into annotate and inspect the top rows
joltax clade 543 --rank genus | joltax annotate - | head -n 10

# Enable shell tab-completion (bash, zsh, or fish)
joltax completion bash --install
```

## Documentation

For a detailed API reference, CLI guide, and step-by-step examples, see [USAGE.md](https://github.com/SweBiTS/JolTax/blob/main/USAGE.md).
