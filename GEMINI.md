# Project Context: joltax

This file provides the necessary context for Gemini CLI to maintain the architectural integrity and development momentum of the `joltax` project.

## Project Overview
`joltax` is a vectorized Python library for querying and annotating the NCBI taxonomy (and derivatives like GTDB). It is designed to handle 200,000+ taxa annotations in seconds.

## Architectural Mandates
- **Vectorized Foundation:** All tree properties (parents, depths, ranks) MUST be stored in contiguous NumPy arrays.
- **Euler Tour Indexing:** Use entry/exit timestamps and pre-order `euler_order` array for $O(k)$ clade range queries.
- **Binary Lifting:** Use pre-calculated skip tables for $O(\log N)$ LCA and distance calculations.
- **Error Handling:** All TaxID-based query methods MUST implement a `strict=True` default. If a TaxID is missing from the tree, raise `TaxIDNotFoundError`. If `strict=False`, return standardized "safe" defaults (`None`, `[]`, or `-1`). Missing attributes for valid TaxIDs (e.g., common names) must return `None` and NOT raise an error.
- **Type Guards:** All public API methods MUST use explicit type guards (e.g., `isinstance(tax_id, (int, np.integer))`) to provide helpful `TypeError` messages for incorrect input types.
- **2025 Taxonomy Support:** Must handle the `superkingdom` vs `domain` shift. Ranks are auto-detected during build and enforced as mutually exclusive.
- **Persistence:** Use binary caches (NumPy `.npy`, Apache Arrow `.ipc`, and JSON for metadata) to avoid re-parsing `.dmp` files.
- **Modular Package Structure:** Maintain a clean separation behind the `JolTree` facade (`joltree.py`): `constants.py` (schemas/anchors), `exceptions.py`, `validation.py` (strict type/array guards), `parser.py` (Polars `.dmp` ingestion & static graph validation), `indexing.py` (depths, CSR Euler Tour, canonical maps, binary lifting), `classification.py` (rank-guarded macro groups & root types), and `storage.py` (atomic binary cache I/O & load validation).
- **Join-Safe API:** All methods returning DataFrames for mass annotation (e.g., `annotate`) MUST prefix taxonomic columns with `t_` and use `t_id` for TaxIDs to avoid name collisions during joins.
- **Taxonomy Integrity:** The `build_from_dmp` process should include explicit validation checks for tree integrity (e.g., detecting cycles, orphaned nodes, or multiple canonical ranks in a single lineage) to ensure downstream calculations (like NCA) remain reliable.

## Current State
- [x] Core `JolTree` implementation in `joltax/joltree.py`.
- [x] Vectorized `get_lineage`, `get_clade`, `get_clade_at_rank`, `get_lca`, and `get_distance`.
- [x] `annotate` for mass-annotation (benchmark: ~37s for 2.5M nodes).
- [x] Refactored `__init__` with `tax_dir` and standardized `strict=True` error handling.
- [x] Taxonomy Integrity: Explicit validation checks in `build_from_dmp`.
- [x] **VERSION 0.2.0 RELEASED:** Includes `t_` column prefixes, integrity checks, and modular code refactor.
- [x] Refactored package into modular files (`exceptions.py`, `constants.py`).
- [x] Provenance metadata (build time, source files, versioning).
- [x] Comprehensive test suite in `tests/` using **pytest**.
- [x] User documentation in `README.md` and `USAGE.md`.
- [x] **VERSION 0.5.0 RELEASED:** Hardened core tree, $O(k)$ Euler clade slicing, JSON metadata, dropped `search_name`.
- [x] **VERSION 0.6.0 REFACTOR:** Full modularization behind a lean `JolTree` facade, ~3.3x faster Polars/CSR/pointer-doubling builds, TaxID-agnostic `(name, rank)` clade anchors, `Int64` `t_id` & all-null `strict=False` semantics, strict bool/float/int64 input validation, `pl.Series`/container ergonomics (`len`, `in`, `tax_ids`, `prepare_lca`), consolidated `names.ipc` + atomic/validated cache I/O, and modular gap-free pytest + external (`taxonkit`) validation.

## Pending Roadmap
- [x] **VERSION 0.4.0 RELEASED:** Added `t_macro_group` (Bacteria/Archaea/Viruses/Fungi/Metazoa/Viridiplantae/Protists/Other) to annotation output.
- [ ] **Viral Realm as Domain Alias:** Explore aliasing the viral `realm` rank to the `domain` (or `superkingdom`) rank in `_build_canonical_maps`. Because NCBI describes these two ranks as equivalent for viral taxonomy, projecting `realm` into the `t_domain` column would unify cellular and acellular top-level classifications without altering the underlying tree schema.
- [ ] **Abundance-Weighted DFS Sort:** Implement a `sort_by_weight(tax_ids, weights, cumulative=False)` method. This should perform a hyper-vectorized Pre-order Traversal of the active subtree.
    - *Context:* The `cumulative` flag determines how weights are propagated. If `True`, weights are treated as pre-aggregated clade values (e.g., Kraken `clade` mode). If `False`, the method must bubble up weights from the leaf-most nodes to their ancestors via summation (e.g., Kraken `taxon`/`canonical` modes). This ensures related clades cluster together in a natural, abundance-prioritized tree layout.

## Technical Environment
- **Root Directory:** `/home/daniel/devel/JolTax`
- **Package Modules:** `joltax/` (`joltree.py`, `parser.py`, `indexing.py`, `classification.py`, `storage.py`, `validation.py`, `constants.py`, `exceptions.py`)
- **Dependencies:** `numpy`, `polars` (Python >=3.10)
