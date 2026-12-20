"""High-performance vectorized taxonomy tree facade.

Exposes :class:`JolTree`, the primary user-facing entry point for building,
caching, querying, and mass-annotating NCBI and GTDB taxonomies. Heavy lifting
is delegated to focused internal modules:

- :mod:`joltax.parser`         : ``.dmp`` ingestion and static graph validation
- :mod:`joltax.indexing`       : depths, Euler Tour, canonical maps, binary lifting
- :mod:`joltax.classification` : cellular/acellular root types and macro groups
- :mod:`joltax.storage`        : binary cache serialization and load validation
- :mod:`joltax.validation`     : strict scalar and batch input type guards
"""

import datetime
import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import polars as pl

from .classification import assign_macro_groups, assign_root_types
from .constants import (
    LOWER_CANONICAL_RANKS,
    MACRO_GROUP_LABELS,
    MINIMUM_CACHE_VERSION,
    ROOT_TYPE_LABELS,
    __version__,
)
from .exceptions import TaxIDNotFoundError
from .indexing import (
    build_canonical_maps,
    build_euler_tour,
    build_up_table,
    compute_depths,
    find_lca_index,
    find_lca_indices_batch,
    is_descendant_index,
    is_descendant_indices_batch,
    lookup_index,
    lookup_indices,
)
from .parser import parse_dmp_files
from .storage import load_cache, save_cache
from .validation import (
    coerce_tax_id_array,
    is_valid_int_scalar,
    validate_rank_name,
    validate_tax_id,
)

# Attach NullHandler so library logging stays silent unless configured by the caller.
logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

TaxIDInput = Union[int, np.integer]
TaxIDBatchInput = Union[Sequence[int], np.ndarray, pl.Series]


class JolTree:
    """High-performance vectorized representation of a taxonomy tree.

    Stores the entire taxonomy in contiguous, encapsulated NumPy arrays and
    Polars string columns for fast O(log N) lookups, O(k) DFS pre-order clade
    queries, O(log Depth) Lowest Common Ancestor / distance calculations, and
    million-row batch annotation.
    """

    def __init__(
        self,
        tax_dir: Optional[str] = None,
        nodes: Optional[str] = None,
        names: Optional[str] = None,
    ) -> None:
        """Initializes a taxonomy tree, optionally building it from ``.dmp`` files.

        If ``tax_dir`` or both ``nodes`` and ``names`` are provided, the tree is
        built immediately via :meth:`build_from_dmp`. If no paths are passed, an
        empty, query-safe tree is initialized.

        Args:
            tax_dir : Directory containing both ``nodes.dmp`` and ``names.dmp``.
            nodes   : Path to ``nodes.dmp``.
            names   : Path to ``names.dmp``.

        Raises:
            NotADirectoryError     : If ``tax_dir`` does not exist or is not a directory.
            FileNotFoundError      : If ``nodes`` or ``names`` does not exist.
            ValueError             : If only one of ``nodes`` or ``names`` is provided,
                                     or if the taxonomy mixes ``superkingdom`` and ``domain``.
            TaxonomyIntegrityError : If the input ``.dmp`` files violate tree invariants.
        """
        self._init_empty_state()

        nodes_path = nodes
        names_path = names

        if tax_dir is not None:
            if not os.path.isdir(tax_dir):
                raise NotADirectoryError(f"Taxonomy directory not found: {tax_dir}")
            nodes_path = os.path.join(tax_dir, "nodes.dmp")
            names_path = os.path.join(tax_dir, "names.dmp")

        if nodes_path is not None and names_path is not None:
            if not os.path.exists(nodes_path):
                raise FileNotFoundError(f"Taxonomy node file not found: {nodes_path}")
            if not os.path.exists(names_path):
                raise FileNotFoundError(f"Taxonomy names file not found: {names_path}")
            self.build_from_dmp(nodes_path, names_path)
        elif nodes_path is not None or names_path is not None:
            raise ValueError(
                "Both 'nodes' and 'names' must be provided (or 'tax_dir')."
            )

    def _init_empty_state(self) -> None:
        """Resets all internal arrays, metadata, and vectorized lookup caches."""
        # Dense internal TaxID index (sorted ascending) and root position.
        self._index_to_id: np.ndarray = np.array([], dtype=np.int32)
        self._root_idx: int = 0

        # Primary node-aligned structural & classification arrays.
        self._parents: np.ndarray = np.array([], dtype=np.int32)
        self._depths: np.ndarray = np.array([], dtype=np.int32)
        self._ranks: np.ndarray = np.array([], dtype=np.uint8)
        self._root_types: np.ndarray = np.array([], dtype=np.uint8)
        self._macro_groups: np.ndarray = np.array([], dtype=np.uint8)

        # Euler Tour arrays for O(k) DFS pre-order clade queries.
        self._entry_times: np.ndarray = np.array([], dtype=np.int32)
        self._exit_times: np.ndarray = np.array([], dtype=np.int32)
        self._euler_order: np.ndarray = np.array([], dtype=np.int32)

        # Lazily constructed binary-lifting skip table for LCA and distance.
        self._up_table: Optional[np.ndarray] = None

        # Polars string metadata and provenance.
        self._scientific_names: pl.Series = pl.Series(
            "scientific_name", [], dtype=pl.String
        )
        self._common_names: pl.Series = pl.Series("common_name", [], dtype=pl.String)
        self._rank_names: List[str] = []
        self._top_rank: str = "domain"
        self._source_nodes: Optional[str] = None
        self._source_names: Optional[str] = None
        self._build_time: Optional[str] = None

        # Canonical ancestor maps initialized for an empty tree so annotate() is always safe.
        self._canonical_maps: Dict[str, np.ndarray] = {
            rank: np.array([], dtype=np.int32)
            for rank in (self._top_rank, *LOWER_CANONICAL_RANKS)
        }

        # Vectorized lookup tables (prepared immediately, including for empty trees).
        self._sci_names_lookup: pl.Series
        self._com_names_lookup: pl.Series
        self._rank_names_lookup: pl.Series
        self._root_types_lookup: pl.Series
        self._macro_groups_lookup: pl.Series
        self._ranks_extended: np.ndarray
        self._root_types_extended: np.ndarray
        self._macro_groups_extended: np.ndarray
        self._prepare_vectorized_caches()

    # ------------------------------------------------------------------
    # Building & Persistence
    # ------------------------------------------------------------------

    def build_from_dmp(self, nodes: str, names: str) -> None:
        """Parses NCBI or GTDB ``.dmp`` files and builds all vectorized indices.

        Pipeline stages:
        1. Parse and validate ``nodes.dmp`` and ``names.dmp`` into dense arrays.
        2. Compute node depths iteratively via pointer doubling (with cycle checks).
        3. Build the CSR-backed Euler Tour for O(k) clade slicing.
        4. Assign coarse macro groups and cellular/acellular root types via
           rank-guarded scientific-name anchors.
        5. Propagate canonical rank ancestor maps level by level (checking for
           duplicate canonical ranks within any lineage).
        6. Build extended lookup caches for zero-branch vectorized annotation.

        Args:
            nodes : Path to ``nodes.dmp``.
            names : Path to ``names.dmp``.

        Raises:
            FileNotFoundError      : If ``nodes`` or ``names`` does not exist.
            ValueError             : If both ``'superkingdom'`` and ``'domain'``
                                     ranks are present in the taxonomy.
            TaxonomyIntegrityError : If the taxonomy violates any structural invariant.
        """
        if not os.path.exists(nodes):
            raise FileNotFoundError(f"Taxonomy node file not found: {nodes}")
        if not os.path.exists(names):
            raise FileNotFoundError(f"Taxonomy names file not found: {names}")

        build_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        logger.info("Starting taxonomy build at %s...", build_time)

        # Build everything into local variables first so a failed rebuild leaves
        # any existing tree state untouched rather than half-mutated.
        parsed = parse_dmp_files(nodes, names)
        depths = compute_depths(parsed.parents, parsed.root_idx, parsed.index_to_id)
        entry_times, exit_times, euler_order = build_euler_tour(
            parsed.parents, parsed.root_idx
        )
        macro_groups, anchor_indices = assign_macro_groups(
            parents=parsed.parents,
            scientific_names=parsed.scientific_names,
            ranks=parsed.ranks,
            depths=depths,
            rank_names=parsed.rank_names,
            entry_times=entry_times,
            exit_times=exit_times,
            euler_order=euler_order,
        )
        root_types = assign_root_types(
            scientific_names=parsed.scientific_names,
            ranks=parsed.ranks,
            depths=depths,
            rank_names=parsed.rank_names,
            entry_times=entry_times,
            exit_times=exit_times,
            euler_order=euler_order,
            anchor_indices=anchor_indices,
        )
        canonical_maps = build_canonical_maps(
            parents=parsed.parents,
            depths=depths,
            ranks=parsed.ranks,
            rank_names=parsed.rank_names,
            top_rank=parsed.top_rank,
            root_idx=parsed.root_idx,
            index_to_id=parsed.index_to_id,
        )

        # Commit validated state atomically and invalidate any stale LCA table.
        self._index_to_id = parsed.index_to_id
        self._root_idx = parsed.root_idx
        self._parents = parsed.parents
        self._depths = depths
        self._ranks = parsed.ranks
        self._root_types = root_types
        self._macro_groups = macro_groups
        self._entry_times = entry_times
        self._exit_times = exit_times
        self._euler_order = euler_order
        self._scientific_names = parsed.scientific_names
        self._common_names = parsed.common_names
        self._rank_names = parsed.rank_names
        self._top_rank = parsed.top_rank
        self._canonical_maps = canonical_maps
        self._source_nodes = os.path.abspath(nodes)
        self._source_names = os.path.abspath(names)
        self._build_time = build_time
        self._up_table = None

        self._prepare_vectorized_caches()
        logger.info("Taxonomy build complete.")

    def save(self, directory: str) -> None:
        """Saves the vectorized taxonomy and provenance metadata to a binary cache.

        Args:
            directory : Target directory path (created if it does not exist).
        """
        save_cache(
            directory,
            index_to_id=self._index_to_id,
            parents=self._parents,
            depths=self._depths,
            ranks=self._ranks,
            root_types=self._root_types,
            macro_groups=self._macro_groups,
            entry_times=self._entry_times,
            exit_times=self._exit_times,
            euler_order=self._euler_order,
            scientific_names=self._scientific_names,
            common_names=self._common_names,
            canonical_maps=self._canonical_maps,
            rank_names=self._rank_names,
            top_rank=self._top_rank,
            root_idx=self._root_idx,
            build_time=self._build_time,
            source_nodes=self._source_nodes,
            source_names=self._source_names,
        )

    @classmethod
    def load(cls, directory: str) -> "JolTree":
        """Loads a pre-built taxonomy tree from a binary cache directory.

        Args:
            directory : Path to a cache directory created by :meth:`save`.

        Returns:
            An initialized, ready-to-query :class:`JolTree` instance.

        Raises:
            FileNotFoundError      : If required cache files are missing.
            RuntimeError           : If the cache version is incompatible or uses
                                     legacy pickle metadata.
            TaxonomyIntegrityError : If cached arrays fail shape or root validation.
        """
        payload = load_cache(directory)
        tree = cls()
        tree._index_to_id = payload.index_to_id
        tree._root_idx = payload.root_idx
        tree._parents = payload.parents
        tree._depths = payload.depths
        tree._ranks = payload.ranks
        tree._root_types = payload.root_types
        tree._macro_groups = payload.macro_groups
        tree._entry_times = payload.entry_times
        tree._exit_times = payload.exit_times
        tree._euler_order = payload.euler_order
        tree._scientific_names = payload.scientific_names
        tree._common_names = payload.common_names
        tree._canonical_maps = payload.canonical_maps
        tree._rank_names = payload.rank_names
        tree._top_rank = payload.top_rank
        tree._build_time = payload.build_time
        tree._source_nodes = payload.source_nodes
        tree._source_names = payload.source_names
        tree._up_table = None
        tree._prepare_vectorized_caches()
        return tree

    # ------------------------------------------------------------------
    # Container Protocol, Introspection & Pre-warming
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Returns the number of nodes in the taxonomy tree."""
        return len(self._index_to_id)

    def __contains__(self, tax_id: object) -> bool:
        """Checks whether ``tax_id`` exists in the taxonomy tree.

        Non-integer values (including booleans) return ``False`` rather than
        raising ``TypeError``, matching standard Python container semantics.

        Args:
            tax_id : Candidate TaxID to test for membership.

        Returns:
            True if ``tax_id`` is an integer present in the tree, False otherwise.
        """
        if not is_valid_int_scalar(tax_id):
            return False
        return lookup_index(self._index_to_id, int(tax_id)) != -1

    def __repr__(self) -> str:
        """Returns a concise human-readable representation of the tree."""
        max_depth = int(np.max(self._depths)) if len(self._depths) > 0 else 0
        return (
            f"JolTree(nodes={len(self._index_to_id):,}, "
            f"top_rank={self._top_rank!r}, max_depth={max_depth})"
        )

    @property
    def tax_ids(self) -> np.ndarray:
        """Returns a read-only sorted ``int32`` NumPy view of all TaxIDs in the tree."""
        view = self._index_to_id.view()
        view.flags.writeable = False
        return view

    @property
    def top_rank(self) -> str:
        """Returns the detected top canonical rank (``'domain'`` or ``'superkingdom'``)."""
        return self._top_rank

    @property
    def available_ranks(self) -> List[str]:
        """Returns a sorted copy of all taxonomic rank names present in this tree."""
        return list(self._rank_names)

    @property
    def summary(self) -> Dict[str, Any]:
        """Returns a metadata and provenance summary dictionary for this tree."""
        return {
            "node_count": len(self._index_to_id),
            "top_rank": self._top_rank,
            "build_time": self._build_time,
            "source_nodes": self._source_nodes,
            "source_names": self._source_names,
            "package_version": __version__,
            "max_depth": int(np.max(self._depths)) if len(self._depths) > 0 else 0,
            "ranks_present": len(self._rank_names),
        }

    def prepare_lca(self) -> None:
        """Pre-computes the binary-lifting table used by LCA and distance queries.

        LCA and distance methods build this table lazily on first call; invoking
        ``prepare_lca()`` upfront moves that one-time ~35 ms initialization out
        of latency-sensitive query paths.
        """
        if self._up_table is None:
            self._up_table = build_up_table(self._parents, self._depths)

    # ------------------------------------------------------------------
    # Scalar Query Methods
    # ------------------------------------------------------------------

    def get_name(self, tax_id: TaxIDInput, strict: bool = True) -> Optional[str]:
        """Returns the scientific name for a given TaxID.

        Args:
            tax_id : Integer TaxID to look up.
            strict : If True, raise :class:`TaxIDNotFoundError` when ``tax_id``
                     is absent; if False, return ``None``.

        Returns:
            The scientific name string, or ``None`` if absent with ``strict=False``.

        Raises:
            TypeError          : If ``tax_id`` is not an integer (or is a boolean).
            TaxIDNotFoundError : If ``tax_id`` is absent and ``strict=True``.
        """
        idx = self._resolve_scalar_index(tax_id, strict=strict)
        if idx == -1:
            return None
        return self._scientific_names[idx]

    def get_common_name(
        self, tax_id: TaxIDInput, strict: bool = True
    ) -> Optional[str]:
        """Returns the GenBank common name for a given TaxID, if recorded.

        A valid TaxID without a common name always returns ``None`` even when
        ``strict=True``; ``TaxIDNotFoundError`` is raised only if the TaxID
        itself is absent from the tree.

        Args:
            tax_id : Integer TaxID to look up.
            strict : If True, raise :class:`TaxIDNotFoundError` when ``tax_id``
                     is absent; if False, return ``None``.

        Returns:
            The common name string, or ``None`` if unrecorded or absent with
            ``strict=False``.

        Raises:
            TypeError          : If ``tax_id`` is not an integer (or is a boolean).
            TaxIDNotFoundError : If ``tax_id`` is absent and ``strict=True``.
        """
        idx = self._resolve_scalar_index(tax_id, strict=strict)
        if idx == -1:
            return None
        return self._common_names[idx]

    def get_rank(self, tax_id: TaxIDInput, strict: bool = True) -> Optional[str]:
        """Returns the taxonomic rank name for a given TaxID.

        Args:
            tax_id : Integer TaxID to look up.
            strict : If True, raise :class:`TaxIDNotFoundError` when ``tax_id``
                     is absent; if False, return ``None``.

        Returns:
            The rank string (e.g., ``'species'``, ``'genus'``), or ``None`` if
            absent with ``strict=False``.

        Raises:
            TypeError          : If ``tax_id`` is not an integer (or is a boolean).
            TaxIDNotFoundError : If ``tax_id`` is absent and ``strict=True``.
        """
        idx = self._resolve_scalar_index(tax_id, strict=strict)
        if idx == -1:
            return None
        return self._rank_names[int(self._ranks[idx])]

    def get_lineage(self, tax_id: TaxIDInput, strict: bool = True) -> List[int]:
        """Returns the full TaxID path from the root down to ``tax_id``.

        Args:
            tax_id : Integer TaxID to trace.
            strict : If True, raise :class:`TaxIDNotFoundError` when ``tax_id``
                     is absent; if False, return an empty list.

        Returns:
            A list of TaxIDs starting at root (1) and ending at ``tax_id``, or
            ``[]`` if absent with ``strict=False``.

        Raises:
            TypeError          : If ``tax_id`` is not an integer (or is a boolean).
            TaxIDNotFoundError : If ``tax_id`` is absent and ``strict=True``.
        """
        idx = self._resolve_scalar_index(tax_id, strict=strict)
        if idx == -1:
            return []

        lineage: List[int] = []
        root_idx = self._root_idx
        while True:
            lineage.append(int(self._index_to_id[idx]))
            if idx == root_idx:
                break
            idx = int(self._parents[idx])
        return lineage[::-1]

    def get_clade(self, tax_id: TaxIDInput, strict: bool = True) -> List[int]:
        """Returns all TaxIDs in the clade rooted at ``tax_id`` in DFS pre-order.

        Slices the pre-computed Euler Tour array directly in O(k) time, where k
        is the number of nodes in the clade.

        Args:
            tax_id : Root TaxID of the clade.
            strict : If True, raise :class:`TaxIDNotFoundError` when ``tax_id``
                     is absent; if False, return an empty list.

        Returns:
            A list of TaxIDs belonging to the clade in DFS pre-order (root first),
            or ``[]`` if absent with ``strict=False``.

        Raises:
            TypeError          : If ``tax_id`` is not an integer (or is a boolean).
            TaxIDNotFoundError : If ``tax_id`` is absent and ``strict=True``.
        """
        idx = self._resolve_scalar_index(tax_id, strict=strict)
        if idx == -1:
            return []

        entry = int(self._entry_times[idx])
        exit_time = int(self._exit_times[idx])
        clade_indices = self._euler_order[entry : exit_time + 1]
        return self._index_to_id[clade_indices].tolist()

    def get_clade_at_rank(
        self, tax_id: TaxIDInput, rank_name: str, strict: bool = True
    ) -> List[int]:
        """Returns all TaxIDs of a specific rank within the clade rooted at ``tax_id``.

        Slices the Euler Tour array so only the clade's k nodes are scanned
        instead of the entire taxonomy.

        Args:
            tax_id    : Root TaxID of the clade.
            rank_name : Target rank name (e.g., ``'species'``, ``'genus'``).
            strict    : If True, raise :class:`TaxIDNotFoundError` when ``tax_id``
                        is absent; if False, return an empty list.

        Returns:
            A list of matching TaxIDs within the clade in DFS pre-order, or
            ``[]`` if the rank does not exist in the tree, no descendants match,
            or ``tax_id`` is absent with ``strict=False``.

        Raises:
            TypeError          : If ``tax_id`` is not an integer (or is a boolean),
                                 or if ``rank_name`` is not a string.
            TaxIDNotFoundError : If ``tax_id`` is absent and ``strict=True``.
        """
        validated_rank = validate_rank_name(rank_name)
        idx = self._resolve_scalar_index(tax_id, strict=strict)
        if idx == -1:
            return []

        try:
            target_rank_code = self._rank_names.index(validated_rank)
        except ValueError:
            logger.warning(
                "Rank '%s' not found in taxonomy. Available ranks: %s",
                validated_rank,
                self._rank_names,
            )
            return []

        entry = int(self._entry_times[idx])
        exit_time = int(self._exit_times[idx])
        clade_indices = self._euler_order[entry : exit_time + 1]
        matching_indices = clade_indices[self._ranks[clade_indices] == target_rank_code]
        return self._index_to_id[matching_indices].tolist()

    def is_descendant(
        self,
        tax_id: TaxIDInput,
        ancestor_id: TaxIDInput,
        strict: bool = True,
        inclusive: bool = True,
    ) -> bool:
        """Checks in O(1) whether ``tax_id`` belongs to the clade rooted at ``ancestor_id``.

        Uses pre-computed Euler Tour entry/exit timestamps directly without
        walking lineages or materializing clade lists.

        Args:
            tax_id      : Candidate descendant TaxID.
            ancestor_id : Root TaxID of the target clade.
            strict      : If True, raise :class:`TaxIDNotFoundError` when either
                          TaxID is absent; if False, return ``False``.
            inclusive   : If True (default), ``tax_id == ancestor_id`` returns
                          ``True`` (matching :meth:`get_clade` membership). If
                          False, requires ``tax_id`` to be a proper descendant.

        Returns:
            True if ``tax_id`` is a descendant of ``ancestor_id``, False otherwise.

        Raises:
            TypeError          : If either TaxID is not an integer (or is a boolean).
            TaxIDNotFoundError : If either TaxID is absent and ``strict=True``.
        """
        # Validate both argument types before raising TaxIDNotFoundError so invalid
        # types always fail with TypeError consistently with get_lca/get_distance.
        validated_node = validate_tax_id(tax_id, param_name="tax_id")
        validated_anc = validate_tax_id(ancestor_id, param_name="ancestor_id")
        node_idx = lookup_index(self._index_to_id, validated_node)
        anc_idx = lookup_index(self._index_to_id, validated_anc)

        if node_idx == -1 or anc_idx == -1:
            if strict:
                missing = validated_node if node_idx == -1 else validated_anc
                raise TaxIDNotFoundError(
                    f"TaxID {missing} not found in taxonomy tree."
                )
            return False

        return is_descendant_index(
            node_idx, anc_idx, self._entry_times, self._exit_times, inclusive=inclusive
        )

    def get_lca(
        self, tax_id_1: TaxIDInput, tax_id_2: TaxIDInput, strict: bool = True
    ) -> Optional[int]:
        """Finds the Lowest Common Ancestor (LCA) of two TaxIDs.

        Args:
            tax_id_1 : First TaxID.
            tax_id_2 : Second TaxID.
            strict   : If True, raise :class:`TaxIDNotFoundError` if either ID
                       is absent; if False, return ``None``.

        Returns:
            The TaxID of the LCA, or ``None`` if either ID is absent with
            ``strict=False``.

        Raises:
            TypeError          : If either TaxID is not an integer (or is a boolean).
            TaxIDNotFoundError : If either TaxID is absent and ``strict=True``.
        """
        idx1, idx2 = self._resolve_scalar_pair(tax_id_1, tax_id_2, strict=strict)
        if idx1 == -1 or idx2 == -1:
            return None

        self.prepare_lca()
        assert self._up_table is not None
        lca_idx = find_lca_index(idx1, idx2, self._parents, self._depths, self._up_table)
        return int(self._index_to_id[lca_idx])

    def get_distance(
        self, tax_id_1: TaxIDInput, tax_id_2: TaxIDInput, strict: bool = True
    ) -> Optional[int]:
        """Calculates the edge distance (number of hops) between two TaxIDs.

        Args:
            tax_id_1 : First TaxID.
            tax_id_2 : Second TaxID.
            strict   : If True, raise :class:`TaxIDNotFoundError` if either ID
                       is absent; if False, return ``None``.

        Returns:
            The non-negative edge count between the two nodes, or ``None`` if
            either ID is absent with ``strict=False``.

        Raises:
            TypeError          : If either TaxID is not an integer (or is a boolean).
            TaxIDNotFoundError : If either TaxID is absent and ``strict=True``.
        """
        idx1, idx2 = self._resolve_scalar_pair(tax_id_1, tax_id_2, strict=strict)
        if idx1 == -1 or idx2 == -1:
            return None

        self.prepare_lca()
        assert self._up_table is not None
        lca_idx = find_lca_index(idx1, idx2, self._parents, self._depths, self._up_table)
        return int(
            self._depths[idx1] + self._depths[idx2] - 2 * self._depths[lca_idx]
        )

    # ------------------------------------------------------------------
    # Vectorized Batch Methods & Mass Annotation
    # ------------------------------------------------------------------

    def get_lca_batch(
        self,
        ids1: TaxIDBatchInput,
        ids2: TaxIDBatchInput,
        strict: bool = True,
    ) -> np.ndarray:
        """Computes Lowest Common Ancestors for paired sequences of TaxIDs.

        Args:
            ids1   : First sequence, 1D NumPy array, or Polars Series of TaxIDs.
            ids2   : Second sequence, 1D NumPy array, or Polars Series of TaxIDs.
            strict : If True, raise :class:`TaxIDNotFoundError` if any TaxID is
                     absent; if False, missing pairs yield ``-1``.

        Returns:
            A 1D ``int32`` NumPy array of LCA TaxIDs (``-1`` where a pair had a
            missing TaxID under ``strict=False``).

        Raises:
            TypeError          : If ``ids1`` or ``ids2`` is not a valid 1D integer
                                 container or contains non-integer/null elements.
            ValueError         : If inputs are not 1D or have different lengths.
            OverflowError      : If an integer exceeds the signed 64-bit range.
            TaxIDNotFoundError : If any TaxID is absent and ``strict=True``.
        """
        idx1, idx2 = self._resolve_batch_pair(ids1, ids2, strict=strict)
        if len(idx1) == 0:
            return np.array([], dtype=np.int32)

        self.prepare_lca()
        assert self._up_table is not None
        lca_indices = find_lca_indices_batch(
            idx1, idx2, self._parents, self._depths, self._up_table, self._root_idx
        )

        results = np.full(len(idx1), -1, dtype=np.int32)
        valid_mask = lca_indices != -1
        if np.any(valid_mask):
            results[valid_mask] = self._index_to_id[lca_indices[valid_mask]]
        return results

    def get_distance_batch(
        self,
        ids1: TaxIDBatchInput,
        ids2: TaxIDBatchInput,
        strict: bool = True,
    ) -> np.ndarray:
        """Computes pairwise edge distances for paired sequences of TaxIDs.

        Args:
            ids1   : First sequence, 1D NumPy array, or Polars Series of TaxIDs.
            ids2   : Second sequence, 1D NumPy array, or Polars Series of TaxIDs.
            strict : If True, raise :class:`TaxIDNotFoundError` if any TaxID is
                     absent; if False, missing pairs yield ``-1``.

        Returns:
            A 1D ``int32`` NumPy array of edge distances (``-1`` where a pair
            had a missing TaxID under ``strict=False``).

        Raises:
            TypeError          : If ``ids1`` or ``ids2`` is not a valid 1D integer
                                 container or contains non-integer/null elements.
            ValueError         : If inputs are not 1D or have different lengths.
            OverflowError      : If an integer exceeds the signed 64-bit range.
            TaxIDNotFoundError : If any TaxID is absent and ``strict=True``.
        """
        idx1, idx2 = self._resolve_batch_pair(ids1, ids2, strict=strict)
        if len(idx1) == 0:
            return np.array([], dtype=np.int32)

        self.prepare_lca()
        assert self._up_table is not None
        lca_indices = find_lca_indices_batch(
            idx1, idx2, self._parents, self._depths, self._up_table, self._root_idx
        )

        distances = np.full(len(idx1), -1, dtype=np.int32)
        valid_mask = lca_indices != -1
        if np.any(valid_mask):
            valid_idx1 = idx1[valid_mask]
            valid_idx2 = idx2[valid_mask]
            valid_lca = lca_indices[valid_mask]
            distances[valid_mask] = (
                self._depths[valid_idx1]
                + self._depths[valid_idx2]
                - 2 * self._depths[valid_lca]
            )
        return distances

    def is_descendant_batch(
        self,
        tax_ids: TaxIDBatchInput,
        ancestor_id: Union[TaxIDInput, TaxIDBatchInput],
        strict: bool = True,
        inclusive: bool = True,
    ) -> np.ndarray:
        """Vectorized O(1)-per-node clade membership check for a batch of TaxIDs.

        Tests each TaxID in ``tax_ids`` against either a single scalar
        ``ancestor_id`` (broadcast across all queries—ideal for filtering large
        tables to an arbitrary clade) or a same-length 1D batch of ancestor IDs.

        Args:
            tax_ids     : Sequence, 1D NumPy array, or Polars Series of candidate
                          descendant TaxIDs.
            ancestor_id : Either a single ancestor TaxID (broadcast) or a
                          same-length sequence, 1D NumPy array, or Polars Series
                          of ancestor TaxIDs.
            strict      : If True, raise :class:`TaxIDNotFoundError` if any TaxID
                          in ``tax_ids`` or ``ancestor_id`` is absent; if False,
                          missing entries evaluate to ``False``.
            inclusive   : If True (default), a node counts as a descendant of
                          itself (matching :meth:`get_clade` membership). If
                          False, requires strict descent.

        Returns:
            A 1D boolean NumPy array of length ``len(tax_ids)``.

        Raises:
            TypeError          : If ``tax_ids`` or ``ancestor_id`` has an invalid
                                 container or non-integer/null element type.
            ValueError         : If array inputs are not 1D or paired batch inputs
                                 have different lengths.
            OverflowError      : If an integer exceeds the signed 64-bit range.
            TaxIDNotFoundError : If any TaxID is absent and ``strict=True``.
        """
        node_arr = coerce_tax_id_array(tax_ids, "tax_ids")
        node_indices = lookup_indices(self._index_to_id, node_arr)

        if is_valid_int_scalar(ancestor_id):
            anc_idx = self._resolve_scalar_index(
                ancestor_id, strict=strict, param_name="ancestor_id"
            )
            if strict:
                missing_nodes = node_arr[node_indices == -1]
                if len(missing_nodes) > 0:
                    raise TaxIDNotFoundError(
                        f"TaxID {int(missing_nodes[0])} (and possibly others) "
                        "not found in taxonomy tree."
                    )
            return is_descendant_indices_batch(
                node_indices,
                anc_idx,
                self._entry_times,
                self._exit_times,
                inclusive=inclusive,
            )

        if not isinstance(ancestor_id, (list, tuple, np.ndarray, pl.Series)):
            raise TypeError(
                "ancestor_id must be an integer, list, tuple, 1D numpy array, or Polars Series, "
                f"got {type(ancestor_id).__name__}"
            )

        anc_arr = coerce_tax_id_array(ancestor_id, "ancestor_id")
        if node_arr.shape != anc_arr.shape:
            raise ValueError(
                f"Input arrays must have the same shape, got {node_arr.shape} and {anc_arr.shape}."
            )
        anc_indices = lookup_indices(self._index_to_id, anc_arr)

        if strict:
            missing_nodes = node_arr[node_indices == -1]
            missing_ancs = anc_arr[anc_indices == -1]
            if len(missing_nodes) > 0 or len(missing_ancs) > 0:
                first_missing = int(
                    missing_nodes[0] if len(missing_nodes) > 0 else missing_ancs[0]
                )
                raise TaxIDNotFoundError(
                    f"TaxID {first_missing} (and possibly others) not found in taxonomy tree."
                )

        return is_descendant_indices_batch(
            node_indices,
            anc_indices,
            self._entry_times,
            self._exit_times,
            inclusive=inclusive,
        )

    def annotate(
        self,
        tax_ids: Union[TaxIDInput, TaxIDBatchInput],
        strict: bool = True,
    ) -> pl.DataFrame:
        """Annotates one or more TaxIDs with canonical lineages and metadata.

        Uses pre-computed canonical ancestor maps and Polars vectorized
        ``gather`` to annotate millions of rows in under a second. All output
        columns are prefixed with ``t_`` to prevent collisions during joins, and
        ``t_id`` always uses ``pl.Int64`` to match Polars' default integer
        column dtype without int32 overflow.

        When ``strict=False``, any TaxID not present in the tree receives
        ``null`` across **all** metadata columns (``t_macro_group``, ``t_root``,
        all canonical ranks, ``t_scientific_name``, ``t_common_name``, and
        ``t_rank``).

        Args:
            tax_ids : A single integer TaxID, or a ``list``, ``tuple``, 1D NumPy
                      array, or Polars ``Series`` of integer TaxIDs.
            strict  : If True, raise :class:`TaxIDNotFoundError` if any TaxID is
                      absent from the tree.

        Returns:
            A Polars DataFrame with columns ``['t_id', 't_macro_group', 't_root',
            't_<top_rank>', 't_kingdom', ..., 't_species', 't_scientific_name',
            't_common_name', 't_rank']``.

        Raises:
            TypeError          : If ``tax_ids`` has an invalid container/element type.
            ValueError         : If a NumPy array input is not 1-dimensional.
            OverflowError      : If an integer exceeds the signed 64-bit range.
            TaxIDNotFoundError : If any TaxID is absent and ``strict=True``.
        """
        ids_arr = coerce_tax_id_array(tax_ids, "tax_ids", allow_scalar=True)
        indices = lookup_indices(self._index_to_id, ids_arr)

        if strict:
            missing_mask = indices == -1
            if np.any(missing_mask):
                first_missing = int(ids_arr[missing_mask][0])
                raise TaxIDNotFoundError(
                    f"TaxID {first_missing} (and possibly others) not found in taxonomy tree."
                )

        logger.info("Annotating %d taxa...", len(ids_arr))
        canonical_columns = (self._top_rank, *LOWER_CANONICAL_RANKS)

        # Build the exact schema cleanly even for 0-row inputs.
        t_id_series = pl.Series("t_id", ids_arr.astype(np.int64, copy=False), dtype=pl.Int64)
        if len(ids_arr) == 0:
            empty_cols: Dict[str, pl.Series] = {
                "t_id": t_id_series,
                "t_macro_group": pl.Series("t_macro_group", [], dtype=pl.String),
                "t_root": pl.Series("t_root", [], dtype=pl.String),
            }
            for rank in canonical_columns:
                empty_cols[f"t_{rank}"] = pl.Series(f"t_{rank}", [], dtype=pl.String)
            empty_cols["t_scientific_name"] = pl.Series(
                "t_scientific_name", [], dtype=pl.String
            )
            empty_cols["t_common_name"] = pl.Series(
                "t_common_name", [], dtype=pl.String
            )
            empty_cols["t_rank"] = pl.Series("t_rank", [], dtype=pl.String)
            return pl.DataFrame(empty_cols)

        # Missing TaxIDs (-1) are redirected to dummy_idx = len(tree), where every
        # extended lookup table holds a trailing null sentinel.
        valid_mask = indices != -1
        dummy_idx = len(self._index_to_id)
        safe_indices = np.where(valid_mask, indices, dummy_idx).astype(np.int32)

        columns: Dict[str, pl.Series] = {"t_id": t_id_series}

        # Coarse macro group and cellular/acellular root type.
        macro_codes = self._macro_groups_extended[safe_indices]
        columns["t_macro_group"] = self._macro_groups_lookup.gather(macro_codes)

        root_codes = self._root_types_extended[safe_indices]
        columns["t_root"] = self._root_types_lookup.gather(root_codes)

        # Canonical lineage ranks (domain/superkingdom .. species).
        for rank in canonical_columns:
            ancestor_indices = np.full(len(ids_arr), dummy_idx, dtype=np.int32)
            if np.any(valid_mask):
                resolved_ancestors = self._canonical_maps[rank][indices[valid_mask]]
                ancestor_indices[valid_mask] = np.where(
                    resolved_ancestors != -1, resolved_ancestors, dummy_idx
                )
            columns[f"t_{rank}"] = self._sci_names_lookup.gather(ancestor_indices)

        # Direct metadata for each queried TaxID.
        columns["t_scientific_name"] = self._sci_names_lookup.gather(safe_indices)
        columns["t_common_name"] = self._com_names_lookup.gather(safe_indices)

        rank_codes = self._ranks_extended[safe_indices]
        columns["t_rank"] = self._rank_names_lookup.gather(rank_codes)

        return pl.DataFrame(columns)

    # ------------------------------------------------------------------
    # Internal Resolution & Cache Helpers
    # ------------------------------------------------------------------

    def _prepare_vectorized_caches(self) -> None:
        """Builds extended lookup tables with trailing ``null`` sentinels.

        Appending a single ``None`` sentinel to each Polars string table (and a
        matching sentinel pointer at index ``N`` in each code array) lets
        :meth:`annotate` resolve both valid and missing TaxIDs in a single
        branchless vectorized ``gather`` without mutating the primary series.
        """
        logger.info("Preparing vectorized lookup caches...")
        null_str = pl.Series([None], dtype=pl.String)

        # Use pl.concat rather than in-place Series.append so primary metadata
        # series remain strictly length-aligned with _index_to_id.
        self._sci_names_lookup = pl.concat([self._scientific_names, null_str])
        self._com_names_lookup = pl.concat([self._common_names, null_str])

        # Rank lookup: valid codes 0..R-1 map to rank strings; sentinel R (<= 255) maps to null.
        self._rank_names_lookup = pl.Series(
            self._rank_names + [None], dtype=pl.String
        )
        self._ranks_extended = np.append(
            self._ranks, np.uint8(len(self._rank_names))
        )

        # Root-type lookup: 0 = null, 1 = 'cellular', 2 = 'acellular'.
        self._root_types_lookup = pl.Series(ROOT_TYPE_LABELS, dtype=pl.String)
        self._root_types_extended = np.append(self._root_types, np.uint8(0))

        # Macro-group lookup: 0..M-1 = labels ('Other', ...); sentinel M = null (missing TaxID).
        self._macro_groups_lookup = pl.Series(
            list(MACRO_GROUP_LABELS) + [None], dtype=pl.String
        )
        self._macro_groups_extended = np.append(
            self._macro_groups, np.uint8(len(MACRO_GROUP_LABELS))
        )

    def _resolve_scalar_index(
        self, tax_id: Any, *, strict: bool, param_name: str = "tax_id"
    ) -> int:
        """Validates a scalar TaxID and maps it to its dense internal index."""
        validated_id = validate_tax_id(tax_id, param_name=param_name)
        idx = lookup_index(self._index_to_id, validated_id)
        if idx == -1 and strict:
            raise TaxIDNotFoundError(
                f"TaxID {validated_id} not found in taxonomy tree."
            )
        return idx

    def _resolve_scalar_pair(
        self, tax_id_1: Any, tax_id_2: Any, *, strict: bool
    ) -> Tuple[int, int]:
        """Validates and resolves a pair of scalar TaxIDs."""
        id1 = validate_tax_id(tax_id_1, param_name="tax_id_1")
        id2 = validate_tax_id(tax_id_2, param_name="tax_id_2")
        idx1 = lookup_index(self._index_to_id, id1)
        idx2 = lookup_index(self._index_to_id, id2)

        if strict and (idx1 == -1 or idx2 == -1):
            missing = id1 if idx1 == -1 else id2
            raise TaxIDNotFoundError(
                f"TaxID {missing} not found in taxonomy tree."
            )
        return idx1, idx2

    def _resolve_batch_pair(
        self, ids1: Any, ids2: Any, *, strict: bool
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Validates and resolves paired 1D TaxID batches for LCA/distance methods."""
        arr1 = coerce_tax_id_array(ids1, "ids1")
        arr2 = coerce_tax_id_array(ids2, "ids2")

        if arr1.shape != arr2.shape:
            raise ValueError(
                f"Input arrays must have the same shape, got {arr1.shape} and {arr2.shape}."
            )

        idx1 = lookup_indices(self._index_to_id, arr1)
        idx2 = lookup_indices(self._index_to_id, arr2)

        if strict:
            missing1 = arr1[idx1 == -1]
            missing2 = arr2[idx2 == -1]
            if len(missing1) > 0 or len(missing2) > 0:
                first_missing = int(
                    missing1[0] if len(missing1) > 0 else missing2[0]
                )
                raise TaxIDNotFoundError(
                    f"TaxID {first_missing} (and possibly others) not found in taxonomy tree."
                )

        return idx1, idx2


__all__ = ["JolTree", "MINIMUM_CACHE_VERSION", "__version__"]
