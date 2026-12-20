"""Binary cache serialization and integrity-checked deserialization.

Persists a built taxonomy tree as contiguous NumPy ``.npy`` arrays, a single
consolidated Apache Arrow IPC file (``names.ipc``) for scientific and common
names, and an atomically written ``metadata.json`` manifest. Loading validates
schema compatibility, rejects legacy pickle caches safely without unpickling,
and verifies array shapes, lengths, and root consistency before constructing
the tree.
"""

from dataclasses import dataclass
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl

from .constants import (
    LOWER_CANONICAL_RANKS,
    MINIMUM_CACHE_VERSION,
    ROOT_TAX_ID,
    TOP_RANK_CANDIDATES,
    __version__,
)
from .exceptions import TaxonomyIntegrityError

logger = logging.getLogger(__name__)

# Core 1D node-aligned NumPy arrays persisted in the cache directory.
_CORE_ARRAY_FILES: Tuple[Tuple[str, str], ...] = (
    ("index_to_id", "index_to_id.npy"),
    ("parents", "parents.npy"),
    ("depths", "depths.npy"),
    ("ranks", "ranks.npy"),
    ("root_types", "root_types.npy"),
    ("macro_groups", "macro_groups.npy"),
    ("entry_times", "entry_times.npy"),
    ("exit_times", "exit_times.npy"),
    ("euler_order", "euler_order.npy"),
)


@dataclass
class CachedTaxonomy:
    """Deserialized and structurally validated payload returned by :func:`load_cache`.

    Attributes:
        index_to_id      : Sorted 1D ``int32`` array of TaxIDs.
        parents          : 1D ``int32`` parent index array.
        depths           : 1D ``int32`` depth array.
        ranks            : 1D ``uint8`` rank code array.
        root_types       : 1D ``uint8`` root-type code array.
        macro_groups     : 1D ``uint8`` macro-group code array.
        entry_times      : 1D ``int32`` Euler Tour entry times.
        exit_times       : 1D ``int32`` Euler Tour exit times.
        euler_order      : 1D ``int32`` DFS pre-order node indices.
        scientific_names : Polars ``String`` Series of scientific names.
        common_names     : Polars ``String`` Series of GenBank common names.
        canonical_maps   : Dict mapping canonical rank name -> ``int32`` ancestor array.
        rank_names       : Sorted list of rank strings.
        top_rank         : Active top canonical rank (``'superkingdom'`` or ``'domain'``).
        root_idx         : Dense internal index of TaxID 1 (0 for empty trees).
        build_time       : ISO-like timestamp string when the tree was built.
        source_nodes     : Original absolute path to ``nodes.dmp``.
        source_names     : Original absolute path to ``names.dmp``.
        saved_version    : Package version recorded in ``metadata.json``.
    """

    index_to_id: np.ndarray
    parents: np.ndarray
    depths: np.ndarray
    ranks: np.ndarray
    root_types: np.ndarray
    macro_groups: np.ndarray
    entry_times: np.ndarray
    exit_times: np.ndarray
    euler_order: np.ndarray
    scientific_names: pl.Series
    common_names: pl.Series
    canonical_maps: Dict[str, np.ndarray]
    rank_names: List[str]
    top_rank: str
    root_idx: int
    build_time: Optional[str]
    source_nodes: Optional[str]
    source_names: Optional[str]
    saved_version: str


def _parse_version_tuple(version_str: Any) -> Tuple[int, ...]:
    """Parses a dotted semantic version string into an integer tuple."""
    if not isinstance(version_str, str):
        return (0, 0, 0)
    parts = version_str.split(".")
    try:
        return tuple(int(part) for part in parts)
    except ValueError:
        return (0, 0, 0)


def save_cache(
    directory: str,
    *,
    index_to_id: np.ndarray,
    parents: np.ndarray,
    depths: np.ndarray,
    ranks: np.ndarray,
    root_types: np.ndarray,
    macro_groups: np.ndarray,
    entry_times: np.ndarray,
    exit_times: np.ndarray,
    euler_order: np.ndarray,
    scientific_names: pl.Series,
    common_names: pl.Series,
    canonical_maps: Dict[str, np.ndarray],
    rank_names: List[str],
    top_rank: str,
    root_idx: int,
    build_time: Optional[str],
    source_nodes: Optional[str],
    source_names: Optional[str],
) -> None:
    """Writes a taxonomy tree's arrays, names, and metadata to a cache directory.

    Removes any stale ``.npy`` files inside ``canonical_maps/`` (for example, an
    old ``superkingdom.npy`` when overwriting a cache with a ``domain`` taxonomy)
    and writes ``metadata.json`` atomically last via ``os.replace`` so an
    interrupted save cannot leave a half-written manifest.

    Args:
        directory        : Target directory path (created if it does not exist).
        index_to_id      : Sorted 1D ``int32`` TaxID array.
        parents          : 1D ``int32`` parent index array.
        depths           : 1D ``int32`` node depth array.
        ranks            : 1D ``uint8`` rank code array.
        root_types       : 1D ``uint8`` root-type code array.
        macro_groups     : 1D ``uint8`` macro-group code array.
        entry_times      : 1D ``int32`` Euler entry times.
        exit_times       : 1D ``int32`` Euler exit times.
        euler_order      : 1D ``int32`` DFS pre-order array.
        scientific_names : Polars ``String`` Series of scientific names.
        common_names     : Polars ``String`` Series of GenBank common names.
        canonical_maps   : Dict of canonical rank name -> ``int32`` ancestor array.
        rank_names       : Sorted list of rank names.
        top_rank         : Active top canonical rank (``'superkingdom'`` or ``'domain'``).
        root_idx         : Dense internal index of TaxID 1.
        build_time       : Build timestamp string (or None for empty tree).
        source_nodes     : Original ``nodes.dmp`` path (or None).
        source_names     : Original ``names.dmp`` path (or None).
    """
    os.makedirs(directory, exist_ok=True)
    logger.info("Saving binary cache to %s...", directory)

    arrays_to_save = {
        "index_to_id": index_to_id,
        "parents": parents,
        "depths": depths,
        "ranks": ranks,
        "root_types": root_types,
        "macro_groups": macro_groups,
        "entry_times": entry_times,
        "exit_times": exit_times,
        "euler_order": euler_order,
    }
    for attr_name, filename in _CORE_ARRAY_FILES:
        np.save(os.path.join(directory, filename), arrays_to_save[attr_name])

    # Consolidate scientific and common names into a single Arrow IPC file.
    names_df = pl.DataFrame(
        {
            "scientific_name": scientific_names.cast(pl.String),
            "common_name": common_names.cast(pl.String),
        }
    )
    names_df.write_ipc(os.path.join(directory, "names.ipc"))

    # Clean stale canonical map files before saving so switching top_rank
    # (e.g., superkingdom -> domain) never leaves orphan .npy files behind.
    maps_dir = os.path.join(directory, "canonical_maps")
    os.makedirs(maps_dir, exist_ok=True)
    expected_map_files = {f"{rank}.npy" for rank in canonical_maps}
    for existing_file in os.listdir(maps_dir):
        if existing_file.endswith(".npy") and existing_file not in expected_map_files:
            os.remove(os.path.join(maps_dir, existing_file))

    for rank, arr in canonical_maps.items():
        np.save(os.path.join(maps_dir, f"{rank}.npy"), arr)

    # Remove legacy separate IPC/pickle files if saving over an older cache dir.
    for legacy_file in ("scientific_names.ipc", "common_names.ipc", "metadata.pkl"):
        legacy_path = os.path.join(directory, legacy_file)
        if os.path.exists(legacy_path):
            os.remove(legacy_path)

    metadata = {
        "schema_version": MINIMUM_CACHE_VERSION,
        "rank_names": rank_names,
        "top_rank": top_rank,
        "root_idx": int(root_idx),
        "canonical_ranks": list(canonical_maps.keys()),
        "provenance": {
            "build_time": build_time,
            "source_nodes": source_nodes,
            "source_names": source_names,
            "package_version": __version__,
            "node_count": len(index_to_id),
            "max_depth": int(np.max(depths)) if len(depths) > 0 else 0,
        },
    }

    # Atomic metadata write via temporary file + os.replace.
    meta_path = os.path.join(directory, "metadata.json")
    tmp_meta_path = os.path.join(directory, ".metadata.json.tmp")
    with open(tmp_meta_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    os.replace(tmp_meta_path, meta_path)


def load_cache(directory: str) -> CachedTaxonomy:
    """Loads and validates a binary taxonomy cache from ``directory``.

    Args:
        directory : Path to a cache directory previously created by :func:`save_cache`.

    Returns:
        A validated :class:`CachedTaxonomy` payload ready to populate a ``JolTree``.

    Raises:
        FileNotFoundError      : If ``metadata.json`` or any required cache file is missing.
        RuntimeError           : If the cache version is incompatible or uses legacy
                                 pickle metadata.
        TaxonomyIntegrityError : If cached arrays have mismatched lengths, invalid
                                 shapes/sorting, or a missing/corrupt root node.
    """
    logger.info("Loading binary cache from %s...", directory)

    meta_json_path = os.path.join(directory, "metadata.json")
    meta_pkl_path = os.path.join(directory, "metadata.pkl")
    if not os.path.exists(meta_json_path):
        if os.path.exists(meta_pkl_path):
            raise RuntimeError(
                "Incompatible taxonomy cache (legacy pickle metadata). "
                f"Minimum required: {MINIMUM_CACHE_VERSION}. "
                "Please rebuild with build_from_dmp()."
            )
        raise FileNotFoundError(f"Taxonomy cache metadata not found: {meta_json_path}")

    try:
        with open(meta_json_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
    except (json.JSONDecodeError, OSError) as exc:
        raise TaxonomyIntegrityError(
            f"Corrupt taxonomy cache metadata file: {meta_json_path}"
        ) from exc

    if not isinstance(meta, dict):
        raise TaxonomyIntegrityError(
            f"Malformed taxonomy cache metadata (expected JSON object): {meta_json_path}"
        )

    provenance = meta.get("provenance", {})
    if not isinstance(provenance, dict):
        raise TaxonomyIntegrityError("Malformed provenance section in metadata.json.")

    saved_version = provenance.get("package_version", "unknown")
    if _parse_version_tuple(saved_version) < _parse_version_tuple(MINIMUM_CACHE_VERSION):
        raise RuntimeError(
            f"Incompatible taxonomy cache. Saved version: {saved_version}, "
            f"Minimum required: {MINIMUM_CACHE_VERSION}. "
            "Please rebuild with build_from_dmp()."
        )

    top_rank = meta.get("top_rank", "domain")
    if top_rank not in TOP_RANK_CANDIDATES:
        raise TaxonomyIntegrityError(
            f"Invalid top_rank '{top_rank}' in cache metadata; expected one of {TOP_RANK_CANDIDATES}."
        )

    rank_names = meta.get("rank_names")
    if not isinstance(rank_names, list) or not all(isinstance(r, str) for r in rank_names):
        raise TaxonomyIntegrityError("Invalid or missing 'rank_names' in cache metadata.")

    # Load all core NumPy arrays safely (allow_pickle=False).
    loaded_arrays: Dict[str, np.ndarray] = {}
    for attr_name, filename in _CORE_ARRAY_FILES:
        file_path = os.path.join(directory, filename)
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Missing required cache array: {file_path}")
        arr = np.load(file_path, allow_pickle=False)
        if arr.ndim != 1:
            raise TaxonomyIntegrityError(
                f"Cache array '{filename}' must be 1D, got shape {arr.shape}."
            )
        loaded_arrays[attr_name] = arr

    index_to_id = loaded_arrays["index_to_id"]
    num_nodes = len(index_to_id)

    for attr_name, filename in _CORE_ARRAY_FILES[1:]:
        if len(loaded_arrays[attr_name]) != num_nodes:
            raise TaxonomyIntegrityError(
                f"Cache array length mismatch: '{filename}' has {len(loaded_arrays[attr_name])} "
                f"entries, expected {num_nodes}."
            )

    # Validate sorted non-negative TaxIDs and root presence for non-empty caches.
    if num_nodes > 0:
        if int(index_to_id[0]) < 0 or (
            num_nodes > 1 and np.any(index_to_id[1:] <= index_to_id[:-1])
        ):
            raise TaxonomyIntegrityError(
                "Cached index_to_id must be strictly ascending non-negative integers."
            )

        root_pos = int(np.searchsorted(index_to_id, np.int32(ROOT_TAX_ID)))
        if root_pos >= num_nodes or int(index_to_id[root_pos]) != ROOT_TAX_ID:
            raise TaxonomyIntegrityError(
                f"TaxID {ROOT_TAX_ID} (root) is missing from cached taxonomy."
            )
        saved_root_idx = meta.get("root_idx", root_pos)
        if saved_root_idx != root_pos:
            raise TaxonomyIntegrityError(
                f"Cached root_idx ({saved_root_idx}) does not match TaxID {ROOT_TAX_ID} "
                f"position ({root_pos})."
            )
        root_idx = root_pos

        parents_arr = loaded_arrays["parents"]
        if int(np.min(parents_arr)) < 0 or int(np.max(parents_arr)) >= num_nodes:
            raise TaxonomyIntegrityError(
                "Cached parents.npy contains out-of-range node indices."
            )
        ranks_arr = loaded_arrays["ranks"]
        if len(rank_names) == 0 or int(np.max(ranks_arr)) >= len(rank_names):
            raise TaxonomyIntegrityError(
                "Cached ranks.npy contains rank codes outside rank_names."
            )
    else:
        root_idx = 0

    # Load consolidated names Arrow IPC table.
    names_ipc_path = os.path.join(directory, "names.ipc")
    if not os.path.exists(names_ipc_path):
        raise FileNotFoundError(f"Missing required cache file: {names_ipc_path}")
    names_df = pl.read_ipc(names_ipc_path)
    if "scientific_name" not in names_df.columns or "common_name" not in names_df.columns:
        raise TaxonomyIntegrityError(
            "Cached names.ipc must contain 'scientific_name' and 'common_name' columns."
        )
    if names_df.height != num_nodes:
        raise TaxonomyIntegrityError(
            f"Cached names.ipc row count ({names_df.height}) does not match node count ({num_nodes})."
        )

    # Load only the canonical rank maps expected for this tree's top_rank.
    maps_dir = os.path.join(directory, "canonical_maps")
    expected_ranks = (top_rank, *LOWER_CANONICAL_RANKS)
    canonical_maps: Dict[str, np.ndarray] = {}
    for rank in expected_ranks:
        map_path = os.path.join(maps_dir, f"{rank}.npy")
        if not os.path.exists(map_path):
            raise FileNotFoundError(f"Missing canonical rank map cache: {map_path}")
        rank_arr = np.load(map_path, allow_pickle=False)
        if rank_arr.ndim != 1 or len(rank_arr) != num_nodes:
            raise TaxonomyIntegrityError(
                f"Canonical rank map '{rank}.npy' has shape {rank_arr.shape}, expected ({num_nodes},)."
            )
        canonical_maps[rank] = rank_arr

    logger.info("Loaded taxonomy cache:")
    logger.info("  Version:       %s", saved_version)
    logger.info("  Build time:    %s", provenance.get("build_time"))
    logger.info("  Node count:    %s", f"{num_nodes:,}")
    logger.info("  Top rank:      %s", top_rank)

    return CachedTaxonomy(
        index_to_id=index_to_id,
        parents=loaded_arrays["parents"],
        depths=loaded_arrays["depths"],
        ranks=loaded_arrays["ranks"],
        root_types=loaded_arrays["root_types"],
        macro_groups=loaded_arrays["macro_groups"],
        entry_times=loaded_arrays["entry_times"],
        exit_times=loaded_arrays["exit_times"],
        euler_order=loaded_arrays["euler_order"],
        scientific_names=names_df["scientific_name"],
        common_names=names_df["common_name"],
        canonical_maps=canonical_maps,
        rank_names=rank_names,
        top_rank=top_rank,
        root_idx=root_idx,
        build_time=provenance.get("build_time"),
        source_nodes=provenance.get("source_nodes"),
        source_names=provenance.get("source_names"),
        saved_version=saved_version,
    )
