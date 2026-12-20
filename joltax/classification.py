"""Biological root-type and macro-group clade classification.

Resolves high-level biological clades (cellular/acellular roots and coarse
human-meaningful macro groups) using rank-guarded scientific-name matching
rather than hardcoded NCBI TaxIDs. Because only nodes with top-level ranks
(or depth-1 ``no rank``) are inspected, anchor resolution takes microseconds
even on 2.5M-node taxonomies, prevents genus-level homonym collisions, and
works uniformly across pre-2025 NCBI, 2025+ NCBI, merged NCBI+GTDB, and
standalone GTDB dumps.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl

from .constants import (
    CELLULAR_DOMAIN_KEYS,
    CELLULAR_ROOT_ANCHOR,
    CladeAnchor,
    MACRO_GROUP_ANCHORS,
    MACRO_GROUP_CODE,
    ROOT_TYPE_ACELLULAR,
    ROOT_TYPE_CELLULAR,
    ROOT_TYPE_UNDEFINED,
    TRUNK_DESCENDANT_KEYS,
    VIRUSES_ANCHOR,
)

logger = logging.getLogger(__name__)


def find_anchor_index(
    anchor: CladeAnchor,
    scientific_names: pl.Series,
    ranks: np.ndarray,
    depths: np.ndarray,
    rank_names: List[str],
) -> int:
    """Locates the dense internal index of a top-level biological clade anchor.

    Pre-filters to nodes whose rank belongs to ``anchor.allowed_ranks`` (plus
    depth-1 ``'no rank'`` nodes when ``anchor.allow_depth1_no_rank`` is True),
    reducing millions of taxa to a handful of candidates before comparing
    scientific names.

    Args:
        anchor           : Declarative :class:`CladeAnchor` specification.
        scientific_names : Polars ``String`` Series aligned with dense node indices.
        ranks            : 1D ``uint8`` array of node rank codes.
        depths           : 1D ``int32`` array of node depths.
        rank_names       : Sorted list of rank names indexed by ``ranks``.

    Returns:
        The dense 0-based internal index of the matched anchor node, or ``-1``
        if no matching node exists in the taxonomy.
    """
    num_nodes = len(ranks)
    if num_nodes == 0:
        return -1

    rank_to_code = {name: code for code, name in enumerate(rank_names)}
    candidate_mask = np.zeros(num_nodes, dtype=bool)

    allowed_codes = [
        rank_to_code[rank] for rank in anchor.allowed_ranks if rank in rank_to_code
    ]
    if allowed_codes:
        candidate_mask |= np.isin(ranks, np.array(allowed_codes, dtype=np.uint8))

    if anchor.allow_depth1_no_rank and "no rank" in rank_to_code:
        no_rank_code = rank_to_code["no rank"]
        candidate_mask |= (ranks == no_rank_code) & (depths == 1)

    candidate_indices = np.flatnonzero(candidate_mask)
    if len(candidate_indices) == 0:
        return -1

    # Gather only the tiny subset of candidate scientific names (typically < 100 nodes).
    candidate_names = scientific_names.gather(candidate_indices).to_list()
    name_to_indices: Dict[str, List[int]] = {}
    for idx, name in zip(candidate_indices.tolist(), candidate_names):
        if name is not None:
            name_to_indices.setdefault(name, []).append(idx)

    for target_name in anchor.candidate_names:
        matches = name_to_indices.get(target_name)
        if matches:
            if len(matches) > 1:
                # Deterministic tie-breaker: prefer the shallowest node in the tree.
                matches.sort(key=lambda node_idx: (int(depths[node_idx]), node_idx))
                logger.warning(
                    "Multiple nodes matched anchor '%s' (%s); using shallowest internal index %d.",
                    anchor.key,
                    target_name,
                    matches[0],
                )
            return matches[0]

    return -1


def assign_macro_groups(
    parents: np.ndarray,
    scientific_names: pl.Series,
    ranks: np.ndarray,
    depths: np.ndarray,
    rank_names: List[str],
    entry_times: np.ndarray,
    exit_times: np.ndarray,
    euler_order: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Assigns coarse macro-group codes across all nodes via O(k) Euler clade slicing.

    Classification follows three clear stages:
    1. Locate each major clade anchor by ``(scientific_name, rank)``.
    2. Paint Euler Tour subtrees from broadest to most specific so ``Eukaryota``
       first fills with ``Protists``, then ``Fungi``, ``Metazoa``, and
       ``Viridiplantae`` overwrite their own clades, followed by ``Bacteria``,
       ``Archaea``, and ``Viruses``.
    3. Reset the taxonomic trunk (ancestors of all major domains/kingdoms plus
       the ``Eukaryota`` domain node itself) back to ``Other`` (code 0) so trunk
       nodes like *Opisthokonta* or *Eukaryota* are never mislabeled as Protists.

    Args:
        parents          : 1D ``int32`` parent index array.
        scientific_names : Polars ``String`` Series aligned with dense indices.
        ranks            : 1D ``uint8`` rank code array.
        depths           : 1D ``int32`` node depth array.
        rank_names       : Sorted list of rank names indexed by ``ranks``.
        entry_times      : 1D ``int32`` Euler Tour entry timestamps.
        exit_times       : 1D ``int32`` Euler Tour exit timestamps.
        euler_order      : 1D ``int32`` DFS pre-order node index array.

    Returns:
        A 2-tuple ``(macro_groups, anchor_indices)`` where ``macro_groups`` is a
        ``uint8`` array of macro-group codes (indexed by ``MACRO_GROUP_LABELS``)
        and ``anchor_indices`` maps each resolved anchor key to its dense index
        (or ``-1`` if absent).
    """
    logger.info("Identifying macro groups for coarse-grained classification...")
    num_nodes = len(parents)
    other_code = MACRO_GROUP_CODE["Other"]
    macro_groups = np.full(num_nodes, other_code, dtype=np.uint8)
    anchor_indices: Dict[str, int] = {}

    if num_nodes == 0:
        return macro_groups, anchor_indices

    for anchor, label in MACRO_GROUP_ANCHORS:
        anchor_idx = find_anchor_index(
            anchor, scientific_names, ranks, depths, rank_names
        )
        anchor_indices[anchor.key] = anchor_idx

        if anchor_idx != -1:
            entry = int(entry_times[anchor_idx])
            exit_time = int(exit_times[anchor_idx])
            clade_indices = euler_order[entry : exit_time + 1]
            macro_groups[clade_indices] = MACRO_GROUP_CODE[label]
        else:
            logger.warning(
                "Macro group anchor '%s' (names=%s) not found in the taxonomy tree.",
                anchor.key,
                anchor.candidate_names,
            )

    # Clean the taxonomic trunk: reset proper ancestors of every major domain/kingdom
    # as well as the Eukaryota domain node itself to 'Other'.
    logger.info("Refining macro group assignments (cleaning taxonomic trunk)...")
    trunk_indices: set[int] = set()

    eukaryota_idx = anchor_indices.get("Eukaryota", -1)
    if eukaryota_idx != -1:
        trunk_indices.add(eukaryota_idx)

    for key in TRUNK_DESCENDANT_KEYS:
        anchor_idx = anchor_indices.get(key, -1)
        if anchor_idx == -1:
            continue
        curr = int(parents[anchor_idx])
        while True:
            trunk_indices.add(curr)
            parent = int(parents[curr])
            if curr == parent:
                break
            curr = parent

    if trunk_indices:
        macro_groups[list(trunk_indices)] = other_code

    return macro_groups, anchor_indices


def assign_root_types(
    scientific_names: pl.Series,
    ranks: np.ndarray,
    depths: np.ndarray,
    rank_names: List[str],
    entry_times: np.ndarray,
    exit_times: np.ndarray,
    euler_order: np.ndarray,
    anchor_indices: Optional[Dict[str, int]] = None,
) -> np.ndarray:
    """Assigns cellular/acellular root-type codes across all nodes.

    In NCBI and merged NCBI+GTDB taxonomies, ``cellular organisms`` labels the
    entire cellular clade (``1 = 'cellular'``) and ``Viruses`` labels the
    acellular clade (``2 = 'acellular'``). For standalone GTDB taxonomies that
    omit a ``cellular organisms`` intermediate node, cellular status is inferred
    from the ``Bacteria``, ``Archaea``, and ``Eukaryota`` domain clades.

    Args:
        scientific_names : Polars ``String`` Series aligned with dense indices.
        ranks            : 1D ``uint8`` rank code array.
        depths           : 1D ``int32`` node depth array.
        rank_names       : Sorted list of rank names indexed by ``ranks``.
        entry_times      : 1D ``int32`` Euler Tour entry timestamps.
        exit_times       : 1D ``int32`` Euler Tour exit timestamps.
        euler_order      : 1D ``int32`` DFS pre-order node index array.
        anchor_indices   : Optional pre-resolved anchor indices from
                           :func:`assign_macro_groups` to avoid duplicate lookups.

    Returns:
        A 1D ``uint8`` array where ``0`` = undefined/null, ``1`` = ``'cellular'``,
        and ``2`` = ``'acellular'``.
    """
    logger.info("Identifying cellular and acellular root types...")
    num_nodes = len(ranks)
    root_types = np.full(num_nodes, ROOT_TYPE_UNDEFINED, dtype=np.uint8)
    if num_nodes == 0:
        return root_types

    resolved = anchor_indices or {}

    cellular_idx = find_anchor_index(
        CELLULAR_ROOT_ANCHOR, scientific_names, ranks, depths, rank_names
    )
    if cellular_idx != -1:
        entry = int(entry_times[cellular_idx])
        exit_time = int(exit_times[cellular_idx])
        root_types[euler_order[entry : exit_time + 1]] = ROOT_TYPE_CELLULAR
    else:
        # Standalone GTDB fallback: infer 'cellular' from the cellular domains
        # when no 'cellular organisms' wrapper node is present.
        for domain_key in CELLULAR_DOMAIN_KEYS:
            domain_idx = resolved.get(domain_key, -1)
            if domain_idx != -1:
                entry = int(entry_times[domain_idx])
                exit_time = int(exit_times[domain_idx])
                root_types[euler_order[entry : exit_time + 1]] = ROOT_TYPE_CELLULAR

    viruses_idx = resolved.get(VIRUSES_ANCHOR.key, -1)
    if viruses_idx == -1 and VIRUSES_ANCHOR.key not in resolved:
        viruses_idx = find_anchor_index(
            VIRUSES_ANCHOR, scientific_names, ranks, depths, rank_names
        )
    if viruses_idx != -1:
        entry = int(entry_times[viruses_idx])
        exit_time = int(exit_times[viruses_idx])
        root_types[euler_order[entry : exit_time + 1]] = ROOT_TYPE_ACELLULAR

    return root_types
