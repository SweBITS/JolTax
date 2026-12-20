"""Vectorized tree indexing and query algorithms over dense NumPy arrays.

Implements the core data structures that power joltax's speed:
- Binary-search TaxID <-> dense index lookup without int32 upcasting
- Vectorized pointer-doubling depth computation with exact cycle detection
- Compressed Sparse Row (CSR) iterative Euler Tour for O(k) clade slicing
- Level-order canonical rank ancestor propagation with duplicate-rank validation
- Transposed binary lifting (skip tables) for O(log D) scalar and batch LCA
"""

import logging
from typing import Dict, List, Tuple

import numpy as np

from .constants import INT32_MAX, LOWER_CANONICAL_RANKS
from .exceptions import TaxonomyIntegrityError

logger = logging.getLogger(__name__)


def lookup_index(index_to_id: np.ndarray, tax_id: int) -> int:
    """Finds the dense 0-based internal index of a single TaxID via binary search.

    Guards out-of-range values before casting to ``np.int32`` so that
    ``np.searchsorted`` operates directly on the ``int32`` array rather than
    copying and upcasting the entire 2.5M-element array to ``int64`` on every
    scalar lookup.

    Args:
        index_to_id : Sorted 1D ``int32`` array of all TaxIDs in the tree.
        tax_id      : Scalar integer TaxID to locate.

    Returns:
        The 0-based internal node index, or ``-1`` if ``tax_id`` is absent.
    """
    if tax_id < 0 or tax_id > INT32_MAX or len(index_to_id) == 0:
        return -1

    candidate_idx = int(np.searchsorted(index_to_id, np.int32(tax_id)))
    if candidate_idx < len(index_to_id) and int(index_to_id[candidate_idx]) == tax_id:
        return candidate_idx
    return -1


def lookup_indices(index_to_id: np.ndarray, tax_ids: np.ndarray) -> np.ndarray:
    """Vectorized lookup of dense internal indices for an array of TaxIDs.

    Preserves the fast zero-copy ``int32`` search path when ``tax_ids`` is
    already ``int32``, and safely filters out-of-range values before downcasting
    when ``tax_ids`` is wider (e.g., ``int64``) so large or negative TaxIDs
    never overflow or wrap around.

    Args:
        index_to_id : Sorted 1D ``int32`` array of all TaxIDs in the tree.
        tax_ids     : 1D integer NumPy array of query TaxIDs.

    Returns:
        A 1D ``int32`` NumPy array of internal indices, with ``-1`` for any
        TaxID not present in ``index_to_id``.
    """
    num_queries = len(tax_ids)
    if num_queries == 0:
        return np.array([], dtype=np.int32)
    if len(index_to_id) == 0:
        return np.full(num_queries, -1, dtype=np.int32)

    if tax_ids.dtype == np.int32:
        positions = np.searchsorted(index_to_id, tax_ids)
        in_bounds = positions < len(index_to_id)
        matched = np.zeros(num_queries, dtype=bool)
        matched[in_bounds] = index_to_id[positions[in_bounds]] == tax_ids[in_bounds]
        return np.where(matched, positions, -1).astype(np.int32)

    # Wider integer dtype (e.g., int64): mask to valid int32 range before searchsorted
    # so we never upcast the full index_to_id table or wrap values modulo 2^32.
    result = np.full(num_queries, -1, dtype=np.int32)
    in_int32_range = (tax_ids >= 0) & (tax_ids <= INT32_MAX)
    if np.any(in_int32_range):
        valid_ids = tax_ids[in_int32_range].astype(np.int32)
        positions = np.searchsorted(index_to_id, valid_ids)
        in_bounds = positions < len(index_to_id)
        matched = np.zeros(len(valid_ids), dtype=bool)
        matched[in_bounds] = index_to_id[positions[in_bounds]] == valid_ids[in_bounds]
        result[in_int32_range] = np.where(matched, positions, -1).astype(np.int32)
    return result


def compute_depths(
    parents: np.ndarray,
    root_idx: int,
    index_to_id: np.ndarray,
) -> np.ndarray:
    """Computes node depths from root via vectorized pointer doubling with cycle detection.

    At iteration ``k``, each node maintains an active ancestor pointer ``anc[i]``
    and the accumulated edge count ``dist[i]`` to that ancestor. Updating
    ``dist += dist[anc]`` and ``anc = anc[anc]`` doubles the jump distance on
    every pass. Because ``dist[root_idx] == 0`` and ``parents[root_idx] == root_idx``,
    nodes that reach the root stop accumulating distance automatically.

    A valid tree of ``N`` nodes has depth at most ``N - 1``, so every node must
    converge to ``root_idx`` within ``ceil(log2(N))`` passes (~6 passes for NCBI's
    ~40-level taxonomy). Any node that still has ``anc != root_idx`` afterwards
    belongs to (or feeds into) a cycle.

    Args:
        parents     : 1D ``int32`` parent index array (``parents[root_idx] == root_idx``).
        root_idx    : Dense internal index of the tree root.
        index_to_id : Sorted 1D ``int32`` array mapping internal index -> TaxID
                      (used only for diagnostic error messages on cycles).

    Returns:
        A 1D ``int32`` NumPy array where ``depths[i]`` is the number of edges
        from ``root_idx`` to node ``i``.

    Raises:
        TaxonomyIntegrityError : If a cycle exists in ``parents``.
    """
    logger.info("Calculating node depths...")
    num_nodes = len(parents)
    if num_nodes == 0:
        return np.array([], dtype=np.int32)

    ancestors = parents.copy()
    # Use int64 during doubling so an undetected cycle can never overflow int32
    # before the loop reaches max_steps.
    distances = np.ones(num_nodes, dtype=np.int64)
    distances[root_idx] = 0

    max_steps = max(1, (num_nodes - 1).bit_length())
    for _ in range(max_steps):
        if np.all(ancestors == root_idx):
            return distances.astype(np.int32)
        distances += distances[ancestors]
        ancestors = ancestors[ancestors]

    if np.all(ancestors == root_idx):
        return distances.astype(np.int32)

    # At least one node never converged to root: walk from the first unresolved
    # node until a vertex repeats so the error reports a TaxID actually on the cycle.
    curr = int(np.flatnonzero(ancestors != root_idx)[0])
    seen: set[int] = set()
    while curr not in seen:
        seen.add(curr)
        curr = int(parents[curr])
    raise TaxonomyIntegrityError(
        f"Cycle detected involving TaxID {int(index_to_id[curr])}"
    )


def build_euler_tour(
    parents: np.ndarray,
    root_idx: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds Euler Tour entry/exit timestamps and DFS pre-order array using a CSR tree.

    Instead of allocating ``N`` Python lists for an adjacency list (~2.4M heap
    objects on NCBI), children are packed into a contiguous Compressed Sparse Row
    (CSR) layout via ``np.bincount`` + stable ``np.argsort``. Using a stable sort
    preserves ascending internal-index order among siblings.

    During the iterative DFS, leaf nodes (~85% of a real taxonomy) are assigned
    ``entry == exit == timer`` inline without being pushed onto the traversal
    stack, keeping stack depth bounded by the tree height (~40 on NCBI).

    Args:
        parents  : 1D ``int32`` parent index array (``parents[root_idx] == root_idx``).
        root_idx : Dense internal index of the tree root.

    Returns:
        A 3-tuple ``(entry_times, exit_times, euler_order)`` of ``int32`` arrays
        of length ``N`` such that the clade rooted at node ``u`` is the contiguous
        DFS pre-order slice ``euler_order[entry_times[u] : exit_times[u] + 1]``.
    """
    logger.info("Building Euler Tour index for clade queries...")
    num_nodes = len(parents)
    entry_times = np.zeros(num_nodes, dtype=np.int32)
    exit_times = np.zeros(num_nodes, dtype=np.int32)
    euler_order = np.zeros(num_nodes, dtype=np.int32)

    if num_nodes == 0:
        return entry_times, exit_times, euler_order

    if num_nodes == 1:
        entry_times[root_idx] = 0
        exit_times[root_idx] = 0
        euler_order[0] = root_idx
        return entry_times, exit_times, euler_order

    # 1. Build CSR child adjacency table: children of node u live at
    #    child_nodes[child_offsets[u] : child_offsets[u + 1]].
    all_indices = np.arange(num_nodes, dtype=np.int32)
    non_root_nodes = all_indices[all_indices != root_idx]
    non_root_parents = parents[non_root_nodes]

    child_counts = np.bincount(non_root_parents, minlength=num_nodes)
    child_offsets = np.zeros(num_nodes + 1, dtype=np.int32)
    np.cumsum(child_counts, out=child_offsets[1:])

    # Stable sort groups children by parent while preserving ascending sibling index order.
    child_order = np.argsort(non_root_parents, kind="stable")
    child_nodes = non_root_nodes[child_order]

    # 2. Iterative pre-order DFS over Python lists for minimal per-node overhead.
    #    Using native Python lists here avoids ~5-10x NumPy scalar-indexing overhead
    #    inside the tight traversal loop.
    offsets_list = child_offsets.tolist()
    children_list = child_nodes.tolist()
    next_child = offsets_list[:-1]  # Mutable cursor into each node's CSR child slice
    end_child = offsets_list[1:]

    entry_list = [0] * num_nodes
    exit_list = [0] * num_nodes
    euler_list = [0] * num_nodes

    entry_list[root_idx] = 0
    euler_list[0] = root_idx
    timer = 1

    if next_child[root_idx] == end_child[root_idx]:
        exit_list[root_idx] = 0
    else:
        stack = [root_idx]
        while stack:
            node = stack[-1]
            cursor = next_child[node]
            if cursor < end_child[node]:
                child = children_list[cursor]
                next_child[node] = cursor + 1

                entry_list[child] = timer
                euler_list[timer] = child
                timer += 1

                if next_child[child] == end_child[child]:
                    # Fast path for leaves: exit immediately without touching the stack.
                    exit_list[child] = timer - 1
                else:
                    stack.append(child)
            else:
                exit_list[node] = timer - 1
                stack.pop()

    entry_times[:] = entry_list
    exit_times[:] = exit_list
    euler_order[:] = euler_list
    return entry_times, exit_times, euler_order


def build_canonical_maps(
    parents: np.ndarray,
    depths: np.ndarray,
    ranks: np.ndarray,
    rank_names: List[str],
    top_rank: str,
    root_idx: int,
    index_to_id: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Pre-calculates nearest canonical rank ancestors via level-order propagation.

    Processes the tree level by level from depth 0 down to ``max_depth`` so that
    every parent is resolved before its children. Each depth slice inherits its
    parents' canonical ancestors in vectorized NumPy operations, then records
    nodes whose own rank matches each canonical rank—raising an integrity error
    if a lineage contains duplicate canonical ranks or places a higher canonical
    rank beneath a lower one (e.g., ``genus`` under ``species``).

    Args:
        parents     : 1D ``int32`` parent index array.
        depths      : 1D ``int32`` node depth array.
        ranks       : 1D ``uint8`` node rank code array.
        rank_names  : Sorted list of rank names indexed by ``ranks``.
        top_rank    : Active top-level rank (``'superkingdom'`` or ``'domain'``).
        root_idx    : Dense internal index of the tree root.
        index_to_id : Sorted 1D ``int32`` TaxID array (used for error diagnostics).

    Returns:
        Dictionary mapping each canonical rank name (``top_rank`` followed by
        ``LOWER_CANONICAL_RANKS``) to an ``int32`` array of length ``N`` holding
        the dense index of each node's ancestor at that rank (``-1`` if absent).

    Raises:
        TaxonomyIntegrityError : If any lineage contains duplicate canonical ranks
                                 or an inverted canonical rank ordering.
    """
    logger.info("Pre-calculating canonical rank maps...")
    num_nodes = len(index_to_id)
    canonical_columns = (top_rank, *LOWER_CANONICAL_RANKS)
    canonical_maps: Dict[str, np.ndarray] = {
        rank: np.full(num_nodes, -1, dtype=np.int32) for rank in canonical_columns
    }

    if num_nodes == 0:
        return canonical_maps

    rank_to_code = {name: code for code, name in enumerate(rank_names)}
    present_canonical_ranks: List[Tuple[str, int]] = [
        (rank, rank_to_code[rank])
        for rank in canonical_columns
        if rank in rank_to_code
    ]
    if not present_canonical_ranks:
        return canonical_maps

    # Map each rank code to its canonical hierarchy position (0 = top_rank .. 7 = species,
    # -1 = non-canonical) so we can detect inverted canonical orders in the same pass.
    rank_code_to_level = np.full(len(rank_names), -1, dtype=np.int8)
    for level, rank in enumerate(canonical_columns):
        code = rank_to_code.get(rank)
        if code is not None:
            rank_code_to_level[code] = level

    max_canonical_level = np.full(num_nodes, -1, dtype=np.int8)
    max_canonical_node = np.full(num_nodes, -1, dtype=np.int32)

    # Group node indices by depth so depth d - 1 is always finalized before depth d.
    max_depth = int(np.max(depths))
    depth_order = np.argsort(depths, kind="stable").astype(np.int32)
    depth_counts = np.bincount(depths, minlength=max_depth + 1)
    depth_offsets = np.zeros(max_depth + 2, dtype=np.int64)
    np.cumsum(depth_counts, out=depth_offsets[1:])

    # Depth 0: seed root node if the root itself carries a canonical rank.
    root_rank_code = int(ranks[root_idx])
    root_level = int(rank_code_to_level[root_rank_code])
    if root_level != -1:
        canonical_maps[canonical_columns[root_level]][root_idx] = root_idx
        max_canonical_level[root_idx] = root_level
        max_canonical_node[root_idx] = root_idx

    # Depths 1..max_depth: inherit from parents, then overlay nodes at each rank.
    for depth in range(1, max_depth + 1):
        start = int(depth_offsets[depth])
        end = int(depth_offsets[depth + 1])
        if start == end:
            continue

        level_nodes = depth_order[start:end]
        level_parents = parents[level_nodes]
        level_ranks = ranks[level_nodes]

        for rank, target_code in present_canonical_ranks:
            rank_map = canonical_maps[rank]
            inherited = rank_map[level_parents]
            rank_map[level_nodes] = inherited

            is_target_rank = level_ranks == target_code
            if np.any(is_target_rank):
                matching_nodes = level_nodes[is_target_rank]
                matching_inherited = inherited[is_target_rank]

                # Integrity check 1: a node cannot share a canonical rank with an ancestor.
                duplicate_mask = matching_inherited != -1
                if np.any(duplicate_mask):
                    bad_node = int(matching_nodes[duplicate_mask][0])
                    bad_ancestor = int(matching_inherited[duplicate_mask][0])
                    raise TaxonomyIntegrityError(
                        f"Multiple nodes of canonical rank '{rank}' found in lineage of "
                        f"node {int(index_to_id[bad_node])}. "
                        f"Ancestors: {int(index_to_id[bad_ancestor])} and {int(index_to_id[bad_node])}."
                    )

                rank_map[matching_nodes] = matching_nodes

        # Integrity check 2: canonical ranks must strictly descend along every lineage
        # (e.g., a phylum or genus cannot appear beneath a species).
        parent_max_level = max_canonical_level[level_parents]
        parent_max_node = max_canonical_node[level_parents]
        node_levels = rank_code_to_level[level_ranks]
        is_canonical = node_levels != -1

        if np.any(is_canonical):
            inverted_mask = is_canonical & (node_levels < parent_max_level)
            if np.any(inverted_mask):
                pos = int(np.flatnonzero(inverted_mask)[0])
                bad_node = int(level_nodes[pos])
                anc_node = int(parent_max_node[pos])
                child_rank = canonical_columns[int(node_levels[pos])]
                anc_rank = canonical_columns[int(parent_max_level[pos])]
                raise TaxonomyIntegrityError(
                    f"Inverted canonical rank order in lineage of node {int(index_to_id[bad_node])}: "
                    f"'{child_rank}' (TaxID {int(index_to_id[bad_node])}) appears beneath lower rank "
                    f"'{anc_rank}' (TaxID {int(index_to_id[anc_node])})."
                )

        max_canonical_level[level_nodes] = np.where(
            is_canonical, node_levels, parent_max_level
        )
        max_canonical_node[level_nodes] = np.where(
            is_canonical, level_nodes, parent_max_node
        )

    return canonical_maps


def build_up_table(parents: np.ndarray, depths: np.ndarray) -> np.ndarray:
    """Constructs the transposed binary-lifting ancestor skip table.

    Row ``j`` stores every node's ``2^j``-th ancestor so that vectorized batch
    jumps along a fixed power of two read contiguous memory.

    Args:
        parents : 1D ``int32`` parent index array.
        depths  : 1D ``int32`` node depth array.

    Returns:
        A 2D ``int32`` NumPy array of shape ``(max_log, num_nodes)`` where
        ``up_table[j, i]`` is the ``2^j``-th ancestor of node ``i``.
    """
    logger.info("Initializing binary lifting table...")
    num_nodes = len(parents)
    if num_nodes == 0:
        return np.zeros((1, 0), dtype=np.int32)

    # Exact integer bit-length ensures at least 1 level (2^0 = parents) even for
    # a single-node tree where max_depth == 0, without float log2 rounding quirks.
    max_depth = int(np.max(depths))
    max_log = max(1, max_depth.bit_length())

    up_table = np.empty((max_log, num_nodes), dtype=np.int32)
    up_table[0, :] = parents
    for level in range(1, max_log):
        prev_row = up_table[level - 1, :]
        up_table[level, :] = prev_row[prev_row]

    return up_table


def find_lca_index(
    idx1: int,
    idx2: int,
    parents: np.ndarray,
    depths: np.ndarray,
    up_table: np.ndarray,
) -> int:
    """Computes the dense internal index of the LCA of two valid node indices.

    Args:
        idx1     : First valid dense internal node index.
        idx2     : Second valid dense internal node index.
        parents  : 1D ``int32`` parent index array.
        depths   : 1D ``int32`` node depth array.
        up_table : Precomputed 2D binary-lifting table from :func:`build_up_table`.

    Returns:
        Dense internal index of the Lowest Common Ancestor.
    """
    # Ensure idx1 is the deeper (or equal-depth) node.
    if depths[idx1] < depths[idx2]:
        idx1, idx2 = idx2, idx1

    depth_diff = int(depths[idx1] - depths[idx2])
    max_log = up_table.shape[0]

    # Step 1: Lift the deeper node up until both nodes sit at the same depth.
    for bit in range(max_log):
        if (depth_diff >> bit) & 1:
            idx1 = int(up_table[bit, idx1])

    if idx1 == idx2:
        return idx1

    # Step 2: Binary-lift both nodes in lockstep to just below their LCA.
    for bit in reversed(range(max_log)):
        anc1 = int(up_table[bit, idx1])
        anc2 = int(up_table[bit, idx2])
        if anc1 != anc2:
            idx1 = anc1
            idx2 = anc2

    return int(parents[idx1])


def find_lca_indices_batch(
    idx1: np.ndarray,
    idx2: np.ndarray,
    parents: np.ndarray,
    depths: np.ndarray,
    up_table: np.ndarray,
    root_idx: int,
) -> np.ndarray:
    """Computes dense internal LCA indices for paired index arrays via binary lifting.

    Args:
        idx1     : First 1D ``int32`` array of internal indices (``-1`` means missing).
        idx2     : Second 1D ``int32`` array of internal indices (``-1`` means missing).
        parents  : 1D ``int32`` parent index array.
        depths   : 1D ``int32`` node depth array.
        up_table : Precomputed 2D binary-lifting table from :func:`build_up_table`.
        root_idx : Dense internal index of the root (used as a safe placeholder
                   for missing entries during vectorized array indexing).

    Returns:
        A 1D ``int32`` array of internal LCA node indices, with ``-1`` wherever
        either input index is ``-1``.
    """
    if len(idx1) == 0:
        return np.array([], dtype=np.int32)

    valid_mask = (idx1 != -1) & (idx2 != -1)
    # Short-circuit when no pair is valid (also guards empty trees where depths has size 0).
    if not np.any(valid_mask):
        return np.full(len(idx1), -1, dtype=np.int32)

    safe_idx1 = np.where(valid_mask, idx1, root_idx)
    safe_idx2 = np.where(valid_mask, idx2, root_idx)

    # Step 1: Align both arrays to equal depth by lifting the deeper node in each pair.
    depth1 = depths[safe_idx1]
    depth2 = depths[safe_idx2]
    swap_mask = depth1 < depth2
    if np.any(swap_mask):
        safe_idx1[swap_mask], safe_idx2[swap_mask] = (
            safe_idx2[swap_mask],
            safe_idx1[swap_mask],
        )

    depth_diff = np.abs(depth1 - depth2)
    max_log = up_table.shape[0]
    for bit in range(max_log):
        jump_mask = ((depth_diff >> bit) & 1) == 1
        if np.any(jump_mask):
            safe_idx1[jump_mask] = up_table[bit, safe_idx1[jump_mask]]

    # Step 2: For pairs that have not met yet, binary-lift in lockstep to just below LCA.
    lca_indices = safe_idx1.copy()
    divergent_mask = safe_idx1 != safe_idx2
    if np.any(divergent_mask):
        sub1 = safe_idx1[divergent_mask]
        sub2 = safe_idx2[divergent_mask]

        for bit in reversed(range(max_log)):
            anc1 = up_table[bit, sub1]
            anc2 = up_table[bit, sub2]
            still_different = anc1 != anc2
            if np.any(still_different):
                sub1[still_different] = anc1[still_different]
                sub2[still_different] = anc2[still_different]

        lca_indices[divergent_mask] = parents[sub1]

    lca_indices[~valid_mask] = -1
    return lca_indices


def is_descendant_index(
    node_idx: int,
    ancestor_idx: int,
    entry_times: np.ndarray,
    exit_times: np.ndarray,
    *,
    inclusive: bool = True,
) -> bool:
    """Checks in O(1) whether ``node_idx`` lies inside the Euler Tour clade of ``ancestor_idx``.

    Because DFS pre-order entry timestamps are unique per node, a node ``v`` is
    a descendant of ``u`` iff ``entry[u] <= entry[v] <= exit[u]`` (or strictly
    ``entry[u] < entry[v] <= exit[u]`` when ``inclusive=False``).

    Args:
        node_idx     : Valid dense internal index of the candidate descendant.
        ancestor_idx : Valid dense internal index of the candidate ancestor.
        entry_times  : 1D ``int32`` Euler Tour entry timestamp array.
        exit_times   : 1D ``int32`` Euler Tour exit timestamp array.
        inclusive    : If True, a node counts as a descendant of itself.

    Returns:
        True if ``node_idx`` belongs to the clade rooted at ``ancestor_idx``,
        False otherwise.
    """
    node_entry = int(entry_times[node_idx])
    anc_entry = int(entry_times[ancestor_idx])
    anc_exit = int(exit_times[ancestor_idx])
    if inclusive:
        return anc_entry <= node_entry <= anc_exit
    return anc_entry < node_entry <= anc_exit


def is_descendant_indices_batch(
    node_indices: np.ndarray,
    ancestor_indices: int | np.ndarray,
    entry_times: np.ndarray,
    exit_times: np.ndarray,
    *,
    inclusive: bool = True,
) -> np.ndarray:
    """Vectorized O(1)-per-node clade membership test using Euler Tour intervals.

    Supports both a single scalar ``ancestor_indices`` (broadcast across all
    ``node_indices``) and a 1D array of ``ancestor_indices`` paired element-wise
    with ``node_indices``. Any entry where either index is ``-1`` yields False.

    Args:
        node_indices     : 1D ``int32`` array of candidate descendant indices (``-1`` = missing).
        ancestor_indices : Either a single internal ancestor index (``-1`` = missing)
                           or a same-length 1D ``int32`` array of ancestor indices.
        entry_times      : 1D ``int32`` Euler Tour entry timestamp array.
        exit_times       : 1D ``int32`` Euler Tour exit timestamp array.
        inclusive        : If True, a node counts as a descendant of itself.

    Returns:
        A 1D boolean NumPy array of length ``len(node_indices)``.
    """
    num_queries = len(node_indices)
    if num_queries == 0:
        return np.array([], dtype=bool)

    result = np.zeros(num_queries, dtype=bool)
    if isinstance(ancestor_indices, int):
        if ancestor_indices == -1:
            return result
        valid_mask = node_indices != -1
        if not np.any(valid_mask):
            return result
        anc_entry = int(entry_times[ancestor_indices])
        anc_exit = int(exit_times[ancestor_indices])
        node_entries = entry_times[node_indices[valid_mask]]
        # Integer timestamps let us express strict > as >= (anc_entry + 1).
        lower_bound = anc_entry if inclusive else anc_entry + 1
        result[valid_mask] = (node_entries >= lower_bound) & (node_entries <= anc_exit)
        return result

    valid_mask = (node_indices != -1) & (ancestor_indices != -1)
    if not np.any(valid_mask):
        return result
    node_entries = entry_times[node_indices[valid_mask]]
    anc_entries = entry_times[ancestor_indices[valid_mask]]
    anc_exits = exit_times[ancestor_indices[valid_mask]]
    if inclusive:
        result[valid_mask] = (node_entries >= anc_entries) & (node_entries <= anc_exits)
    else:
        result[valid_mask] = (node_entries > anc_entries) & (node_entries <= anc_exits)
    return result
