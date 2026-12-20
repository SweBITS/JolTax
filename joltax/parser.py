"""NCBI and GTDB ``.dmp`` file parser with structural graph validation.

Uses Polars' multi-threaded Rust CSV reader for fast ingestion of multi-million-row
``nodes.dmp`` and ``names.dmp`` files, followed by vectorized NumPy validation and
dense 0-based internal indexing.
"""

from dataclasses import dataclass
import logging
from typing import List, Optional, Tuple

import numpy as np
import polars as pl

from .constants import INT32_MAX, MAX_RANKS, ROOT_TAX_ID
from .exceptions import TaxonomyIntegrityError

logger = logging.getLogger(__name__)


@dataclass
class ParsedTaxonomy:
    """Validated, densely indexed raw taxonomy structure produced from ``.dmp`` files.

    Attributes:
        index_to_id      : Sorted 1D ``int32`` array mapping internal index -> TaxID.
        parents          : 1D ``int32`` array mapping internal index -> parent internal index.
        ranks            : 1D ``uint8`` array mapping internal index -> rank code in ``rank_names``.
        rank_names       : Alphabetically sorted list of unique rank strings in the taxonomy.
        top_rank         : Detected top canonical rank (``'superkingdom'`` or ``'domain'``).
        root_idx         : Dense internal index of ``ROOT_TAX_ID`` (TaxID 1).
        scientific_names : Polars ``String`` Series aligned with ``index_to_id``.
        common_names     : Polars ``String`` Series of GenBank common names (null where absent).
    """

    index_to_id: np.ndarray
    parents: np.ndarray
    ranks: np.ndarray
    rank_names: List[str]
    top_rank: str
    root_idx: int
    scientific_names: pl.Series
    common_names: pl.Series


def _count_leading_blank_lines(path: str) -> Optional[int]:
    """Counts leading empty/whitespace-only lines before the first data row.

    Skipping leading blank lines via ``skip_lines`` ensures Polars infers the
    pipe-delimited column count from the first real record in both Polars 1.x
    and Polars 2.x.

    Args:
        path : Filesystem path to a ``.dmp`` file.

    Returns:
        Number of leading blank lines, or ``None`` if the file contains no
        non-blank lines at all.
    """
    skipped = 0
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                return skipped
            skipped += 1
    return None


def parse_nodes_dmp(nodes_path: str) -> pl.DataFrame:
    """Parses ``nodes.dmp`` into a validated 3-column Polars DataFrame.

    Reads the pipe-delimited NCBI/GTDB ``nodes.dmp`` format, ignores blank lines,
    and verifies that every non-blank row contains valid integer ``tax_id`` and
    ``parent_id`` columns alongside a ``rank`` string.

    Args:
        nodes_path : Filesystem path to ``nodes.dmp``.

    Returns:
        A Polars DataFrame with columns ``tax_id`` (``Int64``),
        ``parent_id`` (``Int64``), and ``rank`` (``String``).

    Raises:
        TaxonomyIntegrityError : If the file is empty or contains malformed rows.
    """
    logger.info("Parsing nodes from %s...", nodes_path)
    leading_blanks = _count_leading_blank_lines(nodes_path)
    if leading_blanks is None:
        raise TaxonomyIntegrityError(
            f"Taxonomy node file is empty (TaxID {ROOT_TAX_ID} root is missing): {nodes_path}"
        )

    try:
        # infer_schema_length=0 forces all columns to pl.String without depending
        # on Polars 1.x (column_1..) vs Polars 2.x (column_0..) default names.
        raw = pl.read_csv(
            nodes_path,
            separator="|",
            has_header=False,
            quote_char=None,
            skip_lines=leading_blanks,
            columns=[0, 1, 2],
            infer_schema_length=0,
            null_values=[],
            truncate_ragged_lines=True,
            encoding="utf8",
        )
    except pl.exceptions.NoDataError as exc:
        raise TaxonomyIntegrityError(
            f"Taxonomy node file is empty (TaxID {ROOT_TAX_ID} root is missing): {nodes_path}"
        ) from exc
    except (
        pl.exceptions.ColumnNotFoundError,
        pl.exceptions.OutOfBoundsError,
        pl.exceptions.ComputeError,
        pl.exceptions.SchemaError,
    ) as exc:
        raise TaxonomyIntegrityError(
            f"Malformed nodes.dmp file (expected at least 3 pipe-delimited columns): {nodes_path}"
        ) from exc

    # Strip surrounding tabs/spaces and drop purely empty lines.
    col0, col1, col2 = raw.columns
    stripped = raw.select(
        pl.col(col0).str.strip_chars().alias("tax_id_str"),
        pl.col(col1).str.strip_chars().alias("parent_id_str"),
        pl.col(col2).str.strip_chars().alias("rank"),
    )
    non_blank = stripped.filter(
        ~(
            (pl.col("tax_id_str").is_null() | (pl.col("tax_id_str") == ""))
            & pl.col("parent_id_str").is_null()
            & pl.col("rank").is_null()
        )
    )

    if non_blank.height == 0:
        raise TaxonomyIntegrityError(
            f"Taxonomy node file contains no node entries (TaxID {ROOT_TAX_ID} root is missing)."
        )

    # Detect ragged rows that had fewer than 3 pipe-delimited columns.
    if (
        non_blank["tax_id_str"].null_count() > 0
        or non_blank["parent_id_str"].null_count() > 0
        or non_blank["rank"].null_count() > 0
    ):
        raise TaxonomyIntegrityError(
            f"Malformed row in {nodes_path}: expected at least 3 pipe-delimited fields per line."
        )

    parsed = non_blank.select(
        pl.col("tax_id_str").cast(pl.Int64, strict=False).alias("tax_id"),
        pl.col("parent_id_str").cast(pl.Int64, strict=False).alias("parent_id"),
        pl.col("rank"),
    )
    if parsed["tax_id"].null_count() > 0 or parsed["parent_id"].null_count() > 0:
        raise TaxonomyIntegrityError(
            f"Non-integer TaxID or parent TaxID encountered in {nodes_path}."
        )

    return parsed


def parse_names_dmp(names_path: str) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """Parses scientific and GenBank common names from ``names.dmp``.

    Other NCBI name classes (synonyms, authorities, blast names, etc.) are
    filtered out immediately during ingestion. If a TaxID appears more than
    once for the same name class, the last entry in the file is retained to
    match dictionary-overwrite semantics deterministically.

    Args:
        names_path : Filesystem path to ``names.dmp``.

    Returns:
        A 2-tuple ``(scientific_df, common_df)`` of Polars DataFrames, each with
        an ``Int32`` ``tax_id`` column and a ``String`` name column
        (``scientific_name`` and ``common_name``, respectively).

    Raises:
        TaxonomyIntegrityError : If a non-blank row is malformed or has an
                                 invalid TaxID.
    """
    logger.info("Parsing names from %s...", names_path)
    empty_sci = pl.DataFrame(
        schema={"tax_id": pl.Int32, "scientific_name": pl.String}
    )
    empty_com = pl.DataFrame(
        schema={"tax_id": pl.Int32, "common_name": pl.String}
    )

    leading_blanks = _count_leading_blank_lines(names_path)
    if leading_blanks is None:
        return empty_sci, empty_com

    try:
        raw = pl.read_csv(
            names_path,
            separator="|",
            has_header=False,
            quote_char=None,
            skip_lines=leading_blanks,
            columns=[0, 1, 3],
            infer_schema_length=0,
            null_values=[],
            truncate_ragged_lines=True,
            encoding="utf8",
        )
    except pl.exceptions.NoDataError:
        return empty_sci, empty_com
    except (
        pl.exceptions.ColumnNotFoundError,
        pl.exceptions.OutOfBoundsError,
        pl.exceptions.ComputeError,
        pl.exceptions.SchemaError,
    ) as exc:
        raise TaxonomyIntegrityError(
            f"Malformed names.dmp file (expected at least 4 pipe-delimited columns): {names_path}"
        ) from exc

    col0, col1, col3 = raw.columns
    stripped = raw.select(
        pl.col(col0).str.strip_chars().alias("tax_id_str"),
        pl.col(col1).str.strip_chars().alias("name"),
        pl.col(col3).str.strip_chars().alias("name_type"),
    )
    non_blank = stripped.filter(
        ~(
            (pl.col("tax_id_str").is_null() | (pl.col("tax_id_str") == ""))
            & pl.col("name").is_null()
            & pl.col("name_type").is_null()
        )
    )
    if non_blank.height == 0:
        return empty_sci, empty_com

    if (
        non_blank["tax_id_str"].null_count() > 0
        or non_blank["name"].null_count() > 0
        or non_blank["name_type"].null_count() > 0
    ):
        raise TaxonomyIntegrityError(
            f"Malformed row in {names_path}: expected at least 4 pipe-delimited fields per line."
        )

    relevant = non_blank.filter(
        pl.col("name_type").is_in(["scientific name", "genbank common name"])
    )
    if relevant.height == 0:
        return empty_sci, empty_com

    typed = relevant.with_columns(
        pl.col("tax_id_str").cast(pl.Int64, strict=False).alias("tax_id")
    )
    if typed["tax_id"].null_count() > 0:
        raise TaxonomyIntegrityError(
            f"Non-integer TaxID encountered in {names_path}."
        )

    # Filter to valid non-negative int32 TaxIDs before joining onto node TaxIDs.
    # Nodes outside [0, INT32_MAX] are already rejected during nodes.dmp validation.
    valid_ids = typed.filter(
        (pl.col("tax_id") >= 0) & (pl.col("tax_id") <= INT32_MAX)
    ).with_columns(pl.col("tax_id").cast(pl.Int32))

    out_of_range_count = typed.height - valid_ids.height
    if out_of_range_count > 0:
        logger.warning(
            "Ignored %d name entry/entries in %s with TaxIDs outside [0, %d].",
            out_of_range_count,
            names_path,
            INT32_MAX,
        )

    raw_sci = valid_ids.filter(pl.col("name_type") == "scientific name").select(
        pl.col("tax_id"), pl.col("name").alias("scientific_name")
    )
    scientific_df = raw_sci.unique(subset=["tax_id"], keep="last", maintain_order=False)
    dup_sci_count = raw_sci.height - scientific_df.height
    if dup_sci_count > 0:
        logger.warning(
            "Found %d duplicate 'scientific name' entry/entries in %s; keeping the last entry per TaxID.",
            dup_sci_count,
            names_path,
        )

    raw_com = valid_ids.filter(pl.col("name_type") == "genbank common name").select(
        pl.col("tax_id"), pl.col("name").alias("common_name")
    )
    common_df = raw_com.unique(subset=["tax_id"], keep="last", maintain_order=False)
    dup_com_count = raw_com.height - common_df.height
    if dup_com_count > 0:
        logger.warning(
            "Found %d duplicate 'genbank common name' entry/entries in %s; keeping the last entry per TaxID.",
            dup_com_count,
            names_path,
        )
    return scientific_df, common_df


def parse_dmp_files(nodes_path: str, names_path: str) -> ParsedTaxonomy:
    """Parses and validates NCBI/GTDB ``nodes.dmp`` and ``names.dmp`` into dense arrays.

    Performs full static graph integrity validation before constructing the
    dense 0-based index space:
    - Non-negative and ``int32``-representable TaxIDs and parent IDs
    - No duplicate TaxIDs in ``nodes.dmp``
    - Presence and self-parenting of TaxID 1 (root)
    - No orphan parent pointers and no non-root self-parenting loops
    - Mutual exclusivity of ``superkingdom`` vs ``domain`` top ranks
    - At most 255 distinct ranks (``uint8`` capacity)

    Args:
        nodes_path : Path to ``nodes.dmp``.
        names_path : Path to ``names.dmp``.

    Returns:
        A :class:`ParsedTaxonomy` instance containing densely aligned NumPy
        arrays and Polars name Series.

    Raises:
        ValueError             : If both ``'superkingdom'`` and ``'domain'``
                                 ranks appear in the taxonomy.
        TaxonomyIntegrityError : If any structural or numeric invariant fails.
    """
    nodes_df = parse_nodes_dmp(nodes_path)
    scientific_df, common_df = parse_names_dmp(names_path)

    raw_tax_ids = nodes_df["tax_id"].to_numpy()
    raw_parent_ids = nodes_df["parent_id"].to_numpy()

    # 1. Numeric bounds validation (non-negative int32 TaxIDs)
    neg_mask = (raw_tax_ids < 0) | (raw_parent_ids < 0)
    if np.any(neg_mask):
        bad_pos = int(np.flatnonzero(neg_mask)[0])
        raise TaxonomyIntegrityError(
            f"Negative TaxID detected (tax_id={int(raw_tax_ids[bad_pos])}, "
            f"parent_id={int(raw_parent_ids[bad_pos])}). "
            "All TaxIDs must be non-negative integers."
        )

    overflow_mask = (raw_tax_ids > INT32_MAX) | (raw_parent_ids > INT32_MAX)
    if np.any(overflow_mask):
        bad_pos = int(np.flatnonzero(overflow_mask)[0])
        raise TaxonomyIntegrityError(
            f"TaxID exceeds int32 maximum {INT32_MAX} "
            f"(tax_id={int(raw_tax_ids[bad_pos])}, parent_id={int(raw_parent_ids[bad_pos])})."
        )

    # 2. Sort TaxIDs into a dense 0..N-1 index space and check for duplicates
    logger.info("Creating dense mapping and vectorized arrays...")
    sort_order = np.argsort(raw_tax_ids, kind="mergesort")
    index_to_id = raw_tax_ids[sort_order].astype(np.int32)
    sorted_parent_ids = raw_parent_ids[sort_order].astype(np.int32)

    if len(index_to_id) > 1:
        dup_mask = index_to_id[1:] == index_to_id[:-1]
        if np.any(dup_mask):
            dup_id = int(index_to_id[np.flatnonzero(dup_mask)[0]])
            raise TaxonomyIntegrityError(
                f"Duplicate TaxID {dup_id} detected in {nodes_path}."
            )

    # 3. Validate root presence and root self-parenting
    root_pos = int(np.searchsorted(index_to_id, np.int32(ROOT_TAX_ID)))
    if root_pos >= len(index_to_id) or int(index_to_id[root_pos]) != ROOT_TAX_ID:
        raise TaxonomyIntegrityError(
            f"TaxID {ROOT_TAX_ID} (root) is missing from the taxonomy nodes."
        )
    if int(sorted_parent_ids[root_pos]) != ROOT_TAX_ID:
        raise TaxonomyIntegrityError(
            f"Root TaxID {ROOT_TAX_ID} must be its own parent, "
            f"got parent TaxID {int(sorted_parent_ids[root_pos])}."
        )

    # 4. Resolve parent TaxIDs to dense indices via vectorized binary search
    parent_indices = np.searchsorted(index_to_id, sorted_parent_ids).astype(np.int32)
    in_bounds = parent_indices < len(index_to_id)
    parent_found = np.zeros(len(index_to_id), dtype=bool)
    parent_found[in_bounds] = (
        index_to_id[parent_indices[in_bounds]] == sorted_parent_ids[in_bounds]
    )
    if not np.all(parent_found):
        orphan_idx = int(np.flatnonzero(~parent_found)[0])
        raise TaxonomyIntegrityError(
            f"Node {int(index_to_id[orphan_idx])} has parent "
            f"{int(sorted_parent_ids[orphan_idx])} which is missing from the taxonomy."
        )

    # 5. Reject non-root self-parenting loops
    node_indices = np.arange(len(index_to_id), dtype=np.int32)
    self_loop_mask = (parent_indices == node_indices) & (node_indices != root_pos)
    if np.any(self_loop_mask):
        bad_idx = int(np.flatnonzero(self_loop_mask)[0])
        raise TaxonomyIntegrityError(
            f"Self-parenting loop detected at node {int(index_to_id[bad_idx])}. "
            f"Only TaxID {ROOT_TAX_ID} should be its own parent."
        )

    # 6. Encode ranks densely and detect top canonical rank (superkingdom vs domain)
    sorted_ranks_series = nodes_df["rank"].gather(sort_order)
    unique_ranks = sorted(sorted_ranks_series.unique().to_list())
    if len(unique_ranks) > MAX_RANKS:
        raise TaxonomyIntegrityError(
            f"Taxonomy contains {len(unique_ranks)} distinct ranks, "
            f"exceeding the uint8 limit of {MAX_RANKS}."
        )

    has_superkingdom = "superkingdom" in unique_ranks
    has_domain = "domain" in unique_ranks
    if has_superkingdom and has_domain:
        raise ValueError(
            "Found both 'superkingdom' and 'domain' ranks. "
            "The taxonomy must use only one as the top rank."
        )
    top_rank = "superkingdom" if has_superkingdom else "domain"
    logger.info("Detected top rank: %s", top_rank)

    # Map rank strings to uint8 codes using Polars replace_strict (preserves exact order)
    rank_to_code = {rank_name: idx for idx, rank_name in enumerate(unique_ranks)}
    ranks = (
        sorted_ranks_series.replace_strict(rank_to_code, return_dtype=pl.UInt8)
        .to_numpy()
        .copy()
    )

    # 7. Align scientific and common names with the sorted dense TaxID array.
    # maintain_order="left" guarantees strict 1-to-1 alignment with index_to_id.
    logger.info("Aligning names and ranks...")
    joined_names = (
        pl.DataFrame({"tax_id": pl.Series(index_to_id, dtype=pl.Int32)})
        .join(scientific_df, on="tax_id", how="left", maintain_order="left")
        .join(common_df, on="tax_id", how="left", maintain_order="left")
    )

    # Emit O(1) summary warnings for nodes/names mismatches (zero cost on clean dumps).
    num_nodes = len(index_to_id)
    missing_sci_count = joined_names["scientific_name"].null_count()
    if missing_sci_count > 0:
        logger.warning(
            "%d node(s) in %s had no 'scientific name' in %s and were assigned 'Unknown_<tax_id>' fallback names.",
            missing_sci_count,
            nodes_path,
            names_path,
        )

    matched_sci_count = num_nodes - missing_sci_count
    matched_com_count = num_nodes - joined_names["common_name"].null_count()
    stray_sci_count = scientific_df.height - matched_sci_count
    stray_com_count = common_df.height - matched_com_count
    if stray_sci_count > 0 or stray_com_count > 0:
        logger.warning(
            "Ignored stray entries in %s for TaxIDs absent from %s (%d scientific, %d common).",
            names_path,
            nodes_path,
            stray_sci_count,
            stray_com_count,
        )

    aligned_names = joined_names.with_columns(
        pl.col("scientific_name").fill_null(
            pl.format("Unknown_{}", pl.col("tax_id"))
        )
    )

    return ParsedTaxonomy(
        index_to_id=index_to_id,
        parents=parent_indices,
        ranks=ranks,
        rank_names=unique_ranks,
        top_rank=top_rank,
        root_idx=root_pos,
        scientific_names=aligned_names["scientific_name"],
        common_names=aligned_names["common_name"],
    )
