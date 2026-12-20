"""Taxonomic constants, schema metadata, and coarse clade anchor definitions.

Centralizes package versioning, numeric storage limits, canonical rank order,
root-type labels, and rank-guarded biological clade anchors so no magic
numbers or hardcoded NCBI TaxIDs are duplicated across modules.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

__version__ = "0.6.0"

# Minimum binary cache version compatible with this library.
# Increment whenever the on-disk array layout or metadata schema changes.
MINIMUM_CACHE_VERSION = "0.6.0"

# Storage bounds for the dense vectorized arrays.
# TaxIDs are stored as int32 (non-negative) and rank indices as uint8.
INT32_MAX = 2_147_483_647
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
MAX_RANKS = 255

# The NCBI/GTDB .dmp convention designates TaxID 1 as the universal tree root.
ROOT_TAX_ID = 1

# Standard canonical ranks from highest to lowest.
# Both 'superkingdom' (pre-2025 NCBI) and 'domain' (2025+ NCBI / GTDB) are
# listed here; build-time validation enforces that a tree uses only one.
TOP_RANK_CANDIDATES: Tuple[str, str] = ("superkingdom", "domain")
LOWER_CANONICAL_RANKS: Tuple[str, ...] = (
    "kingdom",
    "phylum",
    "class",
    "order",
    "family",
    "genus",
    "species",
)
CANONICAL_RANKS: Tuple[str, ...] = TOP_RANK_CANDIDATES + LOWER_CANONICAL_RANKS

# Root-type numeric codes and corresponding string labels for t_root.
ROOT_TYPE_UNDEFINED = 0
ROOT_TYPE_CELLULAR = 1
ROOT_TYPE_ACELLULAR = 2
ROOT_TYPE_LABELS: Tuple[Optional[str], ...] = (None, "cellular", "acellular")

# Ordered macro-group labels for t_macro_group.
# Index positions double as compact uint8 codes stored in the tree arrays.
MACRO_GROUP_LABELS: Tuple[str, ...] = (
    "Other",
    "Bacteria",
    "Archaea",
    "Viruses",
    "Fungi",
    "Metazoa",
    "Viridiplantae",
    "Protists",
)
MACRO_GROUP_CODE: Dict[str, int] = {
    label: code for code, label in enumerate(MACRO_GROUP_LABELS)
}


@dataclass(frozen=True)
class CladeAnchor:
    """Declarative specification for locating a top-level biological clade.

    Anchors are resolved purely by (scientific_name, rank) rather than
    hardcoded NCBI TaxIDs so that official NCBI dumps, merged NCBI+GTDB
    databases, and standalone sequential-ID GTDB dumps follow one uniform,
    homonym-safe code path.

    Attributes:
        key                  : Logical identifier for the clade (e.g., 'Bacteria').
        candidate_names      : Ordered scientific names to match (plain and GTDB-prefixed).
        allowed_ranks        : Ranks permitted for this anchor (guards against genus homonyms).
        allow_depth1_no_rank : If True, also accept rank 'no rank' directly under root (depth 1),
                               supporting pre-2025 NCBI dumps for 'cellular organisms' and 'Viruses'.
    """

    key: str
    candidate_names: Tuple[str, ...]
    allowed_ranks: Tuple[str, ...]
    allow_depth1_no_rank: bool = False


# Anchor definitions for root-level cellular/acellular classification.
CELLULAR_ROOT_ANCHOR = CladeAnchor(
    key="cellular organisms",
    candidate_names=("cellular organisms",),
    allowed_ranks=("cellular root",),
    allow_depth1_no_rank=True,
)
VIRUSES_ANCHOR = CladeAnchor(
    key="Viruses",
    candidate_names=("Viruses", "d__Viruses"),
    allowed_ranks=("acellular root", "domain", "superkingdom"),
    allow_depth1_no_rank=True,
)

# Anchor definitions for coarse macro-group classification.
# Listed in clade-painting order: broad Eukaryota is painted as 'Protists'
# first, then specific eukaryotic kingdoms and remaining domains overwrite
# their respective subtrees.
MACRO_GROUP_ANCHORS: Tuple[Tuple[CladeAnchor, str], ...] = (
    (
        CladeAnchor(
            key="Eukaryota",
            candidate_names=("Eukaryota", "d__Eukaryota"),
            allowed_ranks=("domain", "superkingdom"),
        ),
        "Protists",
    ),
    (
        CladeAnchor(
            key="Fungi",
            candidate_names=("Fungi", "k__Fungi"),
            allowed_ranks=("kingdom",),
        ),
        "Fungi",
    ),
    (
        CladeAnchor(
            key="Metazoa",
            candidate_names=("Metazoa", "k__Metazoa"),
            allowed_ranks=("kingdom",),
        ),
        "Metazoa",
    ),
    (
        CladeAnchor(
            key="Viridiplantae",
            candidate_names=("Viridiplantae", "k__Viridiplantae"),
            allowed_ranks=("kingdom",),
        ),
        "Viridiplantae",
    ),
    (
        CladeAnchor(
            key="Bacteria",
            candidate_names=("Bacteria", "d__Bacteria"),
            allowed_ranks=("domain", "superkingdom"),
        ),
        "Bacteria",
    ),
    (
        CladeAnchor(
            key="Archaea",
            candidate_names=("Archaea", "d__Archaea"),
            allowed_ranks=("domain", "superkingdom"),
        ),
        "Archaea",
    ),
    (
        VIRUSES_ANCHOR,
        "Viruses",
    ),
)

# Anchors whose proper ancestors form the taxonomic trunk (reset to 'Other').
# Eukaryota itself is also reset so the domain node is never labeled 'Protists'.
TRUNK_DESCENDANT_KEYS: Tuple[str, ...] = (
    "Bacteria",
    "Archaea",
    "Viruses",
    "Fungi",
    "Metazoa",
    "Viridiplantae",
)
CELLULAR_DOMAIN_KEYS: Tuple[str, ...] = ("Bacteria", "Archaea", "Eukaryota")
