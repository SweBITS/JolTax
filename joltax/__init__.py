"""JolTax: A high-performance, vectorized taxonomy library for Python.

Provides :class:`JolTree` for querying, traversing, caching, and mass-annotating
NCBI and GTDB taxonomies using contiguous NumPy arrays and Polars.
"""

from .constants import CANONICAL_RANKS, MINIMUM_CACHE_VERSION, __version__
from .exceptions import TaxIDNotFoundError, TaxonomyIntegrityError
from .joltree import JolTree

__all__ = [
    "CANONICAL_RANKS",
    "JolTree",
    "MINIMUM_CACHE_VERSION",
    "TaxIDNotFoundError",
    "TaxonomyIntegrityError",
    "__version__",
]
