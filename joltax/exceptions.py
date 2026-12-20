"""Custom exception hierarchy for the joltax package.

Defines explicit domain exceptions raised when queried TaxIDs are absent
from a tree or when input taxonomy files / cached arrays violate structural
tree invariants.
"""


class TaxIDNotFoundError(Exception):
    """Raised when a requested TaxID is not present in the taxonomy tree."""


class TaxonomyIntegrityError(Exception):
    """Raised when a taxonomy tree or cache violates structural invariants.

    Examples include missing or non-self-parented root nodes, orphan parent
    references, duplicate TaxIDs, cycles, negative or out-of-range TaxIDs,
    exceeding the rank-code limit, or duplicate canonical ranks within a
    single lineage.
    """
