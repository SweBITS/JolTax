"""Opt-in full-scale validation tests against the real NCBI dump and external tools.

Marked with ``@pytest.mark.slow`` and skipped by default during fast unit test
runs. Invoke explicitly with::

    TAXONKIT_BIN=/path/to/taxonkit pytest -m slow -v
"""

from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NODES_DMP = REPO_ROOT / "nodes.dmp"
NAMES_DMP = REPO_ROOT / "names.dmp"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from joltax import JolTree  # noqa: E402
from scripts.validate_refactor import (  # noqa: E402
    resolve_taxonkit,
    validate_against_python_reference,
    validate_against_taxonkit,
)


@pytest.fixture(scope="module")
def full_ncbi_tree() -> JolTree:
    """Builds JolTree from the full local 2025 taxonomy dump if present."""
    if not NODES_DMP.exists() or not NAMES_DMP.exists():
        pytest.skip("Full nodes.dmp / names.dmp dump not present in repository root.")
    return JolTree(nodes=str(NODES_DMP), names=str(NAMES_DMP))


@pytest.mark.slow
def test_full_dump_against_pure_python_reference(full_ncbi_tree: JolTree) -> None:
    """Cross-check full 2.4M-node tree against an independent pure-Python graph oracle."""
    validate_against_python_reference(
        full_ncbi_tree, str(NODES_DMP), str(NAMES_DMP), sample_size=2000
    )


@pytest.mark.slow
def test_full_dump_against_taxonkit(full_ncbi_tree: JolTree) -> None:
    """Cross-check full 2.4M-node tree against external taxonkit CLI."""
    tk_bin = resolve_taxonkit(None)
    if tk_bin is None:
        pytest.skip("taxonkit binary not found on PATH or TAXONKIT_BIN.")
    validate_against_taxonkit(full_ncbi_tree, str(REPO_ROOT), tk_bin, sample_size=1000)
