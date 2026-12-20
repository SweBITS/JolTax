"""Shared pytest fixtures and synthetic ``.dmp`` builders for the joltax test suite."""

from pathlib import Path
from typing import Iterable, Tuple

import pytest

from joltax import JolTree

DATA_DIR = Path(__file__).parent / "data"


def write_dmp_files(
    directory: Path,
    nodes: Iterable[Tuple[int, int, str]],
    names: Iterable[Tuple[int, str, str]],
) -> Tuple[str, str]:
    """Writes minimal NCBI-format ``nodes.dmp`` and ``names.dmp`` into ``directory``.

    Args:
        directory : Destination directory for the generated ``.dmp`` files.
        nodes     : Iterable of ``(tax_id, parent_id, rank)`` tuples.
        names     : Iterable of ``(tax_id, name, name_type)`` tuples.

    Returns:
        A 2-tuple ``(nodes_path, names_path)`` as string paths.
    """
    nodes_path = directory / "nodes.dmp"
    names_path = directory / "names.dmp"
    with open(nodes_path, "w", encoding="utf-8") as handle:
        for tax_id, parent_id, rank in nodes:
            handle.write(f"{tax_id}\t|\t{parent_id}\t|\t{rank}\t|\t\t|\n")
    with open(names_path, "w", encoding="utf-8") as handle:
        for tax_id, name, name_type in names:
            handle.write(f"{tax_id}\t|\t{name}\t|\t\t|\t{name_type}\t|\n")
    return str(nodes_path), str(names_path)


@pytest.fixture(scope="module")
def branching_tree(tmp_path_factory: pytest.TempPathFactory) -> JolTree:
    """Multi-branch 2025-style ('domain') taxonomy covering all major clades and ranks."""
    tax_dir = tmp_path_factory.mktemp("branching_tax")
    nodes_data = [
        (1, 1, "no rank"),
        (131567, 1, "cellular root"),
        # Bacteria branch: two phyla, sibling genera/species, subspecies, skipped ranks
        (2, 131567, "domain"),
        (1224, 2, "phylum"),
        (1236, 1224, "class"),
        (91347, 1236, "order"),
        (543, 91347, "family"),
        (561, 543, "genus"),
        (562, 561, "species"),
        (564, 561, "species"),
        (590, 543, "genus"),
        (28901, 590, "species"),
        (59201, 28901, "subspecies"),
        (1239, 2, "phylum"),
        (1386, 1239, "genus"),
        (1423, 1386, "species"),
        # Archaea branch
        (2157, 131567, "domain"),
        (28890, 2157, "phylum"),
        (2158, 28890, "species"),
        # Eukaryota branch: trunk + Fungi, Metazoa, Viridiplantae, Protist
        (2759, 131567, "domain"),
        (33154, 2759, "clade"),
        (4751, 33154, "kingdom"),
        (4932, 4751, "species"),
        (33208, 33154, "kingdom"),
        (9606, 33208, "species"),
        (33090, 2759, "kingdom"),
        (3702, 33090, "species"),
        (5820, 2759, "genus"),
        (5833, 5820, "species"),
        # Viruses branch
        (10239, 1, "acellular root"),
        (2697049, 10239, "species"),
    ]
    names_data = [
        (1, "all", "synonym"),
        (1, "root", "scientific name"),
        (131567, "cellular organisms", "scientific name"),
        (2, "Bacteria", "scientific name"),
        (2, "eubacteria", "blast name"),
        (1224, "Pseudomonadota", "scientific name"),
        (1236, "Gammaproteobacteria", "scientific name"),
        (91347, "Enterobacterales", "scientific name"),
        (543, "Enterobacteriaceae", "scientific name"),
        (561, "Escherichia", "scientific name"),
        (562, "Escherichia coli", "scientific name"),
        (562, "E. coli", "genbank common name"),
        (562, "Bacillus coli", "synonym"),
        (564, "Escherichia fergusonii", "scientific name"),
        (590, "Salmonella", "scientific name"),
        (28901, "Salmonella enterica", "scientific name"),
        (59201, "Salmonella enterica subsp. enterica", "scientific name"),
        (1239, "Bacillota", "scientific name"),
        (1386, "Bacillus", "scientific name"),
        (1423, "Bacillus subtilis", "scientific name"),
        (2157, "Archaea", "scientific name"),
        (28890, "Euryarchaeota", "scientific name"),
        (2158, "Methanobacterium formicicum", "scientific name"),
        (2759, "Eukaryota", "scientific name"),
        (33154, "Opisthokonta", "scientific name"),
        (4751, "Fungi", "scientific name"),
        (4932, "Saccharomyces cerevisiae", "scientific name"),
        (4932, "baker's yeast", "genbank common name"),
        (33208, "Metazoa", "scientific name"),
        (9606, "Homo sapiens", "scientific name"),
        (9606, "human", "genbank common name"),
        (33090, "Viridiplantae", "scientific name"),
        (3702, "Arabidopsis thaliana", "scientific name"),
        (3702, "thale cress", "genbank common name"),
        (5820, "Plasmodium", "scientific name"),
        (5833, "Plasmodium falciparum", "scientific name"),
        (10239, "Viruses", "scientific name"),
        (2697049, "Severe acute respiratory syndrome coronavirus 2", "scientific name"),
        (2697049, "SARS-CoV-2", "genbank common name"),
    ]
    write_dmp_files(tax_dir, nodes_data, names_data)
    return JolTree(tax_dir=str(tax_dir))


@pytest.fixture(scope="module")
def superkingdom_tree() -> JolTree:
    """Pre-2025 ('superkingdom') taxonomy loaded from the bundled tests/data fixtures."""
    return JolTree(tax_dir=str(DATA_DIR))


@pytest.fixture
def empty_tree() -> JolTree:
    """Fresh unpopulated JolTree instance."""
    return JolTree()
