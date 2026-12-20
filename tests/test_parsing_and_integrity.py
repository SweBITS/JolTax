"""Tests for DMP parsing, initialization path checks, and tree integrity invariants."""

import logging
from pathlib import Path

import numpy as np
import pytest

from joltax import JolTree, TaxonomyIntegrityError
from joltax.constants import INT32_MAX, MAX_RANKS
from tests.conftest import DATA_DIR, write_dmp_files


# ------------------------------------------------------------------
# Initialization & Path Resolution
# ------------------------------------------------------------------


def test_init_modes_and_path_errors(tmp_path: Path, superkingdom_tree: JolTree) -> None:
    """Verify tax_dir, explicit nodes/names, and invalid path combinations."""
    explicit_tree = JolTree(
        nodes=str(DATA_DIR / "nodes.dmp"),
        names=str(DATA_DIR / "names.dmp"),
    )
    assert explicit_tree.get_lineage(562) == superkingdom_tree.get_lineage(562)

    with pytest.raises(NotADirectoryError):
        JolTree(tax_dir=str(tmp_path / "does_not_exist"))

    file_not_dir = tmp_path / "regular_file.txt"
    file_not_dir.write_text("hello", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        JolTree(tax_dir=str(file_not_dir))

    with pytest.raises(FileNotFoundError):
        JolTree(tax_dir=str(tmp_path))

    with pytest.raises(FileNotFoundError):
        JolTree(nodes="missing_nodes.dmp", names="missing_names.dmp")

    with pytest.raises(ValueError, match="Both 'nodes' and 'names'"):
        JolTree(nodes=str(DATA_DIR / "nodes.dmp"))

    with pytest.raises(ValueError, match="Both 'nodes' and 'names'"):
        JolTree(names=str(DATA_DIR / "names.dmp"))


# ------------------------------------------------------------------
# DMP Parsing Edge Cases
# ------------------------------------------------------------------


def test_blank_lines_ignored_and_name_mismatch_summary_warnings(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify blank lines, ignored name classes, Unknown_{tid} fallback, and mismatch warnings."""
    nodes_path = tmp_path / "nodes.dmp"
    names_path = tmp_path / "names.dmp"
    nodes_path.write_text(
        "\n   \n"
        "1\t|\t1\t|\tno rank\t|\t\t|\n"
        "\n"
        "2\t|\t1\t|\tdomain\t|\t\t|\n"
        "3\t|\t2\t|\tspecies\t|\t\t|\n"
        "   \n",
        encoding="utf-8",
    )
    names_path.write_text(
        "\n"
        "1\t|\troot\t|\t\t|\tscientific name\t|\n"
        "2\t|\tOldBacteria\t|\t\t|\tscientific name\t|\n"
        "2\t|\tBacteria\t|\t\t|\tscientific name\t|\n"
        "2\t|\tignore me\t|\t\t|\tsynonym\t|\n"
        "2\t|\tignore authority\t|\t\t|\tauthority\t|\n"
        "9999\t|\tGhost taxon\t|\t\t|\tscientific name\t|\n"
        "9999\t|\tGhost common\t|\t\t|\tgenbank common name\t|\n",
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING, logger="joltax.parser"):
        tree = JolTree(tax_dir=str(tmp_path))

    assert len(tree) == 3
    assert tree.get_name(2) == "Bacteria"  # Last scientific name kept; synonyms ignored
    assert tree.get_name(3) == "Unknown_3"  # Missing scientific name fallback
    assert tree.get_common_name(3) is None

    warnings_text = "\n".join(rec.message for rec in caplog.records)
    assert "1 duplicate 'scientific name'" in warnings_text
    assert "1 node(s)" in warnings_text and "Unknown_<tax_id>" in warnings_text
    assert "stray entries" in warnings_text and "1 scientific, 1 common" in warnings_text


def test_clean_dump_emits_no_parser_warnings(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify a matched nodes.dmp / names.dmp pair emits zero parser warnings."""
    write_dmp_files(
        tmp_path,
        [(1, 1, "no rank"), (2, 1, "domain"), (562, 2, "species")],
        [
            (1, "root", "scientific name"),
            (2, "Bacteria", "scientific name"),
            (562, "Escherichia coli", "scientific name"),
            (562, "E. coli", "genbank common name"),
        ],
    )
    with caplog.at_level(logging.WARNING, logger="joltax.parser"):
        JolTree(tax_dir=str(tmp_path))
    parser_warnings = [rec for rec in caplog.records if rec.name == "joltax.parser"]
    assert parser_warnings == []


def test_empty_names_file_falls_back_cleanly(tmp_path: Path) -> None:
    """Verify an empty names.dmp still builds using Unknown_{tid} names."""
    nodes_path = tmp_path / "nodes.dmp"
    names_path = tmp_path / "names.dmp"
    nodes_path.write_text("1\t|\t1\t|\tno rank\t|\t\t|\n", encoding="utf-8")
    names_path.write_text("", encoding="utf-8")

    tree = JolTree(nodes=str(nodes_path), names=str(names_path))
    assert tree.get_name(1) == "Unknown_1"
    assert tree.get_common_name(1) is None


@pytest.mark.parametrize(
    "nodes_content,names_content,match_pattern",
    [
        ("", "1\t|\troot\t|\t\t|\tscientific name\t|\n", "empty"),
        ("1\t|\t1\n", "1\t|\troot\t|\t\t|\tscientific name\t|\n", "Malformed"),
        (
            "1\t|\t1\t|\tno rank\t|\n2\t|\t1\n",
            "1\t|\troot\t|\t\t|\tscientific name\t|\n",
            "Malformed row",
        ),
        (
            "1\t|\tbad_int\t|\tno rank\t|\n",
            "1\t|\troot\t|\t\t|\tscientific name\t|\n",
            "Non-integer",
        ),
        (
            "1\t|\t1\t|\tno rank\t|\n",
            "1\t|\troot\n",
            "Malformed",
        ),
        (
            "1\t|\t1\t|\tno rank\t|\n",
            "not_int\t|\troot\t|\t\t|\tscientific name\t|\n",
            "Non-integer",
        ),
    ],
)
def test_malformed_dmp_files_rejected(
    tmp_path: Path, nodes_content: str, names_content: str, match_pattern: str
) -> None:
    """Verify empty or structurally malformed DMP files raise TaxonomyIntegrityError."""
    nodes_path = tmp_path / "nodes.dmp"
    names_path = tmp_path / "names.dmp"
    nodes_path.write_text(nodes_content, encoding="utf-8")
    names_path.write_text(names_content, encoding="utf-8")

    with pytest.raises(TaxonomyIntegrityError, match=match_pattern):
        JolTree(nodes=str(nodes_path), names=str(names_path))


# ------------------------------------------------------------------
# Graph, Rank, and Numeric Integrity Checks
# ------------------------------------------------------------------


@pytest.mark.parametrize(
    "nodes_data,match_pattern",
    [
        ([(2, 2, "domain")], "TaxID 1 \\(root\\) is missing"),
        ([(1, 2, "no rank"), (2, 1, "domain")], "must be its own parent"),
        ([(1, 1, "no rank"), (2, 1, "domain"), (2, 1, "domain")], "Duplicate TaxID 2"),
        ([(1, 1, "no rank"), (-1, 1, "species")], "Negative TaxID"),
        ([(1, 1, "no rank"), (2, -5, "species")], "Negative TaxID"),
        ([(1, 1, "no rank"), (INT32_MAX + 1, 1, "species")], "exceeds int32 maximum"),
        ([(1, 1, "no rank"), (2, 999, "species")], "missing from the taxonomy"),
        ([(1, 1, "no rank"), (2, 2, "species")], "Self-parenting loop"),
        # Multi-node disconnected second rooted tree (forest)
        (
            [(1, 1, "no rank"), (2, 1, "domain"), (10, 10, "no rank"), (11, 10, "species")],
            "Self-parenting loop detected at node 10",
        ),
        ([(1, 1, "no rank"), (2, 3, "genus"), (3, 2, "species")], "Cycle detected"),
        # Longer cycle with an incoming tail node (5 -> 2 -> 3 -> 4 -> 2)
        (
            [
                (1, 1, "no rank"),
                (2, 3, "no rank"),
                (3, 4, "no rank"),
                (4, 2, "no rank"),
                (5, 2, "species"),
            ],
            "Cycle detected involving TaxID [234]",
        ),
        # Adjacent duplicate canonical rank
        ([(1, 1, "no rank"), (2, 1, "species"), (3, 2, "species")], "Multiple nodes of canonical rank 'species'"),
        # Non-adjacent duplicate canonical rank separated by 'no rank'
        (
            [(1, 1, "no rank"), (2, 1, "genus"), (3, 2, "no rank"), (4, 3, "genus")],
            "Multiple nodes of canonical rank 'genus'",
        ),
        # Root itself carries a canonical rank duplicated by a descendant
        ([(1, 1, "domain"), (2, 1, "domain")], "Multiple nodes of canonical rank 'domain'"),
        # Inverted canonical rank order: genus beneath species
        (
            [(1, 1, "no rank"), (2, 1, "species"), (3, 2, "genus")],
            "Inverted canonical rank order.*'genus'.*'species'",
        ),
        # Inverted canonical rank order across an intermediate 'no rank' node: phylum beneath order
        (
            [(1, 1, "no rank"), (2, 1, "order"), (3, 2, "no rank"), (4, 3, "phylum")],
            "Inverted canonical rank order.*'phylum'.*'order'",
        ),
        # Inverted canonical rank order starting from a canonical-ranked root
        (
            [(1, 1, "species"), (2, 1, "family")],
            "Inverted canonical rank order.*'family'.*'species'",
        ),
    ],
)
def test_structural_integrity_violations(
    tmp_path: Path, nodes_data: list, match_pattern: str
) -> None:
    """Verify every tree integrity violation raises TaxonomyIntegrityError."""
    names_data = [(tid, f"node_{tid}", "scientific name") for tid, _, _ in nodes_data]
    nodes_path, names_path = write_dmp_files(tmp_path, nodes_data, names_data)

    with pytest.raises(TaxonomyIntegrityError, match=match_pattern):
        JolTree(nodes=nodes_path, names=names_path)


def test_superkingdom_and_domain_mutually_exclusive(tmp_path: Path) -> None:
    """Verify mixed superkingdom and domain ranks raise ValueError."""
    nodes_path, names_path = write_dmp_files(
        tmp_path,
        [(1, 1, "no rank"), (2, 1, "superkingdom"), (2157, 1, "domain")],
        [
            (1, "root", "scientific name"),
            (2, "Bacteria", "scientific name"),
            (2157, "Archaea", "scientific name"),
        ],
    )
    with pytest.raises(ValueError, match="Found both 'superkingdom' and 'domain'"):
        JolTree(nodes=nodes_path, names=names_path)


def test_exceeding_max_ranks_limit_rejected(tmp_path: Path) -> None:
    """Verify more than 255 distinct ranks raises TaxonomyIntegrityError."""
    nodes_data = [(1, 1, "rank_0")] + [
        (i + 2, 1, f"rank_{i + 1}") for i in range(MAX_RANKS)
    ]
    names_data = [(tid, f"node_{tid}", "scientific name") for tid, _, _ in nodes_data]
    nodes_path, names_path = write_dmp_files(tmp_path, nodes_data, names_data)

    with pytest.raises(TaxonomyIntegrityError, match="exceeding the uint8 limit"):
        JolTree(nodes=nodes_path, names=names_path)


def test_deep_chain_no_recursion_error(tmp_path: Path) -> None:
    """Verify pointer-doubling depths and CSR Euler tour handle chains > recursion limit."""
    depth = 1500
    nodes_data = [(1, 1, "no rank")] + [
        (tid, tid - 1, "species" if tid == depth + 1 else "no rank")
        for tid in range(2, depth + 2)
    ]
    names_data = [(1, "root", "scientific name")] + [
        (tid, f"node_{tid}", "scientific name") for tid in range(2, depth + 2)
    ]
    nodes_path, names_path = write_dmp_files(tmp_path, nodes_data, names_data)

    tree = JolTree(nodes=nodes_path, names=names_path)
    assert tree.summary["max_depth"] == depth
    assert tree.get_distance(1, depth + 1) == depth
    assert tree.annotate(depth + 1).row(0, named=True)["t_species"] == f"node_{depth + 1}"


def test_taxid_zero_nonzero_root_index(tmp_path: Path) -> None:
    """Verify trees containing TaxID 0 (so root TaxID 1 is at index 1) work end-to-end."""
    nodes_path, names_path = write_dmp_files(
        tmp_path,
        [
            (0, 1, "no rank"),
            (1, 1, "no rank"),
            (2, 1, "domain"),
            (562, 2, "species"),
        ],
        [
            (0, "unclassified", "scientific name"),
            (1, "root", "scientific name"),
            (2, "Bacteria", "scientific name"),
            (562, "Escherichia coli", "scientific name"),
        ],
    )

    tree = JolTree(nodes=nodes_path, names=names_path)
    assert tree._root_idx == 1
    assert tree.get_lineage(0) == [1, 0]
    assert tree.get_lineage(562) == [1, 2, 562]
    assert tree.get_lca(0, 562) == 1
    assert tree.get_distance(0, 562) == 3
    assert np.array_equal(
        tree.get_lca_batch([0, 562, 999], [562, 2, 0], strict=False),
        [1, 2, -1],
    )
    assert np.array_equal(
        tree.get_distance_batch([0, 562, 999], [562, 2, 0], strict=False),
        [3, 1, -1],
    )
    assert set(tree.get_clade(1)) == {0, 1, 2, 562}
    assert tree.get_clade(2) == [2, 562]


def test_rebuild_invalidates_up_table_and_preserves_state_on_failure(tmp_path: Path) -> None:
    """Verify rebuild resets cached LCA table, while a failed rebuild leaves prior state intact."""
    dir1 = tmp_path / "tree1"
    dir2 = tmp_path / "tree2"
    bad_dir = tmp_path / "bad_tree"
    dir1.mkdir()
    dir2.mkdir()
    bad_dir.mkdir()

    write_dmp_files(
        dir1,
        [(1, 1, "no rank"), (2, 1, "domain")],
        [(1, "root", "scientific name"), (2, "Bacteria", "scientific name")],
    )
    write_dmp_files(
        dir2,
        [(1, 1, "no rank"), (2, 1, "domain"), (3, 2, "genus"), (4, 3, "species")],
        [
            (1, "root", "scientific name"),
            (2, "Bacteria", "scientific name"),
            (3, "Gen", "scientific name"),
            (4, "Sp", "scientific name"),
        ],
    )
    write_dmp_files(
        bad_dir,
        [(1, 1, "no rank"), (2, 3, "genus"), (3, 2, "species")],
        [(1, "root", "scientific name")],
    )

    tree = JolTree(tax_dir=str(dir1))
    tree.prepare_lca()
    assert tree._up_table is not None

    # Failed rebuild must leave existing tree completely usable.
    with pytest.raises(TaxonomyIntegrityError, match="Cycle detected"):
        tree.build_from_dmp(str(bad_dir / "nodes.dmp"), str(bad_dir / "names.dmp"))
    assert len(tree) == 2
    assert tree.get_lca(2, 1) == 1

    # Successful rebuild resets stale binary-lifting table and updates structure.
    tree.build_from_dmp(str(dir2 / "nodes.dmp"), str(dir2 / "names.dmp"))
    assert tree._up_table is None
    assert len(tree) == 4
    assert tree.get_lca(4, 3) == 3
    assert tree.get_distance(4, 1) == 3
