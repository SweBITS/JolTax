"""Unit and integration tests for the lightweight ``joltax`` CLI and tab-completion."""

import gzip
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys

import polars as pl
import pytest

from joltax import JolTree
from joltax.cli import DEFAULT_CACHE_ENV, main
from joltax.completion import (
    SUPPORTED_SHELLS,
    generate_completion,
    install_completion,
)
from tests.conftest import write_dmp_files


@pytest.fixture(scope="module")
def cli_env(tmp_path_factory: pytest.TempPathFactory, branching_tree: JolTree) -> dict:
    """Prepares a reusable .dmp source directory and saved binary cache for CLI tests."""
    root = tmp_path_factory.mktemp("cli_env")
    cache_dir = root / "branching_cache"
    branching_tree.save(str(cache_dir))

    dmp_dir = root / "mini_dmp"
    dmp_dir.mkdir()
    write_dmp_files(
        dmp_dir,
        [
            (1, 1, "no rank"),
            (131567, 1, "cellular root"),
            (2, 131567, "domain"),
            (543, 2, "family"),
            (561, 543, "genus"),
            (562, 561, "species"),
            (10239, 1, "acellular root"),
            (2697049, 10239, "species"),
        ],
        [
            (1, "root", "scientific name"),
            (131567, "cellular organisms", "scientific name"),
            (2, "Bacteria", "scientific name"),
            (543, "Enterobacteriaceae", "scientific name"),
            (561, "Escherichia", "scientific name"),
            (562, "Escherichia coli", "scientific name"),
            (562, "E. coli", "genbank common name"),
            (10239, "Viruses", "scientific name"),
            (2697049, "SARS-CoV-2", "scientific name"),
        ],
    )
    return {"cache_dir": cache_dir, "dmp_dir": dmp_dir}


# ------------------------------------------------------------------
# build & info & global flags
# ------------------------------------------------------------------


def test_cli_build_and_info_text_and_json(
    cli_env: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify joltax build (tax_dir & --nodes/--names) and joltax info (text, JSON, env var)."""
    out_cache = tmp_path / "built_cache"
    rc = main(["build", str(cli_env["dmp_dir"]), "-o", str(out_cache)])
    assert rc == 0
    captured = capsys.readouterr()
    assert "Built and saved cache" in captured.out
    assert (out_cache / "metadata.json").exists()

    # Build via explicit --nodes/--names
    out_cache2 = tmp_path / "built_cache_explicit"
    rc = main(
        [
            "build",
            "--nodes",
            str(cli_env["dmp_dir"] / "nodes.dmp"),
            "--names",
            str(cli_env["dmp_dir"] / "names.dmp"),
            "-o",
            str(out_cache2),
        ]
    )
    assert rc == 0
    capsys.readouterr()

    # info via JOLTAX_CACHE env var (text + --ranks)
    monkeypatch.setenv(DEFAULT_CACHE_ENV, str(out_cache))
    rc = main(["info", "--ranks"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Nodes:" in out and "8" in out
    assert "Top rank:" in out and "domain" in out
    assert "Available ranks:" in out and "species" in out

    # info via explicit --cache and --json
    rc = main(["info", "-c", str(out_cache), "--json", "--ranks"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["node_count"] == 8
    assert payload["top_rank"] == "domain"
    assert "species" in payload["available_ranks"]

    # info via --tax-dir (one-off build without cache)
    monkeypatch.delenv(DEFAULT_CACHE_ENV, raising=False)
    rc = main(["info", "--tax-dir", str(cli_env["dmp_dir"]), "--json"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["node_count"] == 8


def test_cli_version_and_missing_command_or_source(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify --version, missing subcommand, default XDG cache fallback, and missing cache error."""
    monkeypatch.delenv(DEFAULT_CACHE_ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty_xdg"))

    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])
    assert exc_info.value.code == 0
    assert "joltax " in capsys.readouterr().out

    # No command -> usage exit code 2
    assert main([]) == 2
    capsys.readouterr()

    # No --cache / --tax-dir / JOLTAX_CACHE / default cache -> usage exit code 2
    assert main(["info"]) == 2
    assert "No taxonomy cache found" in capsys.readouterr().err


def test_cli_default_xdg_cache_build_and_fallback(
    cli_env: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `joltax build <tax_dir>` defaults to $XDG_CACHE_HOME/joltax and queries find it automatically."""
    monkeypatch.delenv(DEFAULT_CACHE_ENV, raising=False)
    xdg_dir = tmp_path / "xdg_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_dir))

    # Build with no -o writes to $XDG_CACHE_HOME/joltax
    assert main(["build", str(cli_env["dmp_dir"])]) == 0
    assert (xdg_dir / "joltax" / "metadata.json").exists()
    capsys.readouterr()

    # Subsequent commands work with zero flags and no JOLTAX_CACHE env var
    assert main(["info", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["node_count"] == 8

    assert main(["annotate", "562"]) == 0
    df = pl.read_csv(io.StringIO(capsys.readouterr().out), separator="\t")
    assert df["t_scientific_name"].to_list() == ["Escherichia coli"]


# ------------------------------------------------------------------
# annotate: positional, stdin, TSV/CSV/Parquet/.gz, layouts, strict/safe
# ------------------------------------------------------------------


def test_cli_annotate_positional_and_stdin(
    cli_env: dict, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify positional TaxIDs and piped plain TaxID stdin streams."""
    cache = str(cli_env["cache_dir"])
    rc = main(["annotate", "-c", cache, "9606", "562"])
    assert rc == 0
    df = pl.read_csv(io.StringIO(capsys.readouterr().out), separator="\t")
    assert df["t_id"].to_list() == [9606, 562]
    assert df["t_scientific_name"].to_list() == ["Homo sapiens", "Escherichia coli"]
    assert df["t_macro_group"].to_list() == ["Metazoa", "Bacteria"]

    # Strict default rejects missing ID (exit code 1)
    assert main(["annotate", "-c", cache, "9606", "999999"]) == 1
    assert "not found" in capsys.readouterr().err

    # --allow-missing yields null metadata for missing TaxID
    rc = main(["annotate", "-c", cache, "--allow-missing", "9606", "999999"])
    assert rc == 0
    df_safe = pl.read_csv(io.StringIO(capsys.readouterr().out), separator="\t")
    assert df_safe["t_id"].to_list() == [9606, 999999]
    assert df_safe["t_scientific_name"].to_list() == ["Homo sapiens", None]
    assert df_safe["t_macro_group"].to_list() == ["Metazoa", None]

    # Piped plain TaxID stream (e.g., from `joltax clade`)
    monkeypatch.setattr(sys, "stdin", io.StringIO("562\n4932\n"))
    rc = main(["annotate", "-c", cache, "-"])
    assert rc == 0
    df_pipe = pl.read_csv(io.StringIO(capsys.readouterr().out), separator="\t")
    assert df_pipe["t_id"].to_list() == [562, 4932]
    assert df_pipe["t_macro_group"].to_list() == ["Bacteria", "Fungi"]


def test_cli_annotate_table_formats_layouts_and_col_resolution(
    cli_env: dict, tmp_path: Path
) -> None:
    """Verify TSV/CSV/Parquet/.gz table annotation, prepend/append/only layouts, and --col."""
    cache = str(cli_env["cache_dir"])

    # 1. Gzipped TSV input -> Gzipped TSV output, default prepend layout, auto-detected tax_id
    in_tsv_gz = tmp_path / "counts.tsv.gz"
    src_df = pl.DataFrame(
        {"tax_id": [9606, 562, 0], "sample_a": [10, 20, 5], "sample_b": [3, 7, 1]}
    )
    with gzip.open(in_tsv_gz, "wb") as gz:
        src_df.write_csv(gz, separator="\t")

    out_tsv_gz = tmp_path / "annotated.tsv.gz"
    rc = main(
        ["annotate", "-c", cache, "-i", str(in_tsv_gz), "-o", str(out_tsv_gz), "--allow-missing"]
    )
    assert rc == 0
    # Verify output is truly gzip-compressed and matches expected prepend layout
    with gzip.open(out_tsv_gz, "rb") as gz:
        assert gz.read(2) != b""
    out_df = pl.read_csv(out_tsv_gz, separator="\t")
    assert out_df.columns[0] == "tax_id"
    assert out_df.columns[1] == "t_macro_group"
    assert out_df.columns[-2:] == ["sample_a", "sample_b"]
    assert out_df["t_scientific_name"].to_list() == ["Homo sapiens", "Escherichia coli", None]
    assert out_df["sample_a"].to_list() == [10, 20, 5]

    # 2. --append layout + 1-based column index (--col 2) + CSV -> Parquet
    in_csv = tmp_path / "custom.csv"
    pl.DataFrame({"sample": ["s1", "s2"], "ncbi": [4932, 2697049], "reads": [50, 90]}).write_csv(
        in_csv
    )
    out_pq = tmp_path / "annotated.parquet"
    rc = main(
        ["annotate", "-c", cache, "-i", str(in_csv), "--col", "2", "--append", "-o", str(out_pq)]
    )
    assert rc == 0
    pq_df = pl.read_parquet(out_pq)
    assert pq_df.columns[:3] == ["sample", "ncbi", "reads"]
    assert pq_df.columns[3] == "t_macro_group"
    assert pq_df["t_macro_group"].to_list() == ["Fungi", "Viruses"]

    # 3. --annotations-only + Parquet input + re-annotating a table with existing t_* cols
    out_only = tmp_path / "only.tsv"
    rc = main(
        [
            "annotate",
            "-c",
            cache,
            "-i",
            str(out_pq),
            "--col",
            "ncbi",
            "--annotations-only",
            "-o",
            str(out_only),
        ]
    )
    assert rc == 0
    only_df = pl.read_csv(out_only, separator="\t")
    assert only_df.columns[0] == "t_id"
    assert "sample" not in only_df.columns
    assert only_df["t_id"].to_list() == [4932, 2697049]

    # Re-annotating out_tsv_gz (which already has t_macro_group .. t_rank) must replace cleanly
    out_reann = tmp_path / "reannotated.tsv"
    rc = main(
        [
            "annotate",
            "-c",
            cache,
            "-i",
            str(out_tsv_gz),
            "--col",
            "tax_id",
            "--allow-missing",
            "-o",
            str(out_reann),
        ]
    )
    assert rc == 0
    reann_df = pl.read_csv(out_reann, separator="\t")
    assert reann_df.columns == out_df.columns

    # 4. 1-column table (no extra cols) works without error via positional path too!
    one_col = tmp_path / "one_col.tsv"
    pl.DataFrame({"my_id": [562, 9606]}).write_csv(one_col, separator="\t")
    out_one = tmp_path / "one_out.tsv"
    assert main(["annotate", "-c", cache, str(one_col), "-o", str(out_one)]) == 0
    one_df = pl.read_csv(out_one, separator="\t")
    assert one_df.columns[0] == "my_id"
    assert one_df["t_scientific_name"].to_list() == ["Escherichia coli", "Homo sapiens"]


def test_cli_annotate_col_detection_errors(
    cli_env: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify clear error messages when --col is missing/ambiguous or non-integer."""
    cache = str(cli_env["cache_dir"])
    bad_cols = tmp_path / "no_std_col.tsv"
    pl.DataFrame({"foo": [562], "bar": [10]}).write_csv(bad_cols, separator="\t")

    assert main(["annotate", "-c", cache, "-i", str(bad_cols)]) == 2
    assert "Could not auto-detect" in capsys.readouterr().err

    assert main(["annotate", "-c", cache, "-i", str(bad_cols), "--col", "99"]) == 2
    assert "out of range" in capsys.readouterr().err

    non_int = tmp_path / "non_int.tsv"
    pl.DataFrame({"tax_id": ["not_an_id"], "reads": [5]}).write_csv(non_int, separator="\t")
    assert main(["annotate", "-c", cache, "-i", str(non_int)]) == 2
    assert "must contain integer TaxIDs" in capsys.readouterr().err


# ------------------------------------------------------------------
# clade & filter
# ------------------------------------------------------------------


def test_cli_clade_and_filter_workflows(
    cli_env: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify joltax clade (--rank, --annotate) and joltax filter (--exclusive, --invert, --allow-missing)."""
    cache = str(cli_env["cache_dir"])

    # 1. clade raw TaxIDs + --rank + --annotate
    assert main(["clade", "-c", cache, "543"]) == 0
    clade_ids = [int(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert clade_ids[0] == 543
    assert set(clade_ids) == {543, 561, 562, 564, 590, 28901, 59201}

    assert main(["clade", "-c", cache, "2", "--rank", "species"]) == 0
    bact_sp = [int(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert set(bact_sp) == {562, 564, 28901, 1423}

    assert main(["clade", "-c", cache, "561", "--annotate"]) == 0
    clade_df = pl.read_csv(io.StringIO(capsys.readouterr().out), separator="\t")
    assert clade_df["t_id"].to_list() == [561, 562, 564]
    assert clade_df["t_genus"].to_list() == ["Escherichia"] * 3

    # 2. filter on a TSV table: inclusive, --exclusive, --invert, and --allow-missing
    table_path = tmp_path / "hits.tsv"
    pl.DataFrame(
        {"t_id": [0, 543, 562, 590, 9606, 2697049], "reads": [5, 10, 20, 30, 40, 50]}
    ).write_csv(table_path, separator="\t")

    # Default strict fails on Kraken TaxID 0
    assert main(["filter", "-c", cache, "543", "-i", str(table_path)]) == 1
    assert "not found" in capsys.readouterr().err

    # Inclusive with --allow-missing
    assert main(["filter", "-c", cache, "543", "-i", str(table_path), "--allow-missing"]) == 0
    kept_inc = pl.read_csv(io.StringIO(capsys.readouterr().out), separator="\t")
    assert kept_inc["t_id"].to_list() == [543, 562, 590]

    # --exclusive drops ancestor 543 itself
    assert (
        main(
            ["filter", "-c", cache, "543", "-i", str(table_path), "--exclusive", "--allow-missing"]
        )
        == 0
    )
    kept_exc = pl.read_csv(io.StringIO(capsys.readouterr().out), separator="\t")
    assert kept_exc["t_id"].to_list() == [562, 590]

    # --invert drops Enterobacteriaceae and keeps everything else (including 0, 9606, 2697049)
    assert (
        main(["filter", "-c", cache, "543", "-i", str(table_path), "--invert", "--allow-missing"])
        == 0
    )
    kept_inv = pl.read_csv(io.StringIO(capsys.readouterr().out), separator="\t")
    assert kept_inv["t_id"].to_list() == [0, 9606, 2697049]

    # Plain TaxID stream filtering via stdin
    monkeypatch.setattr(sys, "stdin", io.StringIO("562\n9606\n2697049\n"))
    assert main(["filter", "-c", cache, "2759", "-"]) == 0
    assert capsys.readouterr().out.splitlines() == ["9606"]

    # Multi-stage tabular pipe: filter (drop human 9606) -> annotate -
    assert (
        main(["filter", "-c", cache, "9606", "-i", str(table_path), "--invert", "--allow-missing"])
        == 0
    )
    filtered_tsv = capsys.readouterr().out
    monkeypatch.setattr(sys, "stdin", io.StringIO(filtered_tsv))
    assert main(["annotate", "-c", cache, "-", "--allow-missing"]) == 0
    piped_df = pl.read_csv(io.StringIO(capsys.readouterr().out), separator="\t")
    assert piped_df["t_id"].to_list() == [0, 543, 562, 590, 2697049]
    assert piped_df.columns[0] == "t_id"
    assert piped_df.columns[1] == "t_macro_group"
    assert piped_df.columns[-1] == "reads"
    assert piped_df["t_scientific_name"].to_list()[0] is None
    assert piped_df["t_scientific_name"].to_list()[2] == "Escherichia coli"


# ------------------------------------------------------------------
# completion (bash, zsh, fish) & python -m joltax smoke check
# ------------------------------------------------------------------


@pytest.mark.parametrize("shell", SUPPORTED_SHELLS)
def test_cli_completion_generation_and_install(
    shell: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify completion script generation for bash/zsh/fish and safe installation."""
    assert main(["completion", shell]) == 0
    script = capsys.readouterr().out
    assert "joltax" in script
    for subcmd in ("build", "info", "annotate", "clade", "filter", "completion"):
        assert subcmd in script
    assert script == generate_completion(shell)

    # Syntax-check the generated bash completion script with `bash -n` when available
    if shell == "bash" and shutil.which("bash"):
        proc = subprocess.run(
            ["bash", "-n"], input=script, text=True, capture_output=True, check=False
        )
        assert proc.returncode == 0, f"Invalid bash completion syntax: {proc.stderr}"

    installed = install_completion(shell, home_dir=tmp_path)
    assert installed.exists()
    assert installed.read_text(encoding="utf-8") == script


def test_python_module_entrypoint() -> None:
    """Verify `python -m joltax --version` executes cleanly as a subprocess."""
    proc = subprocess.run(
        [sys.executable, "-m", "joltax", "--version"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "joltax " in proc.stdout
