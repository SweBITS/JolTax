"""Lightweight zero-dependency command-line interface for JolTax.

Provides a fast Unix-friendly ``joltax`` executable built solely on Python's
standard library ``argparse`` plus Polars' native TSV/CSV/Parquet I/O:

- ``joltax build``      : Build and persist a binary cache from ``.dmp`` files.
- ``joltax info``       : Inspect cache provenance, node counts, and ranks.
- ``joltax annotate``   : Annotate positional TaxIDs, stdin streams, or
                          TSV/CSV/Parquet (``.gz``) tables.
- ``joltax clade``      : List clade TaxIDs (with optional ``--rank`` / ``--annotate``).
- ``joltax filter``     : Filter a table or TaxID stream by O(1) clade membership.
- ``joltax completion`` : Print or install ``bash`` / ``zsh`` / ``fish`` tab-completion.

All progress logs and diagnostics go to ``stderr`` so ``stdout`` stays cleanly
pipeable across Unix pipelines.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np
import polars as pl

from .completion import SUPPORTED_SHELLS, generate_completion, install_completion
from .constants import __version__
from .exceptions import TaxIDNotFoundError, TaxonomyIntegrityError
from .joltree import JolTree

DEFAULT_CACHE_ENV = "JOLTAX_CACHE"

# Preferred TaxID column names checked (case-insensitively) when --col is omitted
# on a multi-column table.
AUTO_TAXID_COLUMNS: Tuple[str, ...] = ("t_id", "tax_id", "taxid")


class _CLIUsageError(Exception):
    """Internal exception mapped to CLI exit status 2 (invalid user invocation)."""


# ------------------------------------------------------------------
# Logging & Tree Loading
# ------------------------------------------------------------------


def _configure_logging(verbose: bool) -> None:
    """Configures ``joltax`` logging on ``stderr`` so ``stdout`` stays pipe-safe."""
    pkg_logger = logging.getLogger("joltax")
    # Remove any previous CLI stream handlers to avoid duplicate output across
    # repeated in-process main() invocations (e.g., in pytest).
    pkg_logger.handlers = [
        h for h in pkg_logger.handlers if not getattr(h, "_joltax_cli_handler", False)
    ]
    handler = logging.StreamHandler(sys.stderr)
    handler._joltax_cli_handler = True  # type: ignore[attr-defined]
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    pkg_logger.addHandler(handler)
    pkg_logger.setLevel(logging.INFO if verbose else logging.WARNING)


def get_default_cache_dir() -> Path:
    """Returns the default user cache directory (``$XDG_CACHE_HOME/joltax`` or ``~/.cache/joltax``).

    Returns:
        :class:`pathlib.Path` pointing to the default binary cache directory.
    """
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg_cache) if xdg_cache else (Path.home() / ".cache")
    return base / "joltax"


def _load_tree(args: argparse.Namespace) -> JolTree:
    """Loads a :class:`JolTree` from ``--cache``, ``--tax-dir``, ``JOLTAX_CACHE``, or default cache.

    Resolution priority:
    1. Explicit ``-c`` / ``--cache``
    2. Explicit ``--tax-dir`` (one-off build from ``nodes.dmp`` + ``names.dmp``)
    3. ``JOLTAX_CACHE`` environment variable
    4. Default user cache (``$XDG_CACHE_HOME/joltax`` or ``~/.cache/joltax``)

    Args:
        args : Parsed CLI arguments containing ``cache`` and ``tax_dir``.

    Returns:
        A ready-to-query :class:`JolTree` instance.

    Raises:
        _CLIUsageError : If both ``--cache`` and ``--tax-dir`` are passed, or
                         if no taxonomy source is configured/built.
    """
    if args.cache and args.tax_dir:
        raise _CLIUsageError("Specify either --cache or --tax-dir, not both.")

    if args.cache:
        return JolTree.load(args.cache)

    if args.tax_dir:
        return JolTree(tax_dir=args.tax_dir)

    env_cache = os.environ.get(DEFAULT_CACHE_ENV)
    if env_cache:
        return JolTree.load(env_cache)

    default_cache = get_default_cache_dir()
    if (default_cache / "metadata.json").exists():
        return JolTree.load(str(default_cache))

    raise _CLIUsageError(
        f"No taxonomy cache found (checked ${DEFAULT_CACHE_ENV} and default '{default_cache}'). "
        "Run 'joltax build <tax_dir>' to populate the default cache, pass -c/--cache or --tax-dir, "
        f"or set {DEFAULT_CACHE_ENV}."
    )


# ------------------------------------------------------------------
# Format Detection & Table / Stream I/O
# ------------------------------------------------------------------


def _normalize_sep(sep: Optional[str]) -> Optional[str]:
    """Normalizes common escaped delimiter literals like ``'\\t'`` from shell args."""
    if sep == r"\t":
        return "\t"
    return sep


def _detect_format(path: str) -> Tuple[str, bool]:
    """Infers ``(format_name, is_gzip)`` from a file path extension.

    Args:
        path : Filesystem path (e.g., ``'counts.tsv.gz'``, ``'data.parquet'``).

    Returns:
        A 2-tuple ``(fmt, is_gzip)`` where ``fmt`` is ``'parquet'``, ``'csv'``,
        or ``'tsv'`` and ``is_gzip`` indicates gzip compression.
    """
    lower = path.lower()
    if lower.endswith(".parquet") or lower.endswith(".pq"):
        return "parquet", False

    is_gzip = lower.endswith(".gz")
    stem = lower[:-3] if is_gzip else lower
    if stem.endswith(".csv"):
        return "csv", is_gzip
    return "tsv", is_gzip


def _parse_plain_taxids(lines: Sequence[str], source_label: str) -> List[int]:
    """Parses one integer TaxID per non-blank line.

    Args:
        lines        : Iterable of raw text lines.
        source_label : Human-readable source label for error messages.

    Returns:
        List of parsed integer TaxIDs.

    Raises:
        _CLIUsageError : If any non-blank line cannot be parsed as an integer.
    """
    tax_ids: List[int] = []
    for line_no, raw in enumerate(lines, start=1):
        text = raw.strip()
        if not text:
            continue
        try:
            tax_ids.append(int(text))
        except ValueError as exc:
            raise _CLIUsageError(
                f"Invalid integer TaxID {text!r} on line {line_no} of {source_label}."
            ) from exc
    return tax_ids


def _looks_like_plain_taxid_stream(text: str, sep: str) -> bool:
    """Heuristically detects whether a piped stdin stream is a bare TaxID list.

    Returns True when the first non-empty line contains no delimiter ``sep`` and
    parses cleanly as an integer (for example, output piped from ``joltax clade``).
    """
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if sep in stripped:
            return False
        try:
            int(stripped)
            return True
        except ValueError:
            return False
    return True


def _read_tabular_or_plain(
    input_path: Optional[str],
    *,
    sep: Optional[str],
    no_header: bool,
) -> Tuple[Optional[pl.DataFrame], Optional[List[int]]]:
    """Reads either a structured table or a headerless plain TaxID list.

    Args:
        input_path : Path to input file, ``'-'``, or ``None`` (reads stdin).
        sep        : Optional explicit field delimiter override.
        no_header  : If True, always parse input as one TaxID per line.

    Returns:
        Either ``(df, None)`` for tabular input or ``(None, tax_ids)`` for a
        plain TaxID list.

    Raises:
        FileNotFoundError : If ``input_path`` does not exist on disk.
        _CLIUsageError    : If stdin is an interactive TTY with no input given,
                            or if plain TaxID parsing fails.
    """
    sep = _normalize_sep(sep)
    is_stdin = input_path is None or input_path == "-"
    if is_stdin:
        if input_path is None and sys.stdin.isatty():
            raise _CLIUsageError(
                "No input provided. Pass -i/--input <file>, positional TaxIDs, or pipe via stdin."
            )
        raw_text = sys.stdin.read()
        effective_sep = sep if sep is not None else "\t"
        if no_header or _looks_like_plain_taxid_stream(raw_text, effective_sep):
            return None, _parse_plain_taxids(raw_text.splitlines(), "stdin")
        if not raw_text.strip():
            return None, []
        df = pl.read_csv(
            io.BytesIO(raw_text.encode("utf-8")),
            separator=effective_sep,
            infer_schema_length=10_000,
        )
        return df, None

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    fmt, is_gzip = _detect_format(input_path)
    if no_header:
        if fmt == "parquet":
            raise _CLIUsageError("--no-header cannot be combined with Parquet input.")
        opener = gzip.open if is_gzip else open
        with opener(input_path, "rt", encoding="utf-8") as handle:
            return None, _parse_plain_taxids(handle.readlines(), input_path)

    if fmt == "parquet":
        return pl.read_parquet(input_path), None

    effective_sep = sep if sep is not None else ("," if fmt == "csv" else "\t")
    df = pl.read_csv(
        input_path,
        separator=effective_sep,
        infer_schema_length=10_000,
    )
    return df, None


def _resolve_taxid_column(df: pl.DataFrame, col_spec: Optional[str]) -> str:
    """Resolves the TaxID column name from ``--col`` (name or 1-based index) or auto-detection.

    Args:
        df       : Input Polars DataFrame.
        col_spec : Optional column name or 1-based integer index string from ``--col``.

    Returns:
        The resolved column name present in ``df.columns``.

    Raises:
        _CLIUsageError : If the column cannot be located or auto-detected unambiguously.
    """
    if df.width == 0:
        raise _CLIUsageError("Input table has no columns.")

    if col_spec is not None:
        # Exact column name always takes precedence (even if a column is named "1").
        if col_spec in df.columns:
            return col_spec
        if col_spec.isdigit():
            idx_1based = int(col_spec)
            if 1 <= idx_1based <= df.width:
                return df.columns[idx_1based - 1]
            raise _CLIUsageError(
                f"Column index {idx_1based} is out of range for table with {df.width} column(s)."
            )
        raise _CLIUsageError(
            f"Column {col_spec!r} not found in input table. "
            f"Available columns: {', '.join(df.columns[:20])}"
            + (" ..." if df.width > 20 else "")
        )

    if df.width == 1:
        return df.columns[0]

    # Auto-detect standard TaxID column names (exact match first, then case-insensitive).
    for candidate in AUTO_TAXID_COLUMNS:
        if candidate in df.columns:
            return candidate
    lower_map = {col.lower(): col for col in df.columns}
    for candidate in AUTO_TAXID_COLUMNS:
        if candidate in lower_map:
            return lower_map[candidate]

    raise _CLIUsageError(
        "Could not auto-detect the TaxID column (expected one of: "
        f"{', '.join(AUTO_TAXID_COLUMNS)}). Pass --col <name_or_1based_index>. "
        f"Available columns: {', '.join(df.columns[:20])}"
        + (" ..." if df.width > 20 else "")
    )


def _extract_taxid_series(df: pl.DataFrame, col_name: str) -> pl.Series:
    """Extracts and validates an integer TaxID Polars Series from ``df[col_name]``."""
    series = df[col_name]
    if series.dtype.is_integer():
        return series

    # Empty CSV columns may be inferred as String/Null; allow 0-row tables cleanly.
    if len(series) == 0:
        return pl.Series(col_name, [], dtype=pl.Int64)

    if series.dtype == pl.String:
        casted = series.str.strip_chars().cast(pl.Int64, strict=False)
        if casted.null_count() == series.null_count():
            return casted

    raise _CLIUsageError(
        f"Column {col_name!r} must contain integer TaxIDs, got Polars dtype {series.dtype}."
    )


def _write_dataframe(
    df: pl.DataFrame,
    output_path: Optional[str],
    *,
    out_sep: Optional[str] = None,
) -> None:
    """Writes a Polars DataFrame to stdout (TSV) or to ``.tsv/.csv/.parquet/.gz``.

    Note: Polars ``write_csv`` does not auto-compress ``.gz`` filenames, so
    gzip outputs are streamed explicitly through :func:`gzip.open`.

    Args:
        df          : Polars DataFrame to write.
        output_path : Destination file path, ``'-'``, or ``None`` for ``stdout``.
        out_sep     : Optional delimiter override for delimited text outputs.
    """
    out_sep = _normalize_sep(out_sep)
    if output_path is None or output_path == "-":
        sep = out_sep if out_sep is not None else "\t"
        buf = io.BytesIO()
        df.write_csv(buf, separator=sep)
        sys.stdout.write(buf.getvalue().decode("utf-8"))
        return

    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    fmt, is_gzip = _detect_format(output_path)
    if fmt == "parquet":
        df.write_parquet(output_path)
        return

    sep = out_sep if out_sep is not None else ("," if fmt == "csv" else "\t")
    if is_gzip:
        with gzip.open(output_path, "wb") as gz_handle:
            df.write_csv(gz_handle, separator=sep)
    else:
        df.write_csv(output_path, separator=sep)


def _write_taxid_lines(tax_ids: Sequence[int], output_path: Optional[str]) -> None:
    """Writes one TaxID per line to ``stdout`` or a plain/gzip file."""
    content = "".join(f"{tid}\n" for tid in tax_ids)
    if output_path is None or output_path == "-":
        sys.stdout.write(content)
        return

    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    _, is_gzip = _detect_format(output_path)
    opener = gzip.open if is_gzip else open
    with opener(output_path, "wt", encoding="utf-8") as handle:
        handle.write(content)


# ------------------------------------------------------------------
# Subcommand Handlers
# ------------------------------------------------------------------


def _cmd_build(args: argparse.Namespace) -> int:
    """Builds a :class:`JolTree` from ``.dmp`` files and saves a binary cache."""
    if args.tax_dir and (args.nodes or args.names):
        raise _CLIUsageError("Pass either a positional tax_dir OR --nodes/--names, not both.")
    if not args.tax_dir and not (args.nodes and args.names):
        raise _CLIUsageError(
            "Provide a taxonomy directory (containing nodes.dmp & names.dmp) "
            "or both --nodes and --names."
        )

    output_dir = args.output if args.output is not None else str(get_default_cache_dir())
    t0 = time.perf_counter()
    if args.tax_dir:
        tree = JolTree(tax_dir=args.tax_dir)
    else:
        tree = JolTree(nodes=args.nodes, names=args.names)
    tree.save(output_dir)
    elapsed = time.perf_counter() - t0

    summary = tree.summary
    print(
        f"Built and saved cache to {output_dir} in {elapsed:.2f}s "
        f"({summary['node_count']:,} nodes, top_rank={summary['top_rank']!r}, "
        f"max_depth={summary['max_depth']}, ranks={summary['ranks_present']})."
    )
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    """Prints provenance and structural metadata for a taxonomy cache or dump."""
    tree = _load_tree(args)
    summary = tree.summary

    if args.json:
        payload = dict(summary)
        if args.ranks:
            payload["available_ranks"] = tree.available_ranks
        print(json.dumps(payload, indent=2))
        return 0

    print(f"Nodes:           {summary['node_count']:,}")
    print(f"Top rank:        {summary['top_rank']}")
    print(f"Max depth:       {summary['max_depth']}")
    print(f"Distinct ranks:  {summary['ranks_present']}")
    print(f"Package version: {summary['package_version']}")
    print(f"Build time:      {summary['build_time']}")
    print(f"Source nodes:    {summary['source_nodes']}")
    print(f"Source names:    {summary['source_names']}")
    if args.ranks:
        print(f"Available ranks: {', '.join(tree.available_ranks)}")
    return 0


def _cmd_annotate(args: argparse.Namespace) -> int:
    """Annotates positional TaxIDs, plain TaxID lists, or delimited/Parquet tables."""
    if args.append and args.annotations_only:
        raise _CLIUsageError("--append and --annotations-only are mutually exclusive.")
    if args.targets and args.input is not None:
        raise _CLIUsageError("Pass either positional arguments OR -i/--input, not both.")

    strict = not args.allow_missing
    tree = _load_tree(args)

    # Resolve positional targets: support `joltax annotate 9606 562`,
    # `joltax annotate counts.tsv.gz`, or `joltax annotate -` (stdin).
    input_source = args.input
    positional_tax_ids: List[int] = []
    if args.targets:
        if len(args.targets) == 1 and args.targets[0] == "-":
            input_source = "-"
        elif len(args.targets) == 1 and os.path.exists(args.targets[0]):
            input_source = args.targets[0]
        else:
            # Check if all targets parse as integers; if a single non-integer path
            # was given that doesn't exist, surface a clean FileNotFoundError.
            try:
                positional_tax_ids = [int(tok) for tok in args.targets]
            except ValueError as exc:
                if len(args.targets) == 1:
                    raise FileNotFoundError(
                        f"Input file not found (and not an integer TaxID): {args.targets[0]}"
                    ) from exc
                raise _CLIUsageError(
                    f"Invalid TaxID argument in {args.targets!r}: expected integers or a single file path."
                ) from exc

    # Mode 1: Positional TaxIDs on the command line (e.g., `joltax annotate 9606 562`)
    if positional_tax_ids:
        ann_df = tree.annotate(positional_tax_ids, strict=strict)
        _write_dataframe(ann_df, args.output, out_sep=args.out_sep)
        return 0

    # Mode 2 & 3: Table or plain TaxID stream from file / stdin
    input_df, plain_ids = _read_tabular_or_plain(
        input_source, sep=args.sep, no_header=args.no_header
    )
    if plain_ids is not None:
        ann_df = tree.annotate(plain_ids, strict=strict)
        _write_dataframe(ann_df, args.output, out_sep=args.out_sep)
        return 0

    assert input_df is not None
    taxid_col = _resolve_taxid_column(input_df, args.col)
    taxid_series = _extract_taxid_series(input_df, taxid_col)
    ann_df = tree.annotate(taxid_series, strict=strict)

    if args.annotations_only:
        _write_dataframe(ann_df, args.output, out_sep=args.out_sep)
        return 0

    # Merge annotation metadata columns onto the input table row-by-row (1-to-1
    # aligned, preserving exact input row order and duplicates without a hash join).
    meta_cols = [col for col in ann_df.columns if col != "t_id"]
    meta_col_set = set(meta_cols)

    # Drop any pre-existing colliding t_* metadata columns so re-annotating a
    # previously annotated table updates cleanly without DuplicateError.
    preserved_input_cols = [
        col for col in input_df.columns if col not in meta_col_set
    ]
    base_df = input_df.select(preserved_input_cols)
    meta_df = ann_df.select(meta_cols)

    if args.append:
        result_df = pl.concat([base_df, meta_df], how="horizontal")
    else:
        # Default prepend layout: [taxid_col, t_macro_group .. t_rank, <remaining input cols>]
        other_cols = [col for col in preserved_input_cols if col != taxid_col]
        parts = [base_df.select([taxid_col]), meta_df]
        if other_cols:
            parts.append(base_df.select(other_cols))
        result_df = pl.concat(parts, how="horizontal")

    _write_dataframe(result_df, args.output, out_sep=args.out_sep)
    return 0


def _cmd_clade(args: argparse.Namespace) -> int:
    """Outputs all descendants of a TaxID (optionally filtered by rank or annotated)."""
    strict = not args.allow_missing
    tree = _load_tree(args)

    if args.rank is not None:
        clade_ids = tree.get_clade_at_rank(args.tax_id, args.rank, strict=strict)
    else:
        clade_ids = tree.get_clade(args.tax_id, strict=strict)

    if args.annotate:
        ann_df = tree.annotate(clade_ids, strict=True)
        _write_dataframe(ann_df, args.output, out_sep=args.out_sep)
    else:
        _write_taxid_lines(clade_ids, args.output)
    return 0


def _cmd_filter(args: argparse.Namespace) -> int:
    """Filters a table or TaxID stream to rows descending from ``ancestor_id``."""
    if args.input_file is not None and args.input is not None:
        raise _CLIUsageError("Pass either positional INPUT_FILE OR -i/--input, not both.")

    strict = not args.allow_missing
    inclusive = not args.exclusive
    tree = _load_tree(args)

    input_source = args.input if args.input is not None else args.input_file
    input_df, plain_ids = _read_tabular_or_plain(
        input_source, sep=args.sep, no_header=args.no_header
    )
    if plain_ids is not None:
        mask = tree.is_descendant_batch(
            plain_ids, args.ancestor_id, strict=strict, inclusive=inclusive
        )
        if args.invert:
            mask = ~mask
        kept = [tid for tid, keep in zip(plain_ids, mask.tolist()) if keep]
        _write_taxid_lines(kept, args.output)
        return 0

    assert input_df is not None
    taxid_col = _resolve_taxid_column(input_df, args.col)
    taxid_series = _extract_taxid_series(input_df, taxid_col)
    mask = tree.is_descendant_batch(
        taxid_series, args.ancestor_id, strict=strict, inclusive=inclusive
    )
    if args.invert:
        mask = ~mask

    filtered_df = input_df.filter(pl.Series(mask))
    _write_dataframe(filtered_df, args.output, out_sep=args.out_sep)
    return 0


def _cmd_completion(args: argparse.Namespace) -> int:
    """Prints or installs a shell tab-completion script."""
    if args.install:
        installed_path = install_completion(args.shell)
        print(f"Installed {args.shell} completion script to {installed_path}", file=sys.stderr)
        if args.shell == "zsh":
            print(
                "Ensure ~/.zfunc is in your $fpath and run 'autoload -Uz compinit && compinit' in ~/.zshrc.",
                file=sys.stderr,
            )
        elif args.shell == "bash":
            print(
                f"Start a new bash shell (or run 'source {installed_path}') to activate.",
                file=sys.stderr,
            )
        return 0

    sys.stdout.write(generate_completion(args.shell))
    return 0


# ------------------------------------------------------------------
# Argument Parser Construction & Main Entry Point
# ------------------------------------------------------------------


def _add_taxonomy_source_args(parser: argparse.ArgumentParser) -> None:
    """Adds shared ``-c/--cache`` and ``--tax-dir`` flags to a subparser."""
    parser.add_argument(
        "-c",
        "--cache",
        metavar="DIR",
        help=(
            f"Path to a binary JolTax cache directory "
            f"(defaults to ${DEFAULT_CACHE_ENV} or ~/.cache/joltax)."
        ),
    )
    parser.add_argument(
        "--tax-dir",
        metavar="DIR",
        help="Build on the fly from a directory containing nodes.dmp and names.dmp.",
    )


def _add_verbose_arg(parser: argparse.ArgumentParser) -> None:
    """Adds ``-v/--verbose`` flag so it works before or after the subcommand."""
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Enable verbose INFO progress logs on stderr.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Constructs the root ``argparse.ArgumentParser`` for the ``joltax`` CLI.

    Returns:
        Configured :class:`argparse.ArgumentParser` with all 6 subcommands.
    """
    parser = argparse.ArgumentParser(
        prog="joltax",
        description="JolTax: fast vectorized taxonomy queries and mass annotation.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"joltax {__version__}",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="Enable verbose INFO progress logs on stderr.",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    # 1. joltax build
    p_build = subparsers.add_parser(
        "build",
        help="Build and save a binary cache from NCBI/GTDB .dmp files.",
    )
    _add_verbose_arg(p_build)
    p_build.add_argument(
        "tax_dir",
        nargs="?",
        metavar="TAX_DIR",
        help="Directory containing nodes.dmp and names.dmp.",
    )
    p_build.add_argument("--nodes", metavar="FILE", help="Explicit path to nodes.dmp.")
    p_build.add_argument("--names", metavar="FILE", help="Explicit path to names.dmp.")
    p_build.add_argument(
        "-o",
        "--output",
        metavar="CACHE_DIR",
        help="Output directory for the saved binary cache (defaults to ~/.cache/joltax).",
    )
    p_build.set_defaults(handler=_cmd_build)

    # 2. joltax info
    p_info = subparsers.add_parser(
        "info",
        help="Display provenance, node count, top rank, and available ranks.",
    )
    _add_verbose_arg(p_info)
    _add_taxonomy_source_args(p_info)
    p_info.add_argument("--json", action="store_true", help="Emit metadata as JSON.")
    p_info.add_argument(
        "--ranks", action="store_true", help="Also display all available taxonomic ranks."
    )
    p_info.set_defaults(handler=_cmd_info)

    # 3. joltax annotate
    p_ann = subparsers.add_parser(
        "annotate",
        help="Annotate TaxIDs or TSV/CSV/Parquet tables with canonical lineages.",
    )
    _add_verbose_arg(p_ann)
    _add_taxonomy_source_args(p_ann)
    p_ann.add_argument(
        "targets",
        nargs="*",
        metavar="TARGET",
        help="Input file path, '-' for stdin, or one or more integer TaxIDs.",
    )
    p_ann.add_argument(
        "-i",
        "--input",
        metavar="FILE",
        help="Input .tsv/.csv/.parquet (optionally .gz) file, or '-' for stdin.",
    )
    p_ann.add_argument(
        "-o",
        "--output",
        metavar="FILE",
        help="Output file (.tsv/.csv/.parquet/.gz); defaults to TSV on stdout.",
    )
    p_ann.add_argument(
        "--col",
        metavar="COL",
        help="TaxID column name or 1-based index (auto-detects t_id/tax_id/taxid if omitted).",
    )
    p_ann.add_argument("--sep", metavar="CHAR", help="Override input column delimiter.")
    p_ann.add_argument("--out-sep", metavar="CHAR", help="Override output column delimiter.")
    p_ann.add_argument(
        "--no-header",
        action="store_true",
        help="Treat input file/stdin as a headerless one-TaxID-per-line list.",
    )
    p_ann.add_argument(
        "--append",
        action="store_true",
        help="Append t_* metadata columns to the right of existing input columns.",
    )
    p_ann.add_argument(
        "--annotations-only",
        action="store_true",
        help="Emit only the 14 t_* annotation columns without input table columns.",
    )
    p_ann.add_argument(
        "--allow-missing",
        "--no-strict",
        dest="allow_missing",
        action="store_true",
        help="Emit null metadata for TaxIDs absent from the tree instead of failing.",
    )
    p_ann.set_defaults(handler=_cmd_annotate)

    # 4. joltax clade
    p_clade = subparsers.add_parser(
        "clade",
        help="List all TaxIDs (or an annotated table) within a clade in DFS pre-order.",
    )
    _add_verbose_arg(p_clade)
    _add_taxonomy_source_args(p_clade)
    p_clade.add_argument("tax_id", type=int, metavar="TAX_ID", help="Root TaxID of the clade.")
    p_clade.add_argument(
        "--rank",
        metavar="RANK",
        help="Restrict clade output to descendants of a specific rank (e.g., species).",
    )
    p_clade.add_argument(
        "--annotate",
        action="store_true",
        help="Output a full t_* annotation table instead of one TaxID per line.",
    )
    p_clade.add_argument(
        "-o",
        "--output",
        metavar="FILE",
        help="Output file path (defaults to stdout).",
    )
    p_clade.add_argument(
        "--out-sep",
        metavar="CHAR",
        help="Override output delimiter when --annotate is used.",
    )
    p_clade.add_argument(
        "--allow-missing",
        "--no-strict",
        dest="allow_missing",
        action="store_true",
        help="Emit empty output if TAX_ID is absent from the tree instead of failing.",
    )
    p_clade.set_defaults(handler=_cmd_clade)

    # 5. joltax filter
    p_filter = subparsers.add_parser(
        "filter",
        help="Filter a table or TaxID stream by O(1) clade membership.",
    )
    _add_verbose_arg(p_filter)
    _add_taxonomy_source_args(p_filter)
    p_filter.add_argument(
        "ancestor_id",
        type=int,
        metavar="ANCESTOR_ID",
        help="Target clade root TaxID.",
    )
    p_filter.add_argument(
        "input_file",
        nargs="?",
        metavar="INPUT_FILE",
        help="Optional positional input file path or '-' for stdin.",
    )
    p_filter.add_argument(
        "-i",
        "--input",
        metavar="FILE",
        help="Input .tsv/.csv/.parquet (optionally .gz) file, or '-' for stdin.",
    )
    p_filter.add_argument(
        "-o",
        "--output",
        metavar="FILE",
        help="Output file (.tsv/.csv/.parquet/.gz); defaults to TSV on stdout.",
    )
    p_filter.add_argument(
        "--col",
        metavar="COL",
        help="TaxID column name or 1-based index (auto-detects t_id/tax_id/taxid if omitted).",
    )
    p_filter.add_argument("--sep", metavar="CHAR", help="Override input column delimiter.")
    p_filter.add_argument("--out-sep", metavar="CHAR", help="Override output column delimiter.")
    p_filter.add_argument(
        "--no-header",
        action="store_true",
        help="Treat input file/stdin as a headerless one-TaxID-per-line list.",
    )
    p_filter.add_argument(
        "--exclusive",
        action="store_true",
        help="Match only strict descendants (exclude ANCESTOR_ID itself).",
    )
    p_filter.add_argument(
        "--invert",
        action="store_true",
        help="Keep rows that are NOT descendants of ANCESTOR_ID.",
    )
    p_filter.add_argument(
        "--allow-missing",
        "--no-strict",
        dest="allow_missing",
        action="store_true",
        help="Treat missing TaxIDs as non-descendants instead of raising an error.",
    )
    p_filter.set_defaults(handler=_cmd_filter)

    # 6. joltax completion
    p_comp = subparsers.add_parser(
        "completion",
        help="Print or install shell tab-completion scripts (bash, zsh, fish).",
    )
    p_comp.add_argument(
        "shell",
        choices=SUPPORTED_SHELLS,
        help="Target shell.",
    )
    p_comp.add_argument(
        "--install",
        action="store_true",
        help="Write the completion script to the standard user completion directory.",
    )
    p_comp.set_defaults(handler=_cmd_completion)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Main entry point for the ``joltax`` command-line interface.

    Args:
        argv : Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit status code (``0`` on success, ``1`` on data/runtime error,
        ``2`` on CLI usage error).
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    if not getattr(args, "command", None):
        parser.print_help(sys.stderr)
        return 2

    _configure_logging(bool(getattr(args, "verbose", False)))

    try:
        return int(args.handler(args))
    except _CLIUsageError as exc:
        print(f"joltax: error: {exc}", file=sys.stderr)
        return 2
    except (
        TaxIDNotFoundError,
        TaxonomyIntegrityError,
        FileNotFoundError,
        NotADirectoryError,
        RuntimeError,
        ValueError,
        TypeError,
        OverflowError,
    ) as exc:
        print(f"joltax: error: {exc}", file=sys.stderr)
        return 1
    except BrokenPipeError:
        # Clean Unix behavior when piping stdout into `head` or similar tools.
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
