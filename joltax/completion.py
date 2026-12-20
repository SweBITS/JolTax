"""Static shell tab-completion generators for the ``joltax`` CLI.

Generates zero-dependency completion scripts for ``bash``, ``zsh``, and ``fish``
covering subcommands, flags, file/directory paths, and common taxonomic rank
names—eliminating Python startup latency on ``<TAB>`` while requiring no extra
runtime packages.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple

from .constants import CANONICAL_RANKS

SUPPORTED_SHELLS: Tuple[str, ...] = ("bash", "zsh", "fish")

# Common ranks offered for tab-completion on `joltax clade --rank`.
COMPLETION_RANKS: Tuple[str, ...] = (
    *CANONICAL_RANKS,
    "subspecies",
    "strain",
    "clade",
    "no rank",
)

# Subcommand list and per-subcommand option flags kept in one declarative map.
SUBCOMMANDS: Tuple[str, ...] = (
    "build",
    "info",
    "annotate",
    "clade",
    "filter",
    "completion",
)

GLOBAL_FLAGS: Tuple[str, ...] = ("-h", "--help", "-V", "--version", "-v", "--verbose")

SUBCOMMAND_FLAGS: Dict[str, Tuple[str, ...]] = {
    "build": ("-h", "--help", "-v", "--verbose", "--nodes", "--names", "-o", "--output"),
    "info": ("-h", "--help", "-v", "--verbose", "-c", "--cache", "--tax-dir", "--json", "--ranks"),
    "annotate": (
        "-h", "--help", "-v", "--verbose",
        "-c", "--cache", "--tax-dir",
        "-i", "--input", "-o", "--output",
        "--col", "--sep", "--out-sep", "--no-header",
        "--append", "--annotations-only",
        "--allow-missing", "--no-strict",
    ),
    "clade": (
        "-h", "--help", "-v", "--verbose",
        "-c", "--cache", "--tax-dir",
        "--rank", "--annotate", "-o", "--output", "--out-sep",
        "--allow-missing", "--no-strict",
    ),
    "filter": (
        "-h", "--help", "-v", "--verbose",
        "-c", "--cache", "--tax-dir",
        "-i", "--input", "-o", "--output",
        "--col", "--sep", "--out-sep", "--no-header",
        "--exclusive", "--invert",
        "--allow-missing", "--no-strict",
    ),
    "completion": ("-h", "--help", "--install"),
}


def generate_completion(shell: str) -> str:
    """Generates a static tab-completion script for ``bash``, ``zsh``, or ``fish``.

    Args:
        shell : Target shell name (``'bash'``, ``'zsh'``, or ``'fish'``).

    Returns:
        The shell completion script as a string ending with a trailing newline.

    Raises:
        ValueError : If ``shell`` is not one of :data:`SUPPORTED_SHELLS`.
    """
    if shell == "bash":
        return _generate_bash_completion()
    if shell == "zsh":
        return _generate_zsh_completion()
    if shell == "fish":
        return _generate_fish_completion()
    raise ValueError(
        f"Unsupported shell '{shell}'. Expected one of: {', '.join(SUPPORTED_SHELLS)}."
    )


def get_completion_install_path(shell: str, home_dir: Optional[Path] = None) -> Path:
    """Returns the standard user-level completion file path for ``shell``.

    Args:
        shell    : Target shell name (``'bash'``, ``'zsh'``, or ``'fish'``).
        home_dir : Optional override for the user home directory (useful for testing).

    Returns:
        Destination :class:`pathlib.Path` for the installed completion script.

    Raises:
        ValueError : If ``shell`` is not supported.
    """
    base = home_dir if home_dir is not None else Path.home()
    if shell == "bash":
        return base / ".local" / "share" / "bash-completion" / "completions" / "joltax"
    if shell == "zsh":
        return base / ".zfunc" / "_joltax"
    if shell == "fish":
        return base / ".config" / "fish" / "completions" / "joltax.fish"
    raise ValueError(
        f"Unsupported shell '{shell}'. Expected one of: {', '.join(SUPPORTED_SHELLS)}."
    )


def install_completion(shell: str, home_dir: Optional[Path] = None) -> Path:
    """Writes the completion script for ``shell`` into its standard user directory.

    Args:
        shell    : Target shell name (``'bash'``, ``'zsh'``, or ``'fish'``).
        home_dir : Optional override for the user home directory (useful for testing).

    Returns:
        The :class:`pathlib.Path` where the completion script was written.

    Raises:
        ValueError : If ``shell`` is not supported.
    """
    target_path = get_completion_install_path(shell, home_dir=home_dir)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(generate_completion(shell), encoding="utf-8")
    return target_path


def _generate_bash_completion() -> str:
    """Builds the Bash programmable completion script for ``joltax``."""
    subcmds = " ".join(SUBCOMMANDS)
    global_opts = " ".join(GLOBAL_FLAGS)
    ranks = " ".join(r for r in COMPLETION_RANKS if " " not in r)
    shells = " ".join(SUPPORTED_SHELLS)

    case_blocks = []
    for subcmd, flags in SUBCOMMAND_FLAGS.items():
        flags_str = " ".join(flags)
        if subcmd == "completion":
            body = (
                f'            if [[ "$cur" == -* ]]; then\n'
                f'                COMPREPLY=( $(compgen -W "{flags_str}" -- "$cur") )\n'
                f'            else\n'
                f'                COMPREPLY=( $(compgen -W "{shells}" -- "$cur") )\n'
                f'            fi'
            )
        elif subcmd == "build":
            body = (
                f'            if [[ "$cur" == -* ]]; then\n'
                f'                COMPREPLY=( $(compgen -W "{flags_str}" -- "$cur") )\n'
                f'            else\n'
                f'                COMPREPLY=( $(compgen -d -- "$cur") )\n'
                f'            fi'
            )
        else:
            body = (
                f'            if [[ "$cur" == -* ]]; then\n'
                f'                COMPREPLY=( $(compgen -W "{flags_str}" -- "$cur") )\n'
                f'            else\n'
                f'                COMPREPLY=( $(compgen -f -- "$cur") )\n'
                f'            fi'
            )
        case_blocks.append(f"        {subcmd})\n{body}\n            ;;")

    cases_sql = "\n".join(case_blocks)
    return f"""# Bash completion for joltax
# Enable immediately: eval "$(joltax completion bash)"
_joltax_completions() {{
    local cur prev cmd i
    COMPREPLY=()
    cur="${{COMP_WORDS[COMP_CWORD]}}"
    prev="${{COMP_WORDS[COMP_CWORD-1]}}"

    # Identify active subcommand (first non-flag word after 'joltax')
    cmd=""
    for ((i = 1; i < COMP_CWORD; i++)); do
        case "${{COMP_WORDS[i]}}" in
            -h|--help|-V|--version|-v|--verbose) continue ;;
            -*) continue ;;
            *) cmd="${{COMP_WORDS[i]}}"; break ;;
        esac
    done

    # Option-argument value completions
    case "$prev" in
        -c|--cache|--tax-dir)
            COMPREPLY=( $(compgen -d -- "$cur") )
            return 0
            ;;
        -i|--input|-o|--output|--nodes|--names)
            COMPREPLY=( $(compgen -f -- "$cur") )
            return 0
            ;;
        --rank)
            COMPREPLY=( $(compgen -W "{ranks}" -- "$cur") )
            return 0
            ;;
    esac

    if [[ -z "$cmd" ]]; then
        if [[ "$cur" == -* ]]; then
            COMPREPLY=( $(compgen -W "{global_opts}" -- "$cur") )
        else
            COMPREPLY=( $(compgen -W "{subcmds}" -- "$cur") )
        fi
        return 0
    fi

    case "$cmd" in
{cases_sql}
    esac
}}

complete -o default -F _joltax_completions joltax
"""


def _generate_zsh_completion() -> str:
    """Builds the Zsh ``compdef`` completion script for ``joltax``."""
    ranks = " ".join(f"'{r}'" for r in COMPLETION_RANKS)
    return f"""#compdef joltax
# Zsh completion for joltax
# Place in your $fpath (e.g., ~/.zfunc/_joltax) or run: eval "$(joltax completion zsh)"

_joltax() {{
    local -a commands
    commands=(
        'build:Build and save a binary taxonomy cache from .dmp files'
        'info:Display taxonomy cache provenance, counts, and ranks'
        'annotate:Annotate TaxIDs or TSV/CSV/Parquet tables with canonical lineages'
        'clade:List all TaxIDs (or annotated table) in a clade'
        'filter:Filter a TSV/CSV/Parquet table to descendants of a TaxID'
        'completion:Print or install shell tab-completion scripts'
    )

    _arguments -C \\
        '(-h --help)'{{-h,--help}}'[Show help message]' \\
        '(-V --version)'{{-V,--version}}'[Show joltax version]' \\
        '(-v --verbose)'{{-v,--verbose}}'[Enable verbose progress logging on stderr]' \\
        '1:command:->cmd' \\
        '*::arg:->args'

    case "$state" in
        cmd)
            _describe -t commands 'joltax command' commands
            ;;
        args)
            case "$words[1]" in
                build)
                    _arguments \\
                        '(-h --help)'{{-h,--help}}'[Show help]' \\
                        '(-v --verbose)'{{-v,--verbose}}'[Verbose logging]' \\
                        '--nodes[Path to nodes.dmp]:nodes file:_files' \\
                        '--names[Path to names.dmp]:names file:_files' \\
                        '(-o --output)'{{-o,--output}}'[Output binary cache directory]:cache dir:_files -/' \\
                        '1:taxonomy directory:_files -/'
                    ;;
                info)
                    _arguments \\
                        '(-h --help)'{{-h,--help}}'[Show help]' \\
                        '(-v --verbose)'{{-v,--verbose}}'[Verbose logging]' \\
                        '(-c --cache)'{{-c,--cache}}'[Binary cache directory]:cache dir:_files -/' \\
                        '--tax-dir[Build on the fly from .dmp directory]:tax dir:_files -/' \\
                        '--json[Emit metadata as JSON]' \\
                        '--ranks[Also list all available ranks]'
                    ;;
                annotate)
                    _arguments \\
                        '(-h --help)'{{-h,--help}}'[Show help]' \\
                        '(-v --verbose)'{{-v,--verbose}}'[Verbose logging]' \\
                        '(-c --cache)'{{-c,--cache}}'[Binary cache directory]:cache dir:_files -/' \\
                        '--tax-dir[Build on the fly from .dmp directory]:tax dir:_files -/' \\
                        '(-i --input)'{{-i,--input}}'[Input table or TaxID file (- for stdin)]:input file:_files' \\
                        '(-o --output)'{{-o,--output}}'[Output file (.tsv/.csv/.parquet/.gz)]:output file:_files' \\
                        '--col[TaxID column name or 1-based index]:column:' \\
                        '--sep[Input delimiter override]:delimiter:' \\
                        '--out-sep[Output delimiter override]:delimiter:' \\
                        '--no-header[Treat input as headerless 1-TaxID-per-line list]' \\
                        '--append[Append t_* columns after input columns]' \\
                        '--annotations-only[Emit only the 14 t_* annotation columns]' \\
                        '(--allow-missing --no-strict)'{{--allow-missing,--no-strict}}'[Emit nulls for unknown TaxIDs]' \\
                        '*:TaxIDs:'
                    ;;
                clade)
                    _arguments \\
                        '(-h --help)'{{-h,--help}}'[Show help]' \\
                        '(-v --verbose)'{{-v,--verbose}}'[Verbose logging]' \\
                        '(-c --cache)'{{-c,--cache}}'[Binary cache directory]:cache dir:_files -/' \\
                        '--tax-dir[Build on the fly from .dmp directory]:tax dir:_files -/' \\
                        '--rank[Filter clade to a specific taxonomic rank]:rank:({ranks})' \\
                        '--annotate[Output full t_* annotation table instead of TaxIDs]' \\
                        '(-o --output)'{{-o,--output}}'[Output file path]:output file:_files' \\
                        '--out-sep[Output delimiter override]:delimiter:' \\
                        '(--allow-missing --no-strict)'{{--allow-missing,--no-strict}}'[Return empty output if TaxID is absent]' \\
                        '1:TaxID:'
                    ;;
                filter)
                    _arguments \\
                        '(-h --help)'{{-h,--help}}'[Show help]' \\
                        '(-v --verbose)'{{-v,--verbose}}'[Verbose logging]' \\
                        '(-c --cache)'{{-c,--cache}}'[Binary cache directory]:cache dir:_files -/' \\
                        '--tax-dir[Build on the fly from .dmp directory]:tax dir:_files -/' \\
                        '(-i --input)'{{-i,--input}}'[Input table or TaxID file (- for stdin)]:input file:_files' \\
                        '(-o --output)'{{-o,--output}}'[Output file (.tsv/.csv/.parquet/.gz)]:output file:_files' \\
                        '--col[TaxID column name or 1-based index]:column:' \\
                        '--sep[Input delimiter override]:delimiter:' \\
                        '--out-sep[Output delimiter override]:delimiter:' \\
                        '--no-header[Treat input as headerless 1-TaxID-per-line list]' \\
                        '--exclusive[Exclude ancestor_id itself (strict descendants only)]' \\
                        '--invert[Keep rows NOT descending from ancestor_id]' \\
                        '(--allow-missing --no-strict)'{{--allow-missing,--no-strict}}'[Treat missing TaxIDs as non-descendants]' \\
                        '1:ancestor TaxID:'
                    ;;
                completion)
                    _arguments \\
                        '(-h --help)'{{-h,--help}}'[Show help]' \\
                        '--install[Write completion script to standard user directory]' \\
                        '1:shell:(bash zsh fish)'
                    ;;
            esac
            ;;
    esac
}}

compdef _joltax joltax
"""


def _generate_fish_completion() -> str:
    """Builds the Fish shell completion script for ``joltax``."""
    ranks = " ".join(f"'{r}'" for r in COMPLETION_RANKS)
    return f"""# Fish completion for joltax
# Save to ~/.config/fish/completions/joltax.fish or run: joltax completion fish | source

set -l __joltax_commands build info annotate clade filter completion

complete -c joltax -f -n "not __fish_seen_subcommand_from $__joltax_commands" -s h -l help -d "Show help message"
complete -c joltax -f -n "not __fish_seen_subcommand_from $__joltax_commands" -s V -l version -d "Show version"
complete -c joltax -f -n "not __fish_seen_subcommand_from $__joltax_commands" -s v -l verbose -d "Verbose logging on stderr"

complete -c joltax -f -n "not __fish_seen_subcommand_from $__joltax_commands" -a build -d "Build and save a binary taxonomy cache"
complete -c joltax -f -n "not __fish_seen_subcommand_from $__joltax_commands" -a info -d "Show cache metadata and ranks"
complete -c joltax -f -n "not __fish_seen_subcommand_from $__joltax_commands" -a annotate -d "Annotate TaxIDs or tables"
complete -c joltax -f -n "not __fish_seen_subcommand_from $__joltax_commands" -a clade -d "List TaxIDs (or table) in a clade"
complete -c joltax -f -n "not __fish_seen_subcommand_from $__joltax_commands" -a filter -d "Filter a table to descendants of a TaxID"
complete -c joltax -f -n "not __fish_seen_subcommand_from $__joltax_commands" -a completion -d "Print or install shell completion"

# build
complete -c joltax -n "__fish_seen_subcommand_from build" -l nodes -r -F -d "Path to nodes.dmp"
complete -c joltax -n "__fish_seen_subcommand_from build" -l names -r -F -d "Path to names.dmp"
complete -c joltax -n "__fish_seen_subcommand_from build" -s o -l output -r -a "(__fish_complete_directories)" -d "Output cache directory"
complete -c joltax -n "__fish_seen_subcommand_from build" -s v -l verbose -d "Verbose logging"

# info
complete -c joltax -n "__fish_seen_subcommand_from info" -s c -l cache -r -a "(__fish_complete_directories)" -d "Binary cache directory"
complete -c joltax -n "__fish_seen_subcommand_from info" -l tax-dir -r -a "(__fish_complete_directories)" -d "Directory with .dmp files"
complete -c joltax -n "__fish_seen_subcommand_from info" -l json -d "Emit metadata as JSON"
complete -c joltax -n "__fish_seen_subcommand_from info" -l ranks -d "List all available ranks"
complete -c joltax -n "__fish_seen_subcommand_from info" -s v -l verbose -d "Verbose logging"

# annotate
complete -c joltax -n "__fish_seen_subcommand_from annotate" -s c -l cache -r -a "(__fish_complete_directories)" -d "Binary cache directory"
complete -c joltax -n "__fish_seen_subcommand_from annotate" -l tax-dir -r -a "(__fish_complete_directories)" -d "Directory with .dmp files"
complete -c joltax -n "__fish_seen_subcommand_from annotate" -s i -l input -r -F -d "Input table or TaxID file"
complete -c joltax -n "__fish_seen_subcommand_from annotate" -s o -l output -r -F -d "Output file (.tsv/.csv/.parquet/.gz)"
complete -c joltax -n "__fish_seen_subcommand_from annotate" -l col -r -d "TaxID column name or 1-based index"
complete -c joltax -n "__fish_seen_subcommand_from annotate" -l sep -r -d "Input delimiter override"
complete -c joltax -n "__fish_seen_subcommand_from annotate" -l out-sep -r -d "Output delimiter override"
complete -c joltax -n "__fish_seen_subcommand_from annotate" -l no-header -d "Headerless 1-TaxID-per-line input"
complete -c joltax -n "__fish_seen_subcommand_from annotate" -l append -d "Append t_* columns at end"
complete -c joltax -n "__fish_seen_subcommand_from annotate" -l annotations-only -d "Emit only t_* annotation columns"
complete -c joltax -n "__fish_seen_subcommand_from annotate" -l allow-missing -d "Emit nulls for unknown TaxIDs"
complete -c joltax -n "__fish_seen_subcommand_from annotate" -l no-strict -d "Alias for --allow-missing"
complete -c joltax -n "__fish_seen_subcommand_from annotate" -s v -l verbose -d "Verbose logging"

# clade
complete -c joltax -n "__fish_seen_subcommand_from clade" -s c -l cache -r -a "(__fish_complete_directories)" -d "Binary cache directory"
complete -c joltax -n "__fish_seen_subcommand_from clade" -l tax-dir -r -a "(__fish_complete_directories)" -d "Directory with .dmp files"
complete -c joltax -n "__fish_seen_subcommand_from clade" -l rank -r -f -a "{ranks}" -d "Filter clade to taxonomic rank"
complete -c joltax -n "__fish_seen_subcommand_from clade" -l annotate -d "Emit full t_* annotation table"
complete -c joltax -n "__fish_seen_subcommand_from clade" -s o -l output -r -F -d "Output file path"
complete -c joltax -n "__fish_seen_subcommand_from clade" -l out-sep -r -d "Output delimiter override"
complete -c joltax -n "__fish_seen_subcommand_from clade" -l allow-missing -d "Empty output if TaxID absent"
complete -c joltax -n "__fish_seen_subcommand_from clade" -l no-strict -d "Alias for --allow-missing"
complete -c joltax -n "__fish_seen_subcommand_from clade" -s v -l verbose -d "Verbose logging"

# filter
complete -c joltax -n "__fish_seen_subcommand_from filter" -s c -l cache -r -a "(__fish_complete_directories)" -d "Binary cache directory"
complete -c joltax -n "__fish_seen_subcommand_from filter" -l tax-dir -r -a "(__fish_complete_directories)" -d "Directory with .dmp files"
complete -c joltax -n "__fish_seen_subcommand_from filter" -s i -l input -r -F -d "Input table or TaxID file"
complete -c joltax -n "__fish_seen_subcommand_from filter" -s o -l output -r -F -d "Output file (.tsv/.csv/.parquet/.gz)"
complete -c joltax -n "__fish_seen_subcommand_from filter" -l col -r -d "TaxID column name or 1-based index"
complete -c joltax -n "__fish_seen_subcommand_from filter" -l sep -r -d "Input delimiter override"
complete -c joltax -n "__fish_seen_subcommand_from filter" -l out-sep -r -d "Output delimiter override"
complete -c joltax -n "__fish_seen_subcommand_from filter" -l no-header -d "Headerless 1-TaxID-per-line input"
complete -c joltax -n "__fish_seen_subcommand_from filter" -l exclusive -d "Exclude ancestor TaxID itself"
complete -c joltax -n "__fish_seen_subcommand_from filter" -l invert -d "Keep rows NOT in the clade"
complete -c joltax -n "__fish_seen_subcommand_from filter" -l allow-missing -d "Treat missing TaxIDs as non-descendants"
complete -c joltax -n "__fish_seen_subcommand_from filter" -l no-strict -d "Alias for --allow-missing"
complete -c joltax -n "__fish_seen_subcommand_from filter" -s v -l verbose -d "Verbose logging"

# completion
complete -c joltax -f -n "__fish_seen_subcommand_from completion" -a "bash zsh fish" -d "Target shell"
complete -c joltax -f -n "__fish_seen_subcommand_from completion" -l install -d "Install script to standard user directory"
"""
