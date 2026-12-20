"""Module execution entry point enabling ``python -m joltax``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
