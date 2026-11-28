"""Backwards-compatible CLI wrapper around the ``financial_analyst`` package."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from financial_analyst.cli import main as analyst_main

_SUBCOMMANDS = frozenset({"ask", "audit", "serve", "-h", "--help"})


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``financial_analyst`` CLI, defaulting bare invocations to a demo portfolio audit."""
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if not raw_args:
        return analyst_main(["audit"])
    if raw_args[0] in _SUBCOMMANDS:
        return analyst_main(raw_args)
    return analyst_main(["ask", *raw_args])


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main"]
