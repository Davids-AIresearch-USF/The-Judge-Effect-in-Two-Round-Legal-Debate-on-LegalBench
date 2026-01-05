#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


BEGIN_MARKER = "% ---- begin: paste in paper_assets/out/results_table.tex here (do not use \\input) ----"
END_MARKER = "% ---- end table snippet ----"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sync the auto-generated results_table.tex into paper.tex (no \\input).")
    p.add_argument("--paper-tex", type=Path, default=Path("paper/paper.tex"))
    p.add_argument("--table-tex", type=Path, default=Path("paper_assets/out/results_table.tex"))
    p.add_argument("--in-place", action="store_true", help="Write changes back to --paper-tex (default).")
    p.add_argument("--stdout", action="store_true", help="Print the updated paper.tex to stdout instead of writing.")
    return p.parse_args()


def _load(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _sync(paper: str, table: str) -> str:
    if BEGIN_MARKER not in paper or END_MARKER not in paper:
        raise ValueError(f"Markers not found in paper tex: {BEGIN_MARKER!r} / {END_MARKER!r}")

    before, rest = paper.split(BEGIN_MARKER, 1)
    middle, after = rest.split(END_MARKER, 1)

    # Keep the marker lines themselves, replace only the interior block.
    # Normalize to have exactly one trailing newline after the table snippet.
    table_block = table.rstrip() + "\n"
    return before + BEGIN_MARKER + "\n" + table_block + END_MARKER + after


def main() -> int:
    args = _parse_args()

    paper_path: Path = args.paper_tex
    table_path: Path = args.table_tex

    if not paper_path.exists():
        raise SystemExit(f"Error: missing --paper-tex: {paper_path}")
    if not table_path.exists():
        raise SystemExit(f"Error: missing --table-tex: {table_path}")

    updated = _sync(_load(paper_path), _load(table_path))

    if args.stdout:
        print(updated, end="")
        return 0

    paper_path.write_text(updated, encoding="utf-8")
    print(f"[ok] updated {paper_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

