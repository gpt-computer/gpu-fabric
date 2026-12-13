#!/usr/bin/env python3
"""Validate committed notebooks without executing them."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat


def validate(paths: list[Path]) -> list[str]:
    errors: list[str] = []
    for path in paths:
        try:
            notebook = nbformat.read(path, as_version=4)
            nbformat.validate(notebook)
        except Exception as exc:  # noqa: BLE001 - report every notebook
            errors.append(f"{path}: {exc}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, default=[Path("notebooks")])
    args = parser.parse_args(argv)
    paths = list(args.paths)
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(path.glob("*.ipynb")))
        elif path.is_file():
            files.append(path)
    if not files:
        print("No notebooks found.", file=sys.stderr)
        return 1
    errors = validate(files)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print(f"Validated {len(files)} notebook(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
