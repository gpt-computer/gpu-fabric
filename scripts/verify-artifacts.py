#!/usr/bin/env python3
"""Verify a collected artifact directory against artifact-manifest.json."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path


def verify(root: Path) -> list[str]:
    manifest_path = root / "artifact-manifest.json"
    if not manifest_path.is_file():
        return [f"missing manifest: {manifest_path}"]
    import json

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"invalid manifest: {exc}"]
    errors: list[str] = []
    for entry in manifest.get("files", []):
        target = root / entry["path"]
        if not target.is_file():
            errors.append(f"missing: {entry['path']}")
            continue
        if target.stat().st_size != entry.get("size"):
            errors.append(f"size mismatch: {entry['path']}")
            continue
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if digest != entry.get("sha256"):
            errors.append(f"checksum mismatch: {entry['path']}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    if not args.root.is_dir():
        print(f"artifact directory not found: {args.root}", file=sys.stderr)
        return 1
    errors = verify(args.root)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print(f"Verified artifact directory: {args.root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
