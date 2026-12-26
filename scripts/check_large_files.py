#!/usr/bin/env python
# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pre-commit guard: reject a commit that stages an oversized file.

Checks the files given as arguments, else the staged set. Exits 1 when one exceeds ``--max-kb`` KiB (default 500).
"""

import argparse
import subprocess
import sys
from pathlib import Path

DEFAULT_MAX_KB = 500
BYTES_PER_KB = 1024


def staged_files() -> list[str]:
    """Return the repo's currently-staged file paths (added / copied / modified)."""
    out = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"], check=True, capture_output=True, text=True
    )
    return [ln for ln in out.stdout.splitlines() if ln.strip()]


def oversized(paths: list[str], max_bytes: int):
    """Yield ``(path, size_bytes)`` for each existing regular file over ``max_bytes``."""
    for rel in paths:
        path = Path(rel)
        if not path.is_file():  # deletions / submodules / gone paths
            continue
        size = path.stat().st_size
        if size > max_bytes:
            yield rel, size


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-kb", type=int, default=DEFAULT_MAX_KB, help="size limit in KiB (default: 500)")
    ap.add_argument("files", nargs="*", help="files to check (default: the staged set)")
    args = ap.parse_args(argv)

    candidates = args.files or staged_files()
    max_bytes = args.max_kb * BYTES_PER_KB
    offenders = sorted(oversized(candidates, max_bytes))

    if not offenders:
        return 0

    print(f"error: {len(offenders)} staged file(s) exceed the {args.max_kb} KiB limit:\n", file=sys.stderr)
    for rel, size in offenders:
        print(f"  {rel}  ({size / BYTES_PER_KB:.0f} KiB)", file=sys.stderr)
    print("\nKeep large artifacts out of git (see .gitignore), or raise --max-kb deliberately.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
