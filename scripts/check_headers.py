#!/usr/bin/env python
# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Enforce the copyright / SPDX header on our own sources.

Every tracked source file with a suffix of ``COMMENT_PREFIX`` must begin with a copyright line followed by the
SPDX line ``SPDX-License-Identifier: GPL-3.0-or-later`` (after an optional shebang and coding line).

The copyright line matches loosely, so ``--fix`` never rewrites it: it appends a missing SPDX line below it, or
inserts both lines. Without arguments the files come from ``git ls-files``. Exits 1 when a header is missing.
Out of scope are the vendored sources of ``THIRD_PARTY_PREFIXES`` and every Fortran file: many are third-party code
under their own licence or byte-compared fixtures.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

#: Comment prefix per checked suffix; the SPDX line and the canonical header use it.
COMMENT_PREFIX = {
    ".py": "#",
    ".pyi": "#",
    ".sh": "#",
    ".cmake": "#",
    ".yml": "#",
    ".yaml": "#",
    ".cpp": "//",
    ".h": "//",
}

# What --fix writes into a file with no copyright line at all (the canonical form).
COPYRIGHT_LINE = "Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved."
# A copyright line, loosely matched: any single year or year range, and any
# authors-org phrase, with the trailing "All rights reserved." optional -- so both the
# pre-existing DaCe-wide convention and the canonical line above are recognized.
COPYRIGHT_BODY_RE = re.compile(
    r"Copyright \d{4}(-\d{4})? ETH Zurich and the [\w.-]+ authors\.(\s+All rights reserved\.)?$"
)

#: Vendored code, which keeps the notices of its authors (see ``NOTICE``).
THIRD_PARTY_PREFIXES = ("tests/cloudsc/variants/dwarf-p-cloudsc/",)

CODING_RE = re.compile(r"^[ \t\f]*#.*?coding[:=]")


def comment_prefix(rel: str) -> str | None:
    """Comment prefix for a checked suffix, or ``None`` when the file is out of scope."""
    return COMMENT_PREFIX.get(Path(rel).suffix)


def in_scope(rel: str) -> bool:
    posix = rel.replace("\\", "/")
    return comment_prefix(posix) is not None and not posix.startswith(THIRD_PARTY_PREFIXES)


def tracked_sources() -> list[str]:
    out = subprocess.run(["git", "ls-files"], check=False, cwd=REPO_ROOT, capture_output=True, text=True)
    return [ln for ln in out.stdout.splitlines() if ln.strip()] if out.returncode == 0 else []


def prefix_len(lines: list[str]) -> int:
    """Number of leading lines (shebang, then optional coding) the header goes after."""
    idx = 0
    if idx < len(lines) and lines[idx].startswith("#!"):
        idx += 1
    if idx < len(lines) and CODING_RE.match(lines[idx]):
        idx += 1
    return idx


def copyright_line_index(lines: list[str], prefix: str) -> int | None:
    """Index of the existing copyright line (after any shebang/coding), or None."""
    idx = prefix_len(lines)
    if idx < len(lines) and lines[idx].startswith(prefix + " ") and COPYRIGHT_BODY_RE.search(lines[idx]):
        return idx
    return None


def spdx_line(prefix: str) -> str:
    return f"{prefix} SPDX-License-Identifier: GPL-3.0-or-later"


def has_header(lines: list[str], prefix: str) -> bool:
    cr_idx = copyright_line_index(lines, prefix)
    if cr_idx is None:
        return False
    return cr_idx + 1 < len(lines) and lines[cr_idx + 1] == spdx_line(prefix)


def insert_header(path: Path, prefix: str) -> bool:
    """Insert the missing piece (SPDX line, or the full header) in place. Returns True when it wrote."""
    text = path.read_text(encoding="utf-8")
    raw_lines = text.splitlines(keepends=True)
    stripped = [ln.rstrip("\r\n") for ln in raw_lines]
    if has_header(stripped, prefix):
        return False
    # Preserve the newline style already used at the insertion point.
    newline = "\r\n" if raw_lines and raw_lines[0].endswith("\r\n") else "\n"

    cr_idx = copyright_line_index(stripped, prefix)
    if cr_idx is not None:
        # Existing copyright line, no SPDX line yet -- append just the SPDX line below it.
        insert_at = cr_idx + 1
        block = [spdx_line(prefix) + newline]
    else:
        # No copyright line at all -- insert the full canonical two-line header.
        insert_at = prefix_len(stripped)
        block = [f"{prefix} {COPYRIGHT_LINE}" + newline, spdx_line(prefix) + newline]

    path.write_text("".join(raw_lines[:insert_at] + block + raw_lines[insert_at:]), encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fix", action="store_true", help="insert the header in place instead of failing")
    ap.add_argument("files", nargs="*", help="explicit files to check (default: all tracked in-scope sources)")
    args = ap.parse_args(argv)

    candidates = args.files or tracked_sources()
    targets = [rel for rel in sorted(set(candidates)) if in_scope(rel) and (REPO_ROOT / rel).is_file()]

    offenders = []
    for rel in targets:
        path = REPO_ROOT / rel
        prefix = comment_prefix(rel)
        assert prefix is not None
        if args.fix:
            if insert_header(path, prefix):
                offenders.append(rel)
        else:
            lines = [ln.rstrip("\r\n") for ln in path.read_text(encoding="utf-8").splitlines(keepends=True)]
            if not has_header(lines, prefix):
                offenders.append(rel)

    if args.fix:
        print(f"check-headers: inserted the header into {len(offenders)} of {len(targets)} in-scope file(s)")
        return 0
    if not offenders:
        print(f"check-headers: {len(targets)} in-scope file(s) OK")
        return 0
    print(f"check-headers: {len(offenders)} of {len(targets)} in-scope file(s) missing the copyright/SPDX header:\n")
    for rel in offenders:
        print(f"  {rel}")
    print("\nFix with:  python scripts/check_headers.py --fix")
    return 1


if __name__ == "__main__":
    sys.exit(main())
