# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare two extracted sources up to the running numbers in the names the inliner generates."""

import re

_NUMBERED = re.compile(r"_(deconiface|deconproc)_(\d+)\b")


def with_names_in_order(text: str) -> str:
    """``text`` with the number of each generated name replaced by its rank of first appearance. Two texts are then equal
    exactly when one is the other with its generated names renumbered one to one."""
    ranks: dict[str, int] = {}
    return _NUMBERED.sub(lambda m: f"_{m[1]}_{ranks.setdefault(m[0], len(ranks))}", text)
