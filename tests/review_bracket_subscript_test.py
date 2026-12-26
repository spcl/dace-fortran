# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The bracket scanner behind indirect-index rewriting."""

from dace_fortran.builder.access import iter_bracket_subscripts


def test_a_subscript_is_found_once_per_array_name():
    """Bug: ``a[idx[i]]`` also yielded ``dx[i]`` and ``x[i]``, so a staged ``dx[i]`` was substituted inside ``idx``."""
    assert [(s.array, s.parts) for s in iter_bracket_subscripts("a[idx[i], j] + b_1[k]")] == [
        ("a", ["idx[i]", "j"]),
        ("idx", ["i"]),
        ("b_1", ["k"]),
    ]
