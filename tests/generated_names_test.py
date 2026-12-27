# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The drift checks of the extracted ICON sources ignore a renumbering and nothing else."""

import pytest

from tests.icon._generated_names import with_names_in_order

_SOURCE = "CALL a_deconiface_38(x)\nCALL b_deconiface_39(y)\nCALL a_deconiface_38(z)\n"


def test_a_renumbering_is_equal() -> None:
    renumbered = _SOURCE.replace("_38", "_26").replace("_39", "_27")
    assert with_names_in_order(renumbered) == with_names_in_order(_SOURCE)


@pytest.mark.parametrize(
    ("old", "new"),
    [("b_deconiface_39", "b_deconiface_38"), ("a_deconiface_38(z)", "a_deconiface_40(z)"), ("(y)", "(x)")],
    ids=["two_names_merged", "one_name_split", "other_text"],
)
def test_any_other_change_differs(old: str, new: str) -> None:
    assert with_names_in_order(_SOURCE.replace(old, new)) != with_names_in_order(_SOURCE)
