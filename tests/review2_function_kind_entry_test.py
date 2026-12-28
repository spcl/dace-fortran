# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: a function declared ``real(kind=8) function f`` was not found as an entry."""

import pytest

from dace_fortran.entry_names import resolve_entry_name


# Reproducer (never remove): ``=`` in the result type, entry_names._PROC_RE
@pytest.mark.parametrize("prefix", ["real(kind=8)", "integer(kind=4)", "character(len=4)", "pure real(kind=8)"])
def test_function_with_keyword_in_its_result_type_is_an_entry(prefix: str):
    source = f"module m\ncontains\n  {prefix} function f(x)\n  end function f\nend module m\n"
    assert str(resolve_entry_name([source], "m::f")) == "m::f"
