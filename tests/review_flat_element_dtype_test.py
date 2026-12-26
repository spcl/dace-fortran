# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: ``hlfir-flatten-structs`` recorded float64 for a companion element type that has no SDFG dtype."""

from pathlib import Path

import pytest

from tests._util import build_sdfg

SOURCE = """
subroutine kern(s, x)
  implicit none
  type t_in
    integer, allocatable :: v(:)
  end type
  type t_out
    type(t_in) :: c(2)
  end type
  type(t_out), intent(inout) :: s
  integer, intent(out) :: x
  x = s%c(1)%v(1)
end subroutine
"""


# Reproducer (never remove): silent float64 dtype fallback, passes/FlattenStructs.cpp
def test_allocatable_member_below_a_record_array_is_rejected_by_type(tmp_path: Path, capfd):
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(SOURCE, tmp_path, name="kern", entry="kern").build()
    assert "no SDFG dtype for element type" in capfd.readouterr().err
