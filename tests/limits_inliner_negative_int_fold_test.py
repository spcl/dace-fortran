# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: the inliner failed to fold ``INT`` of a negative constant."""

from pathlib import Path

from dace_fortran.fparser_inliner import inline_to_single_tu

LIB = """
module m
  implicit none
contains
  subroutine kern(y)
    integer, intent(out) :: y
    y = int(-2.5)
  end subroutine kern
end module m
"""


# Reproducer (never remove): ``-2_4`` was built as an unsigned literal and raised, analysis.py
def test_int_of_a_negative_constant_is_folded(tmp_path: Path):
    tu = inline_to_single_tu({"m.f90": LIB}, "m::kern", out_dir=tmp_path)
    assert "y = (- 2)\n" in tu.read_text()
