# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: ``LBOUND`` of a local ``allocate(a(0:n))`` reads as 1 in a loop bound."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg

SOURCE = """
subroutine main(n, total)
  implicit none
  integer, intent(in) :: n
  real(8), intent(out) :: total(1)
  real(8), allocatable :: a(:)
  integer :: i
  allocate(a(0:n))
  do i = lbound(a, 1), ubound(a, 1)
    a(i) = i + 1
  end do
  total(1) = 0.0d0
  do i = 0, n
    total(1) = total(1) + a(i)
  end do
  deallocate(a)
end subroutine
"""


# Reproducer (never remove): box_dims of a single ALLOCATE in buildIndexExpr, bridge/ast/assigns.cpp
def test_loop_from_lbound_to_ubound_of_a_zero_based_allocatable(tmp_path: Path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="main", entry="main").build()
    total = np.zeros(1)
    sdfg(n=4, total=total)
    assert total[0] == 15.0
