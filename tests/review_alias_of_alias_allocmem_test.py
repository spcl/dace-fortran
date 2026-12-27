# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: an ``allocate(s%w(n))`` two inlined calls below the struct kept its old allocation name."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg

SOURCE = """
module lib
  implicit none
  type t
    real(8), allocatable :: w(:)
  end type
contains
  subroutine fill(s, n)
    type(t), intent(inout) :: s
    integer, intent(in) :: n
    integer :: i
    allocate(s%w(n))
    do i = 1, n
      s%w(i) = i
    end do
  end subroutine
  subroutine forward(s, n)
    type(t), intent(inout) :: s
    integer, intent(in) :: n
    call fill(s, n)
  end subroutine
end module

subroutine main(n, total)
  use lib
  implicit none
  integer, intent(in) :: n
  real(8), intent(out) :: total(1)
  type(t) :: s
  call forward(s, n)
  total(1) = s%w(1) + s%w(n)
  deallocate(s%w)
end subroutine
"""


# Reproducer (never remove): unbound extent of an alias-of-alias ALLOCATE, passes/FlattenStructs.cpp
def test_member_allocated_two_calls_down_has_its_extent(tmp_path: Path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="main", entry="main").build()
    total = np.zeros(1)
    sdfg(n=4, total=total)
    assert total[0] == 5.0
