# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: a whole use of ``a(i)%w`` read the whole padded companion and dropped the element index."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg

SOURCE = """
subroutine main(res)
  implicit none
  type t
    real(8), allocatable :: w(:)
  end type t
  type(t) :: a(2)
  integer :: i, j
  real(8), intent(out) :: res(1)
  do i = 1, 2
    allocate(a(i)%w(3))
    do j = 1, 3
      a(i)%w(j) = 10 * i + j
    end do
  end do
  res(1) = sum(a(1)%w) + sum(a(2)%w)
end subroutine
"""


# Reproducer (never remove): rewriteDesignate concat branch, passes/FlattenStructs.cpp
def test_sum_of_one_elements_member(tmp_path: Path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="main", entry="main").build()
    res = np.zeros(1)
    sdfg(res=res)
    assert res[0] == 102.0
