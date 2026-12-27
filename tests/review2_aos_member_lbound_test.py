# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: the lower bound of ``allocate(a(i)%w(0:2))`` in an array of records was dropped."""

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
    allocate(a(i)%w(0:2))
    do j = 0, 2
      a(i)%w(j) = 10 * i + j
    end do
  end do
  res(1) = a(1)%w(0) + a(2)%w(2)
end subroutine
"""


# Reproducer (never remove): flattenRaggedAosMember, passes/RaggedAos.cpp
def test_member_allocated_from_zero(tmp_path: Path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="main", entry="main").build()
    res = np.zeros(1)
    sdfg(res=res)
    assert res[0] == 32.0
