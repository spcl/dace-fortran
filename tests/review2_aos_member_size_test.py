# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: ``size(a(i)%w)`` returned the padded extent of the longest element."""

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
  integer :: i
  integer, intent(out) :: res(2)
  allocate(a(1)%w(2))
  allocate(a(2)%w(5))
  do i = 1, 2
    a(i)%w = 1.0d0
    res(i) = size(a(i)%w)
  end do
end subroutine
"""


# Reproducer (never remove): collapseAosAllocReads, passes/FlattenStructs.cpp
def test_size_is_per_element(tmp_path: Path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="main", entry="main").build()
    res = np.zeros(2, dtype=np.int32)
    sdfg(res=res)
    np.testing.assert_array_equal(res, [2, 5])
