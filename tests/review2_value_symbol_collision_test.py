# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: the value symbols of ``m(k+1)`` and ``m(k-1)`` got one name, so both arrays took the first extent."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg

SOURCE = """
subroutine main(k, m, res)
  implicit none
  integer, intent(in) :: k, m(3)
  real(8), intent(out) :: res(1)
  real(8) :: a(m(k + 1)), b(m(k - 1))
  integer :: i
  do i = 1, size(a)
    a(i) = i
  end do
  do i = 1, size(b)
    b(i) = 100 * i
  end do
  res(1) = sum(a) + sum(b)
end subroutine
"""


# Reproducer (never remove): valueSymbolName, bridge/extract_vars.cpp
def test_extents_from_two_elements_stay_apart(tmp_path: Path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="main", entry="main").build()
    res = np.zeros(1)
    m = np.array([2, 4, 5], dtype=np.int32)
    sdfg(k=2, m=m, res=res)
    assert res[0] == 315.0
