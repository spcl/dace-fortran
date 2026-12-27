# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: array assigns in a ``do while`` body skip the section and broadcast handling of a plain body."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg

COPY = """
subroutine main(n, a, b)
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: a(8)
  real(8), intent(inout) :: b(8)
  integer :: k
  k = 0
  do while (k < n)
    b(2:4) = a(5:7)
    k = k + 1
  end do
end subroutine
"""

FILL = """
subroutine main(n, b)
  implicit none
  integer, intent(in) :: n
  real(8), intent(inout) :: b(8)
  integer :: k
  k = 0
  do while (k < n)
    b = 2.0d0
    k = k + 1
  end do
end subroutine
"""


# Reproducer (never remove): walkSCFBeforeRegion copies the whole array, bridge/ast/dispatch.cpp
def test_section_copy_in_do_while_writes_only_the_section(tmp_path: Path):
    sdfg = build_sdfg(COPY, tmp_path, name="main", entry="main").build()
    a, b = np.arange(1.0, 9.0), np.zeros(8)
    sdfg(n=1, a=a, b=b)
    np.testing.assert_array_equal(b, [0, 5, 6, 7, 0, 0, 0, 0])


# Reproducer (never remove): walkSCFBeforeRegion has no scalar broadcast, bridge/ast/dispatch.cpp
def test_scalar_broadcast_in_do_while(tmp_path: Path):
    sdfg = build_sdfg(FILL, tmp_path, name="main", entry="main").build()
    b = np.zeros(8)
    sdfg(n=1, b=b)
    np.testing.assert_array_equal(b, np.full(8, 2.0))
