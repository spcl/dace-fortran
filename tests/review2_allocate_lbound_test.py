# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: the lower bound of an ``ALLOCATE`` was replaced by 1 when it is an expression or the ALLOCATE is in a branch."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg

EXPR = """
subroutine main(n, res)
  implicit none
  integer, intent(in) :: n
  real(8), intent(out) :: res(2)
  real(8), allocatable :: a(:)
  integer :: i
  allocate(a(-n:n))
  do i = -n, n
    a(i) = 10 * i + 1
  end do
  res(1) = a(-n)
  res(2) = a(n)
end subroutine
"""

BRANCH = """
subroutine main(n, c, res)
  implicit none
  integer, intent(in) :: n, c
  real(8), intent(out) :: res(2)
  real(8), allocatable :: a(:)
  integer :: i
  if (c > 0) then
    allocate(a(0:n))
  else
    allocate(a(0:2 * n))
  end if
  do i = 0, n
    a(i) = 10 * i + 1
  end do
  res(1) = a(0)
  res(2) = a(n)
end subroutine
"""


# Reproducer (never remove): ALLOCATE(a(-n:n)), bridge/extract_vars.cpp
def test_expression_lower_bound(tmp_path: Path):
    sdfg = build_sdfg(EXPR, tmp_path, name="main", entry="main").build()
    res = np.zeros(2)
    sdfg(n=3, res=res)
    np.testing.assert_array_equal(res, [-29.0, 31.0])


# Reproducer (never remove): ALLOCATE(a(0:n)) in both arms, bridge/extract_vars.cpp
def test_lower_bound_of_conditional_allocate(tmp_path: Path):
    sdfg = build_sdfg(BRANCH, tmp_path, name="main", entry="main").build()
    res = np.zeros(2)
    sdfg(n=3, c=1, res=res)
    np.testing.assert_array_equal(res, [1.0, 31.0])
