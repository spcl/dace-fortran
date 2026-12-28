# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: every access through ``h%f(1)%p`` took one of its rebinds, whatever ran last."""

from pathlib import Path

import pytest

from tests._util import build_sdfg

TWICE = """
module lib
  implicit none
  type rec
    real(8), pointer :: p(:) => null()
  end type
  type holder
    type(rec), allocatable :: f(:)
  end type
end module

subroutine main(res)
  use lib
  implicit none
  type(holder) :: h
  real(8), target :: a(4), b(4)
  real(8), intent(out) :: res(2)
  integer :: i
  do i = 1, 4
    a(i) = i
    b(i) = 100 * i
  end do
  allocate(h%f(1))
  h%f(1)%p => a
  res(1) = h%f(1)%p(2)
  h%f(1)%p => b
  res(2) = h%f(1)%p(2)
end subroutine
"""

BRANCH = """
module lib
  implicit none
  type rec
    real(8), pointer :: p(:) => null()
  end type
  type holder
    type(rec), allocatable :: f(:)
  end type
end module

subroutine main(c, res)
  use lib
  implicit none
  type(holder) :: h
  real(8), target :: a(4), b(4)
  integer, intent(in) :: c
  real(8), intent(out) :: res(2)
  integer :: i
  do i = 1, 4
    a(i) = i
    b(i) = 100 * i
  end do
  allocate(h%f(1))
  if (c > 0) then
    h%f(1)%p => a
  else
    h%f(1)%p => b
  end if
  res(1) = h%f(1)%p(2)
  res(2) = h%f(1)%p(3)
end subroutine
"""


# Reproducer (never remove): checkRebinds, passes/LiftAllocArrayOfRecords.cpp
def test_second_rebind_is_refused(tmp_path: Path):
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(TWICE, tmp_path, name="main", entry="main").build()


# Reproducer (never remove): checkRebinds, passes/LiftAllocArrayOfRecords.cpp
def test_rebind_in_a_branch_is_refused(tmp_path: Path):
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(BRANCH, tmp_path, name="main", entry="main").build()
