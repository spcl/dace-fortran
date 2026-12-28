# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: flattening a local array of records, or a local record holding one, dropped its lower bound."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg

STATIC = """
subroutine main(res)
  implicit none
  type t
    real(8) :: w(3)
  end type t
  type(t) :: a(0:2)
  integer :: i
  real(8), intent(out) :: res(1)
  do i = 0, 2
    a(i)%w(:) = 0.0d0
    a(i)%w(1) = real(i + 1, 8)
  end do
  res(1) = a(0)%w(1) * 100 + a(2)%w(1)
end subroutine
"""

ALLOC = """
subroutine main(res)
  implicit none
  type pt
    real(8) :: v
  end type pt
  type h
    type(pt), allocatable :: p(:)
  end type h
  type(h) :: s
  integer :: i
  real(8), intent(out) :: res(1)
  allocate(s%p(0:3))
  do i = 0, 3
    s%p(i)%v = i + 1
  end do
  res(1) = 10 * s%p(0)%v + s%p(3)%v
end subroutine
"""


# Reproducer (never remove): splitLocal concat shape, passes/FlattenStructs.cpp
def test_local_record_array_from_zero(tmp_path: Path):
    sdfg = build_sdfg(STATIC, tmp_path, name="main", entry="main").build()
    res = np.zeros(1)
    sdfg(res=res)
    assert res[0] == 103.0


# Reproducer (never remove): splitLocalAoRScalarMembers, passes/FlattenStructs.cpp
def test_allocatable_record_member_from_zero(tmp_path: Path):
    sdfg = build_sdfg(ALLOC, tmp_path, name="main", entry="main").build()
    res = np.zeros(1)
    sdfg(res=res)
    assert res[0] == 14.0
