# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: default initialisation of array components, and of every component of a record array, was lost."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg

ARRAY_COMPONENT = """
subroutine main(res)
  implicit none
  type t
    real(8) :: w(3) = 5.0d0
    real(8) :: x = 2.0d0
  end type t
  type(t) :: s
  real(8), intent(out) :: res(1)
  res(1) = s%w(2) * 10 + s%x
end subroutine
"""

RECORD_ARRAY = """
subroutine main(res)
  implicit none
  type t
    real(8) :: x = 2.0d0
  end type t
  type(t) :: a(3)
  real(8), intent(out) :: res(1)
  res(1) = a(2)%x
end subroutine
"""

ALLOCATED_MEMBER = """
subroutine main(res)
  implicit none
  type pt
    real(8) :: v = 2.0d0
  end type pt
  type h
    type(pt), allocatable :: p(:)
  end type h
  type(h) :: s
  real(8), intent(out) :: res(1)
  allocate(s%p(3))
  res(1) = s%p(2)%v
end subroutine
"""

INTENT_OUT = """
subroutine main(res)
  implicit none
  type t
    real(8) :: x = 2.0d0
  end type t
  type(t) :: s
  real(8), intent(out) :: res(1)
  s%x = 7.0d0
  call reset(s)
  res(1) = s%x
contains
  subroutine reset(a)
    type(t), intent(out) :: a
  end subroutine
end subroutine
"""


# Reproducer (never remove): seedLeafDefaults skips arrays, passes/FlattenStructs.cpp
def test_array_component_default(tmp_path: Path):
    sdfg = build_sdfg(ARRAY_COMPONENT, tmp_path, name="main", entry="main").build()
    res = np.zeros(1)
    sdfg(res=res)
    assert res[0] == 52.0


# Reproducer (never remove): no seed for an array of records, passes/FlattenStructs.cpp
def test_record_array_default(tmp_path: Path):
    sdfg = build_sdfg(RECORD_ARRAY, tmp_path, name="main", entry="main").build()
    res = np.zeros(1)
    sdfg(res=res)
    assert res[0] == 2.0


# Reproducer (never remove): splitLocalAoRScalarMembers, passes/FlattenStructs.cpp
def test_allocated_record_array_default(tmp_path: Path):
    sdfg = build_sdfg(ALLOCATED_MEMBER, tmp_path, name="main", entry="main").build()
    res = np.zeros(1)
    sdfg(res=res)
    assert res[0] == 2.0


# Reproducer (never remove): initialisationsOf, passes/FlattenStructs.cpp
def test_intent_out_applies_the_default_again(tmp_path: Path):
    sdfg = build_sdfg(INTENT_OUT, tmp_path, name="main", entry="main").build()
    res = np.zeros(1)
    sdfg(res=res)
    assert res[0] == 2.0
