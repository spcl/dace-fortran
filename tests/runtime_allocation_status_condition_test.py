# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Runtime allocation status values must lower in IF conditions.

Flang leaves allocation of derived-type pointer/allocatable components as
``_FortranA{Pointer,Allocatable}{Allocate,Deallocate}`` calls.  Their integer
result feeds ``fir.if (status == 0)``; treating that status as an opaque
expression leaks ``?`` into the interstate condition.
"""

from tests._util import build_sdfg


def _assert_zero_status_conditions(sdfg):
    sdfg.validate()
    conditions = [edge.data.condition.as_string for edge in sdfg.all_interstate_edges(recursive=True)]
    assert all("?" not in condition for condition in conditions), conditions
    # The lowered status value is the constant 0; ``0 == 0`` folds to the
    # constant-true ``1``. Either spelling proves the boundary was crossed.
    assert any("0 == 0" in condition or condition.strip() == "1" for condition in conditions), conditions


def test_multi_allocation_status_condition(tmp_path):
    src = """
subroutine multi_alloc(n, out)
  implicit none
  integer, allocatable :: a(:), b(:)
  integer, intent(in) :: n
  integer, intent(out) :: out(1)
  integer :: stat
  allocate(a(n), b(n), stat=stat)
  out(1) = 0
  if (stat == 0) out(1) = 1
  deallocate(a, b, stat=stat)
  if (stat == 0) out(1) = out(1) + 1
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="multi_alloc", entry="multi_alloc").build()
    _assert_zero_status_conditions(sdfg)


def test_multi_pointer_allocation_status_condition(tmp_path):
    src = """
subroutine multi_pointer_alloc(n, out)
  implicit none
  type :: buffer
    integer, pointer :: values(:)
  end type
  type(buffer) :: a, b
  integer, intent(in) :: n
  integer, intent(out) :: out(1)
  integer :: stat
  allocate(a%values(n), b%values(n), stat=stat)
  out(1) = 0
  if (stat == 0) out(1) = 1
  deallocate(a%values, b%values, stat=stat)
  if (stat == 0) out(1) = out(1) + 1
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="multi_pointer_alloc", entry="multi_pointer_alloc").build()
    _assert_zero_status_conditions(sdfg)


def test_pointer_allocate_source_status_condition(tmp_path):
    src = """
subroutine pointer_source_alloc(source, out)
  implicit none
  type :: buffer
    integer, pointer :: values(:)
  end type
  type(buffer) :: a
  integer, intent(in) :: source(3)
  integer, intent(out) :: out(1)
  integer :: stat
  allocate(a%values, source=source, stat=stat)
  out(1) = 0
  if (stat == 0) out(1) = 1
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="pointer_source_alloc", entry="pointer_source_alloc").build()
    _assert_zero_status_conditions(sdfg)
