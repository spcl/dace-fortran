# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Runtime allocation status values must lower in IF conditions.

Flang leaves allocation of derived-type pointer/allocatable components as
``_FortranA{Pointer,Allocatable}{Allocate,Deallocate}`` calls.  Their integer
result feeds ``fir.if (status == 0)``; treating that status as an opaque
expression leaks ``?`` into the interstate condition.
"""

from tests._util import build_sdfg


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
    sdfg.validate()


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
    sdfg.validate()
