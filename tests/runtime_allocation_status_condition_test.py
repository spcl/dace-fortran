# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Runtime allocation status values must lower in IF conditions.

Flang leaves allocation of derived-type pointer/allocatable components as
``_FortranA{Pointer,Allocatable}{Allocate,Deallocate}`` calls.  Their integer
result feeds ``fir.if (status == 0)``; treating that status as an opaque
expression leaks ``?`` into the interstate condition.
"""

import numpy as np
import pytest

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
    out = np.zeros(1, dtype=np.int32)
    sdfg(n=np.int32(4), out=out)
    assert out[0] == 2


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
    # ``a%values``/``b%values`` are component pointers, not SDFG arguments, so their runtime extents surface
    # as standalone ``<arr>_d0`` symbols no array argument can bind -- pass them explicitly.
    out = np.zeros(1, dtype=np.int32)
    sdfg(n=np.int32(4), out=out, a_values_d0=4, b_values_d0=4)
    assert out[0] == 2


def test_pointer_allocate_source_is_refused(tmp_path):
    """``ALLOCATE(pointer, SOURCE=...)`` is refused, not built with the copy dropped.

    flang lowers it to ``_FortranAPointerAllocateSource``; ``LowerAllocateSource`` models only the allocatable
    entry point, so the runtime call used to reach the bridge, match no model, and get dropped by the emit step --
    the allocation happened with the source's values silently missing.  The bridge now refuses every un-lowered
    ``*AllocateSource`` variant by name.
    """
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
    with pytest.raises(RuntimeError, match=r"ALLOCATE\(\.\.\., SOURCE=\.\.\.\).*_FortranAPointerAllocateSource"):
        build_sdfg(src, tmp_path, name="pointer_source_alloc", entry="pointer_source_alloc").build()


def test_allocatable_allocate_source_copies_values_with_status(tmp_path):
    """``ALLOCATE(allocatable, SOURCE=..., STAT=stat)`` copies the source's values and its status folds to 0.

    The companion of the pointer refusal: the allocatable entry point IS lowered (allocmem + assignment), so the
    copy must actually land -- asserting only the status would pass with the values dropped.
    """
    src = """
subroutine alloc_source_copy(source, out, copied)
  implicit none
  integer, intent(in) :: source(4)
  integer, intent(out) :: out(1), copied(4)
  integer, allocatable :: a(:)
  integer :: stat
  allocate(a, source=source, stat=stat)
  out(1) = 0
  if (stat == 0) out(1) = 1
  copied = a
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="alloc_source_copy", entry="alloc_source_copy").build()
    _assert_zero_status_conditions(sdfg)
    source = np.array([7, -3, 11, 5], dtype=np.int32, order="F")
    out = np.zeros(1, dtype=np.int32)
    copied = np.zeros(4, dtype=np.int32)
    sdfg(source=source, out=out, copied=copied)
    assert out[0] == 1
    np.testing.assert_array_equal(copied, source)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
