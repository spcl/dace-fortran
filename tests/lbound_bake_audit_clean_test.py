# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""RED-team audit pins for the issue-#26 class (literal-derived bounds baked
into the SDFG). Every test below asserts the CORRECT runtime value and
PASSES on the audited commit: they document probed sites that turned out
clean, so the coverage of the audit is visible and regressions surface.

Clean sites and why they are exact (not baked):

* in-routine ``ALLOCATE`` with non-default bounds: ``lowerBoundsFromAllocSite``
  recovers the authoritative shape-shift bound (``extract_vars.cpp``);
* ``IF``-condition element reads: staged through real memlets;
* flattened struct members with non-1 bounds: the ``hlfir-flatten-structs``
  ``lb_hint`` is authoritative (``resolveLowerBounds`` consults it first);
* re-``ALLOCATE`` buffers (``a_alloc1``): per-site ``lowerBoundsFromAllocSite``
  recovery;
* explicit-``lb`` assumed-shape dummies (``arr(0:)``): ``fir.shift`` lbs are
  authoritative;
* ``p(0:5) => arr``: ``hlfir_bridge.pointer_view_lb`` is authoritative;
* zero literal on a deferred dummy (``arr(0)``): ``?<lit>`` free offset with
  the literal as default (the #26 fix), not a bake.
"""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg


def test_condition_read_on_alloc_sourced_bound(tmp_path: Path):
    """``IF (arr(-6) == 94)`` after in-routine ``ALLOCATE(arr(-8:5))`` reads
    the right element (would take the ``else`` branch on a baked ``- 1``)."""
    src = """
module cond_lb2_mod
contains
subroutine cond_lb2(out)
  implicit none
  integer, intent(out) :: out
  integer, allocatable :: arr(:)
  integer :: k
  allocate(arr(-8:5))
  do k = -8, 5
    arr(k) = 100 + k
  end do
  if (arr(-6) == 94) then
    out = arr(3)
  else
    out = -1
  end if
  deallocate(arr)
end subroutine cond_lb2
end module cond_lb2_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="cond_lb2", entry="cond_lb2_mod::cond_lb2").build()
    sdfg.validate()
    out = np.zeros(1, dtype=np.int32, order="F")
    sdfg(out=out)
    assert int(out[0]) == 103, f"expected arr(3)=103; got {int(out[0])}"


def test_struct_member_explicit_zero_bound(tmp_path: Path):
    """Derived-type member ``integer :: a(0:5)``: ``x%a(0)`` reads the first
    element (a baked lb=1 would lower it to ``[-1]``)."""
    src = """
module memb0_mod
type :: t
  integer :: a(0:5)
end type
contains
subroutine read_memb(x, i, out)
  implicit none
  type(t), intent(in) :: x
  integer, intent(in) :: i
  integer, intent(out) :: out
  out = x%a(i)
end subroutine read_memb
end module memb0_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="read_memb", entry="memb0_mod::read_memb").build()
    sdfg.validate()
    x_a = np.asfortranarray(np.array([10, 20, 30, 40, 50, 60], dtype=np.int32))
    out = np.zeros(1, dtype=np.int32, order="F")
    sdfg(x_a=x_a, i=np.int32(0), out=out)
    assert int(out[0]) == 10, f"x%a(0) should be 10; got {int(out[0])}"


def test_reallocated_buffer_keeps_each_alloc_bound(tmp_path: Path):
    """``ALLOCATE(a(0:3))`` then ``ALLOCATE(a(-4:-1))``: each buffer keeps its
    own authoritative bound (the ``a_alloc1`` companion is not stuck at 1)."""
    src = """
module realloc_lb_mod
contains
subroutine realloc_lb(out)
  implicit none
  integer, intent(out) :: out(2)
  integer, allocatable :: a(:)
  allocate(a(0:3))
  a(0) = 11
  a(3) = 13
  out(1) = a(0)
  deallocate(a)
  allocate(a(-4:-1))
  a(-4) = 22
  a(-1) = 29
  out(2) = a(-4) + a(-1)
end subroutine realloc_lb
end module realloc_lb_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="realloc_lb", entry="realloc_lb_mod::realloc_lb").build()
    sdfg.validate()
    out = np.zeros(2, dtype=np.int32, order="F")
    sdfg(out=out)
    assert (int(out[0]), int(out[1])) == (11, 51), f"expected (11, 51); got {(int(out[0]), int(out[1]))}"


def test_bounds_remap_zero_lower_bound(tmp_path: Path):
    """``p(0:5) => arr``: ``p(0)``/``p(5)`` read ``arr(1)``/``arr(6)``."""
    src = """
module ptrmap_mod
contains
subroutine ptrmap(arr, out)
  implicit none
  integer, intent(in), target :: arr(6)
  integer, intent(out) :: out
  integer, pointer :: p(:)
  p(0:5) => arr
  out = p(0) + p(5)
end subroutine ptrmap
end module ptrmap_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="ptrmap", entry="ptrmap_mod::ptrmap").build()
    sdfg.validate()
    arr = np.asfortranarray(np.array([1, 2, 3, 4, 5, 6], dtype=np.int32))
    out = np.zeros(1, dtype=np.int32, order="F")
    sdfg(arr=arr, out=out)
    assert int(out[0]) == 7, f"p(0)+p(5) should be 1+6=7; got {int(out[0])}"


def test_mixed_bound_2d_alloc_source(tmp_path: Path):
    """In-routine ``ALLOCATE(a(-2:3, 0:4))``: literal and symbolic reads on
    both a negative-lb and a zero-lb dim."""
    src = """
module mdalloc_mod
contains
subroutine mdalloc(i, j, out)
  implicit none
  integer, intent(in) :: i, j
  integer, intent(out) :: out(2)
  integer, allocatable :: a(:, :)
  integer :: r, c
  allocate(a(-2:3, 0:4))
  do c = 0, 4
    do r = -2, 3
      a(r, c) = 100 + 10 * r + c
    end do
  end do
  out(1) = a(-1, 0)
  out(2) = a(i, j)
  deallocate(a)
end subroutine mdalloc
end module mdalloc_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="mdalloc", entry="mdalloc_mod::mdalloc").build()
    sdfg.validate()
    out = np.zeros(2, dtype=np.int32, order="F")
    sdfg(i=np.int32(2), j=np.int32(3), out=out)
    assert (int(out[0]), int(out[1])) == (90, 123), f"expected (90, 123); got {(int(out[0]), int(out[1]))}"


def test_assumed_shape_explicit_zero_bound(tmp_path: Path):
    """Assumed-shape ``arr(0:)``: the ``fir.shift`` lb is authoritative."""
    src = """
module asz_mod
contains
subroutine asz(arr, i, out)
  implicit none
  integer, intent(in) :: arr(0:)
  integer, intent(in) :: i
  integer, intent(out) :: out(2)
  out(1) = arr(0)
  out(2) = arr(i)
end subroutine asz
end module asz_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="asz", entry="asz_mod::asz").build()
    sdfg.validate()
    arr = np.asfortranarray(np.array([10, 20, 30, 40], dtype=np.int32))
    out = np.zeros(2, dtype=np.int32, order="F")
    sdfg(arr=arr, i=np.int32(3), out=out)
    assert (int(out[0]), int(out[1])) == (10, 40), f"expected (10, 40); got {(int(out[0]), int(out[1]))}"


def test_zero_literal_keeps_dummy_offset_free(tmp_path: Path):
    """``arr(0)`` on a deferred-shape dummy proves only ``lbound <= 0``:
    the offset stays free with default 0 (``?0``)."""
    src = """
module zerolit_mod
contains
subroutine zerolit(arr, i, out)
  implicit none
  integer, allocatable, intent(in) :: arr(:)
  integer, intent(in) :: i
  integer, intent(out) :: out(2)
  out(1) = arr(0)
  out(2) = arr(i)
end subroutine zerolit
end module zerolit_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="zerolit", entry="zerolit_mod::zerolit").build()
    sdfg.validate()
    assert "offset_arr_d0" in sdfg.arglist()
    assert sdfg.fortran_offset_defaults.get("offset_arr_d0") == 0
    arr = np.asfortranarray(np.array([50, 60, 70, 80], dtype=np.int32))
    out = np.zeros(2, dtype=np.int32, order="F")
    sdfg(arr=arr, i=np.int32(2), out=out)
    assert (int(out[0]), int(out[1])) == (50, 70), f"expected (50, 70); got {(int(out[0]), int(out[1]))}"


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
