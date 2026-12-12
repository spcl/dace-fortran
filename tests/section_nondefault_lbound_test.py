# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Section of a non-default-lower-bound array passed to a callee (issue #26 class).

A literal subscript only proves ``lbound <= literal``; it never fixes the
bound. The section-subset renderers bake the SOURCE lower bound as the
Fortran default 1 instead:

* ``extract_vars.cpp`` (~line 3276, in ``extractVariables``): ``sourceOffset``
  derives the source lb solely from ``declareLowerBounds`` (the MLIR
  declare's shape operand), which is empty for every deferred-shape
  allocatable/pointer. The authoritative bound the bridge recovered
  elsewhere (in-TU ``ALLOCATE`` site via ``lowerBoundsFromAllocSite``, or
  the free ``?``/``?<lit>`` dummy offset) is ignored, so the slab renders
  ``(lo)-1:(hi)`` for a source whose lb is not 1.
* ``extract_vars.cpp::renderDesignateSubsetStrings`` (line 1952, the
  bounds-remap path) bakes ``-1`` unconditionally -- same root cause, no
  offset-symbol attempt at all (unprobed: needs a bounds-remapping rebind
  on a non-1 parent).

Only sections with ``lo == 1`` (stride 1) escape: those take the trivial
section-alias splice path, where the rebase ``i + (lo - 1)`` is exact and
``build_memlet_index`` subtracts the real offset symbol.

Baking the bound also prunes the correction channel: the slab never
references ``offset_<src>_d<i>``, so the dead-argument prune drops the
free offset symbol from the signature and the caller cannot bind the true
lbound even explicitly.
"""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg


def test_section_below_one_of_alloc_source_fails_validation(tmp_path: Path):
    """Section ``arr(-2:3)`` of an in-routine ``ALLOCATE(arr(-8:5))`` array:
    the slab bakes lb=1 (``arr[-3:3]``) instead of ``arr[6:12]``."""
    src = """
module secneg_mod
contains
subroutine inner(x, out)
  implicit none
  integer, intent(in) :: x(:)
  integer, intent(out) :: out
  out = x(1) + x(6)
end subroutine inner
subroutine outer(out)
  implicit none
  integer, intent(out) :: out
  integer, allocatable :: arr(:)
  integer :: k
  allocate(arr(-8:5))
  do k = -8, 5
    arr(k) = 100 + k
  end do
  call inner(arr(-2:3), out)
  deallocate(arr)
end subroutine outer
end module secneg_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="outer", entry="secneg_mod::outer").build()
    sdfg.validate()
    out = np.zeros(1, dtype=np.int32, order="F")
    sdfg(out=out)
    # x(1) = arr(-2) = 98, x(6) = arr(3) = 103.
    assert int(out[0]) == 201, f"x(1)+x(6) should be 98+103=201; got {int(out[0])}"


def test_section_above_one_of_alloc_source_silently_misreads(tmp_path: Path):
    """Section ``arr(2:5)`` (``lo > 1``) of an ``ALLOCATE(arr(-8:5))`` source:
    the baked slab ``1:5`` is in bounds, so validation passes but every
    read lands ``1 - lbound`` = 9 slots low (got (93, 96) for (102, 105))."""
    src = """
module seclo2_mod
contains
subroutine inner(x, out)
  implicit none
  integer, intent(in) :: x(:)
  integer, intent(out) :: out(2)
  out(1) = x(1)
  out(2) = x(4)
end subroutine inner
subroutine outer(out)
  implicit none
  integer, intent(out) :: out(2)
  integer, allocatable :: arr(:)
  integer :: k
  allocate(arr(-8:5))
  do k = -8, 5
    arr(k) = 100 + k
  end do
  call inner(arr(2:5), out)
  deallocate(arr)
end subroutine outer
end module seclo2_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="outer", entry="seclo2_mod::outer").build()
    sdfg.validate()
    out = np.zeros(2, dtype=np.int32, order="F")
    sdfg(out=out)
    # x(1) = arr(2) = 102, x(4) = arr(5) = 105.
    assert (int(out[0]), int(out[1])) == (102, 105), (
        f"x(1), x(4) should be (102, 105); got {(int(out[0]), int(out[1]))}"
    )


def test_section_of_deferred_dummy_source_drops_free_offset(tmp_path: Path):
    """Section ``arr(-2:0)`` of a deferred-shape dummy source: the slab must
    be ``(lo)-offset_arr_d0:(hi)-offset_arr_d0+1``. The baked ``arr[-3:0]``
    fails validation AND the unreferenced ``offset_arr_d0`` is pruned from
    the signature, so the caller cannot bind the true lbound."""
    src = """
module secdumlit_mod
contains
subroutine inner(x, out)
  implicit none
  integer, intent(in) :: x(:)
  integer, intent(out) :: out(2)
  out(1) = x(1)
  out(2) = x(3)
end subroutine inner
subroutine outer(arr, out)
  implicit none
  integer, allocatable, intent(in) :: arr(:)
  integer, intent(out) :: out(2)
  call inner(arr(-2:0), out)
end subroutine outer
end module secdumlit_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="outer", entry="secdumlit_mod::outer").build()
    sdfg.validate()
    # Buffer covers exactly arr(-2:0); the free offset defaults to the
    # deepest literal -2, so omitting it must still read correctly.
    arr = np.asfortranarray(np.array([100 + k for k in range(-2, 1)], dtype=np.int32))
    out = np.zeros(2, dtype=np.int32, order="F")
    sdfg(arr=arr, out=out)
    # x(1) = arr(-2) = 98, x(3) = arr(0) = 100.
    assert (int(out[0]), int(out[1])) == (98, 100), f"x(1), x(3) should be (98, 100); got {(int(out[0]), int(out[1]))}"


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
