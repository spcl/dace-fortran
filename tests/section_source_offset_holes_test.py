# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Holes left by the section source-offset fix (issue #26 class, follow-up).

The fix for ``tests/section_nondefault_lbound_test.py`` makes
``sourceOffset`` return ``offset_<src>_d<i>`` whenever the source declare's
shape does not PROVE lb == 1 -- except behind the ``baseIsComponent`` guard
and outside ``renderDesignateSubsetStrings``. Two paths in the same class
still bake the source lower bound as 1:

* struct-member sections (``tobj%a(2:5)`` with ``a(-3:5)``): the guard
  keeps the old ``(lo)-1:(hi)`` slab -- ``tobj_a[1:5]`` instead of
  ``tobj_a[5:9]`` -- a SILENT 4-slot-low misread. The combined TU below
  proves the slab is at fault independently of the companion: the element
  read pins the companion offset at the correct -3 while the section reads
  stay wrong. (A section-only TU additionally shows the flat companion
  itself baked at offset 1 instead of -3 -- the ``walkLevel`` static-extent
  ``"1"`` bake vs the ``lb_hint`` route -- which must also be addressed
  for the member case; fixing the slab alone leaves that TU broken.)
* bounds-remapping rebinds (``p(-1:4) => parent(0:5)`` with
  ``parent(-3:8)``): ``renderDesignateSubsetStrings`` (``extract_vars.cpp``)
  bakes ``-1`` unconditionally -- ``parent[-1:5]`` instead of
  ``parent[3:9]`` -- failing validation.

Both tests assert the CORRECT values and FAIL with the blue fix applied;
both exercise only code paths the blue diff leaves byte-identical, so they
fail identically on the unpatched base.
"""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg


def test_member_section_nondefault_bound(tmp_path: Path):
    """Section ``tobj%a(2:5)`` of member ``a(-3:5)``: slab must be
    ``tobj_a[5:9]`` (``(lo)-offset:(hi)-offset+1`` with offset -3); the
    guarded bake renders ``tobj_a[1:5]`` and reads 4 slots low."""
    src = """
module msect_mod
type :: t
  integer :: a(-3:5)
end type
contains
subroutine inner(x, out)
  implicit none
  integer, intent(in) :: x(:)
  integer, intent(out) :: out(2)
  out(1) = x(1)
  out(2) = x(4)
end subroutine inner
subroutine outer(tobj, out)
  implicit none
  type(t), intent(in) :: tobj
  integer, intent(out) :: out(2)
  call inner(tobj%a(2:5), out)
end subroutine outer
end module msect_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="outer", entry="msect_mod::outer").build()
    sdfg.validate()
    tobj_a = np.asfortranarray(np.array([10 + k for k in range(-3, 6)], dtype=np.int32))
    out = np.zeros(2, dtype=np.int32, order="F")
    sdfg(tobj_a=tobj_a, out=out)
    # x(1) = a(2) = 12, x(4) = a(5) = 15; the baked slab reads (8, 11).
    assert (int(out[0]), int(out[1])) == (12, 15), f"x(1), x(4) should be (12, 15); got {(int(out[0]), int(out[1]))}"


def test_member_section_slab_bake_isolated_from_companion(tmp_path: Path):
    """Same member section alongside a direct element read: the element read
    pins the companion offset at the correct -3 (``tobj_a[5]`` -> 12) while
    the section reads through the baked ``tobj_a[1:5]`` slab stay 4 low --
    isolating the slab bake from the companion bake."""
    src = """
module mcomb_mod
type :: t
  integer :: a(-3:5)
end type
contains
subroutine inner(x, out)
  implicit none
  integer, intent(in) :: x(:)
  integer, intent(out) :: out(2)
  out(1) = x(1)
  out(2) = x(4)
end subroutine inner
subroutine outer(tobj, out)
  implicit none
  type(t), intent(in) :: tobj
  integer, intent(out) :: out(3)
  out(3) = tobj%a(2)
  call inner(tobj%a(2:5), out(1:2))
end subroutine outer
end module mcomb_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="outer", entry="mcomb_mod::outer").build()
    sdfg.validate()
    tobj_a = np.asfortranarray(np.array([10 + k for k in range(-3, 6)], dtype=np.int32))
    out = np.zeros(3, dtype=np.int32, order="F")
    sdfg(tobj_a=tobj_a, out=out)
    actual = (int(out[0]), int(out[1]), int(out[2]))
    assert actual == (12, 15, 12), f"expected (12, 15, 12); got {actual}"


def test_bounds_remap_onto_nondefault_bound_parent(tmp_path: Path):
    """``p(-1:4) => parent(0:5)`` with ``parent(-3:8)``: the source slab must
    be ``parent[3:9]``; the unconditional ``-1`` bake renders
    ``parent[-1:5]`` and fails validation."""
    src = """
module remapsec_mod
contains
subroutine remap_sec(parent, out)
  implicit none
  integer, intent(in), target :: parent(-3:8)
  integer, intent(out) :: out
  integer, pointer :: p(:)
  p(-1:4) => parent(0:5)
  out = p(-1) + p(4)
end subroutine remap_sec
end module remapsec_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="remap_sec", entry="remapsec_mod::remap_sec").build()
    sdfg.validate()
    parent = np.asfortranarray(np.array([10 + k for k in range(-3, 9)], dtype=np.int32))
    out = np.zeros(1, dtype=np.int32, order="F")
    sdfg(parent=parent, out=out)
    # p(-1) = parent(0) = 10, p(4) = parent(5) = 15.
    assert int(out[0]) == 25, f"p(-1)+p(4) should be 10+15=25; got {int(out[0])}"


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
