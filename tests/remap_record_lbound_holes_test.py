# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Holes left by blue round 2 (issue #26 class, follow-up).

* Rank-changing bounds-remap with non-default bounds: ``p2(-1:0, 0:1) =>
  big2(2:5)`` with ``big2(-3:8)``. The P3 section path derives a 1-entry
  view shape from the 1-D source subset while the pointer is used 2-D, so
  the registration loop mints only ``offset_p2_d0`` and the 2-D memlets
  dangle on the never-registered ``offset_p2_d1`` (``unresolved free
  symbol``). The all-lb-1 sibling (``p2(1:2,1:2) => big2(2:5)``) works
  because ``MarkBoundsRemapViews`` takes the multi-D view path -- its
  ``allLbOne`` gate refuses exactly the non-1 case, and the fallback does
  not cover rank change. Same-rank 2-D rebinds with non-1 lbs work
  (``q(0:11, 0:1) => big(:, 2:3)`` gives 2055), isolating rank change +
  non-1 lb as the trigger.
* Array-of-structs with a non-default RECORD bound: ``arr(-2:1)``. The
  flat companion bakes the record lb as 1 (``walkLevel`` recDims
  ``lower_bounds.emplace_back("1")``) although the record declare proves
  -2, so ``arr(0)%x`` reads ``arr_x[-1]`` (garbage) instead of
  ``arr_x[2]``; member sections (``arr(-1:0)%x``) lower to identity
  splices ``arr_x[0], arr_x[1]`` (4.0) instead of the lb-corrected
  ``arr_x[1], arr_x[2]`` (6.0).

All three tests assert CORRECT values and FAIL with blue round 2 applied;
each exercises only code paths that round leaves untouched (P3 viewShape
derivation, the descriptor offset loop, ``walkLevel`` recDims), so they
fail identically on the unpatched base.
"""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg


def test_rankchanging_remap_nondefault_bounds(tmp_path: Path):
    """``p2(-1:0, 0:1) => big2(2:5)`` with ``big2(-3:8)``: the 2-D memlets
    reference an ``offset_p2_d1`` that the 1-D-derived view never
    registers."""
    src = """
module remap2d_mod
contains
subroutine remap2d(big2, out)
  implicit none
  integer, intent(in), target :: big2(-3:8)
  integer, intent(out) :: out
  integer, pointer :: p2(:, :)
  p2(-1:0, 0:1) => big2(2:5)
  out = p2(-1, 0) + p2(0, 1)
end subroutine remap2d
end module remap2d_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="remap2d", entry="remap2d_mod::remap2d").build()
    sdfg.validate()
    big2 = np.asfortranarray(np.array([10 + k for k in range(-3, 9)], dtype=np.int32))
    out = np.zeros(1, dtype=np.int32, order="F")
    sdfg(big2=big2, out=out)
    # p2(-1,0) = big2(2) = 12, p2(0,1) = big2(5) = 15.
    assert int(out[0]) == 27, f"p2(-1,0)+p2(0,1) should be 12+15=27; got {int(out[0])}"


def test_aos_record_nondefault_bound_element(tmp_path: Path):
    """``arr(0)%x`` with ``arr(-2:1)``: record 0 is buffer[2] (3.5), but the
    companion's baked record lb 1 reads buffer[-1] (garbage)."""
    src = """
module aosrec_mod
type :: t
  real(kind=8) :: x
end type
contains
subroutine driver(arr, i, out)
  implicit none
  type(t), intent(in) :: arr(-2:1)
  integer, intent(in) :: i
  real(kind=8), intent(out) :: out
  out = arr(i) % x
end subroutine driver
end module aosrec_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="driver", entry="aosrec_mod::driver").build()
    sdfg.validate()
    arr_x = np.asfortranarray(np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float64))
    out = np.zeros(1, dtype=np.float64, order="F")
    sdfg(arr_x=arr_x, i=np.int32(0), out=out)
    assert float(out[0]) == 3.5, f"arr(0)%x should be 3.5; got {float(out[0])}"


def test_aos_record_nondefault_bound_section(tmp_path: Path):
    """``arr(-1:0)%x`` with ``arr(-2:1)``: elements are buffer[1]+buffer[2]
    (2.5+3.5 = 6.0), but the lb-1-assuming splice reads buffer[0]+buffer[1]
    (4.0)."""
    src = """
module aossec2_mod
type :: t
  real(kind=8) :: x
end type
contains
subroutine inner(v, out)
  implicit none
  real(kind=8), intent(in) :: v(:)
  real(kind=8), intent(out) :: out
  out = v(1) + v(2)
end subroutine inner
subroutine driver(arr, out)
  implicit none
  type(t), intent(in) :: arr(-2:1)
  real(kind=8), intent(out) :: out
  call inner(arr(-1:0) % x, out)
end subroutine driver
end module aossec2_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="driver", entry="aossec2_mod::driver").build()
    sdfg.validate()
    arr_x = np.asfortranarray(np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float64))
    out = np.zeros(1, dtype=np.float64, order="F")
    sdfg(arr_x=arr_x, out=out)
    assert float(out[0]) == 6.0, f"arr(-1:0)%x should sum to 6.0; got {float(out[0])}"


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
