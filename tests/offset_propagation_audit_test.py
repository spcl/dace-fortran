# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Audit probes for offset-propagation corners not yet covered.

Each test targets a Fortran shape the bridge's lower-bound inference *could*
mis-handle: a PASS pins coverage, an XFAIL documents a real gap.

Covered surface (extract_vars.cpp): traceConstInt (arith.constant/fir.convert/
arith.select(false=0) only, no subi/addi/muli folding); traceConstIntThroughLoad
(hlfir.associate/declare, fir.convert, fir.load<-fir.store/hlfir.assign,
recursively); lowerBoundsFromAllocSite (local ALLOCATE shape_shift);
dummy-arg deferred-shape free-symbol fallback.
"""

from pathlib import Path

import numpy as np

from dace_fortran.builder.auto_dim_symbols import AutoDimSDFG
from tests._util import build_sdfg


def _build(src: str, tmp_path: Path, entry: str):
    """Compile ``src`` to a built SDFG."""
    d = tmp_path / "sdfg"
    d.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, d, name=entry.rsplit("P", 1)[-1], entry=entry).build()
    sdfg.validate()
    return sdfg


def sym_free_with_default(sdfg: AutoDimSDFG, sym: str) -> int | None:
    """The default of offset ``sym`` when it is a call argument (not baked into the SDFG), else ``None``."""
    return sdfg.fortran_offset_defaults.get(sym) if sym in sdfg.arglist() else None


def test_two_level_inlined_callee_literal(tmp_path: Path):
    """Literal flows through two nested inlined subroutines before the indexed
    access -- exercises traceConstIntThroughLoad recursion across multiple hops."""
    src = """
module mo_two
  implicit none
  contains
  subroutine innermost(arr, k, out)
    integer, allocatable, intent(in) :: arr(:)
    integer, intent(in) :: k
    integer, intent(out) :: out
    integer :: kk
    kk = k
    out = arr(kk)
  end subroutine innermost
  subroutine middle(arr, k, out)
    integer, allocatable, intent(in) :: arr(:)
    integer, intent(in) :: k
    integer, intent(out) :: out
    call innermost(arr, k, out)
  end subroutine middle
end module mo_two

subroutine two_outer(arr, out)
  use mo_two, only: middle
  implicit none
  integer, allocatable, intent(in) :: arr(:)
  integer, intent(out) :: out
  call middle(arr, -4, out)
end subroutine two_outer
"""
    sdfg = _build(src, tmp_path, "two_outer")
    # A literal subscript proves only lbound <= -4 (#26): the offset stays a call argument that defaults to -4.
    assert sym_free_with_default(sdfg, "offset_arr_d0") == -4
    arr = np.asfortranarray(np.array([10, 20, 30, 40, 50], dtype=np.int32))
    out = np.zeros(1, dtype=np.int32, order="F")
    sdfg(arr=arr, out=out, arr_d0=np.int64(5))
    assert out[0] == 10  # arr(-4) = first element with lb=-4


def test_assumed_shape_explicit_negative_lower_bound(tmp_path: Path):
    """``REAL :: arr(-5:)`` -- explicit negative lower bound, assumed extent.
    resolveLowerBounds reads -5 from the declare's fir.shape_shift operand."""
    src = """
subroutine assumed_lb(arr, n, out)
  implicit none
  integer, intent(in) :: n
  integer, intent(in) :: arr(-5:n)
  integer, intent(out) :: out
  out = arr(-5) + arr(-3) + arr(0)
end subroutine assumed_lb
"""
    sdfg = _build(src, tmp_path, "assumed_lb")
    assert dict(getattr(sdfg, "_fortran_offset_values", sdfg.constants)).get("offset_arr_d0") == -5, (
        f"explicit arr(-5:) lower bound should specialise to -5; got "
        f"{dict(getattr(sdfg, '_fortran_offset_values', sdfg.constants)).get('offset_arr_d0')}"
    )
    # arr(-5..5): 11 elements; arr(-5)=buf[0], arr(-3)=buf[2], arr(0)=buf[5]
    arr = np.asfortranarray(np.array([(i - 5) * 10 for i in range(11)], dtype=np.int32))
    out = np.zeros(1, dtype=np.int32, order="F")
    sdfg(arr=arr, n=np.int32(5), out=out)
    # arr(-5)= -50, arr(-3)= -30, arr(0)= 0 -> sum -80
    assert out[0] == -80


def test_section_assignment_negative_bounds(tmp_path: Path):
    """Whole-section assign ``dst(-3:3) = src(-3:3)`` on local allocatables -- bound
    comes from the local ALLOCATE shape_shift."""
    src = """
subroutine sec_assign(out)
  implicit none
  integer, intent(out) :: out(7)
  integer, allocatable :: dst(:), src(:)
  integer :: i
  allocate(dst(-3:3), src(-3:3))
  do i = -3, 3
    src(i) = i * 11
  end do
  dst(-3:3) = src(-3:3)
  do i = -3, 3
    out(i + 4) = dst(i)
  end do
  deallocate(dst, src)
end subroutine sec_assign
"""
    sdfg = _build(src, tmp_path, "sec_assign")
    consts = dict(getattr(sdfg, "_fortran_offset_values", sdfg.constants))
    assert consts.get("offset_dst_d0") == -3, f"dst lower bound should be -3; got {consts.get('offset_dst_d0')}"
    assert consts.get("offset_src_d0") == -3, f"src lower bound should be -3; got {consts.get('offset_src_d0')}"
    out = np.zeros(7, dtype=np.int32, order="F")
    sdfg(out=out)
    np.testing.assert_array_equal(out, [i * 11 for i in range(-3, 4)])


def test_struct_allocatable_member_literal_negative_index(tmp_path: Path):
    """Dummy struct with an ALLOCATABLE member read at a literal negative index
    (velocity_tendencies shape, isolated) -- companion p_tbl gets offset -7."""
    src = """
module mo_s
  implicit none
  type :: holder_t
    integer, allocatable :: tbl(:)
  end type holder_t
end module mo_s

subroutine read_member(p, out)
  use mo_s, only: holder_t
  implicit none
  type(holder_t), intent(in) :: p
  integer, intent(out) :: out
  out = p%tbl(-7) + p%tbl(0) + p%tbl(5)
end subroutine read_member
"""
    sdfg = _build(src, tmp_path, "read_member")
    # A literal subscript proves only lbound <= -7 (#26): the offset stays a call argument that defaults to -7.
    assert sym_free_with_default(sdfg, "offset_p_tbl_d0") == -7
    # p_tbl(-7..5): 13 elements
    tbl = np.asfortranarray(np.array([(i - 7) for i in range(13)], dtype=np.int32))
    out = np.zeros(1, dtype=np.int32, order="F")
    sdfg(p_tbl=tbl, out=out, p_tbl_d0=np.int64(13))
    # p%tbl(-7)=-7, p%tbl(0)=0, p%tbl(5)=5 -> sum -2
    assert out[0] == -2


def test_computed_index_dummy_arith_parameter_fold(tmp_path: Path):
    """``arr(lb-1)`` where lb=-4 PARAMETER: flang constant-folds to arith.constant -5
    before the bridge sees it, so traceConstInt needs no arith.subi folding -- a
    covered (not gap) case."""
    src = """
subroutine computed_dummy(arr, out)
  implicit none
  integer, parameter :: lb = -4
  integer, allocatable, intent(in) :: arr(:)
  integer, intent(out) :: out
  out = arr(lb - 1)
end subroutine computed_dummy
"""
    sdfg = _build(src, tmp_path, "computed_dummy")
    # A literal subscript proves only lbound <= -5 (#26): the offset stays a call argument that defaults to -5.
    assert sym_free_with_default(sdfg, "offset_arr_d0") == -5
    # arr(lb-1) = arr(-5); buffer arr(-5..5), 11 elements, offset -5 -> arr(-5) reads buf[0]
    arr = np.asfortranarray(np.array([777] + [0] * 10, dtype=np.int32))
    out = np.zeros(1, dtype=np.int32, order="F")
    sdfg(arr=arr, out=out, arr_d0=np.int64(11))
    assert out[0] == 777


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
