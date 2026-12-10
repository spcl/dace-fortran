# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Round-3 holes re-verified against blue round 4 (issue #26 class).

* Computed pointer lb on a rank-changing remap (FIXED round 4):
  ``p2(lo+1:lo+2, 0:1) => big1d(4:7)``. The lb renderer falls back to
  ``traceExtentExpr``, so the offset is the ``(lo)+1`` expression and the
  reads land correctly (the symbolic extent still needs an explicit
  bind).
* Symbolic record lb (CONTRACT: free offset, caller binds lbound):
  ``arr(0)%x`` with ``arr(n:m)``, ``n = -2``. No static bound exists, so
  ``offset_arr_x_d0`` stays a FREE bindable symbol (never a baked 1);
  the caller binds the true lbound, as for a deferred-shape dummy.
  A direct call without the binding still defaults to 1.
* Deferred record lb (CONTRACT: same): allocatable ``rec(:)`` bound by
  the caller at -2. Same free-offset contract; direct call defaults 1.
* Record lb composed with member lb (FIXED round 4):
  ``tobj(0)%k(2)`` with ``tobj(-2:1)`` of ``k(-3:5)``.
  ``mergeMemberLowerBounds`` carries the member lb into the companion
  hint, so the memlet renders ``tobj_k[2, 5]``.
* Deferred MEMBER lb (OPEN): ``tobj(0)%k(i)`` with an allocatable member
  ``k(:)`` of member lb 0. The round-4 deferred-record carve-out covers
  only record dims with synthetic extents; the member dim keeps a baked
  offset 1, so ``k(0)`` reads ``tobj_k[2, -1]`` instead of
  ``tobj_k[2, 0]`` and fails validation. Same class, one level deeper.
"""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg


def test_rankchange_computed_pointer_lb(tmp_path: Path):
    """``p2(lo+1:lo+2, 0:1) => big1d(4:7)`` with ``lo = 4``: the view offset
    is the ``(lo)+1`` expression (traceExtentExpr fallback), so the reads
    land correctly once the symbolic extent is bound."""
    src = """
module cplb_mod
contains
subroutine cplb(big1d, lo, out)
  implicit none
  integer, intent(in), target :: big1d(-3:8)
  integer, intent(in) :: lo
  integer, intent(out) :: out
  integer, pointer :: p2(:, :)
  p2(lo+1:lo+2, 0:1) => big1d(4:7)
  out = p2(lo+1, 0) + p2(lo+2, 1)
end subroutine cplb
end module cplb_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="cplb", entry="cplb_mod::cplb").build()
    sdfg.validate()
    big1d = np.asfortranarray(np.array([10 + k for k in range(-3, 9)], dtype=np.int32))
    out = np.zeros(1, dtype=np.int32, order="F")
    # The symbolic remap extent is not inferred: bind the known extent 2.
    sdfg(big1d=big1d, lo=np.int32(4), out=out, p2_d0=np.int32(2))
    # p2(5,0) = big1d(4) = 14, p2(6,1) = big1d(7) = 17.
    assert int(out[0]) == 31, f"p2(5,0)+p2(6,1) should be 14+17=31; got {int(out[0])}"


def test_symbolic_record_lb(tmp_path: Path):
    """``arr(0)%x`` with ``arr(n:m)``, ``n = -2``: no static bound exists,
    so ``offset_arr_x_d0`` must stay a FREE bindable symbol (never a baked
    1); the caller binds the true lbound, as for a deferred-shape dummy."""
    src = """
module symrec_mod
type :: t
  real(kind=8) :: x
end type
contains
subroutine driver(arr, n, m, i, out)
  implicit none
  type(t), intent(in) :: arr(n:m)
  integer, intent(in) :: n, m, i
  real(kind=8), intent(out) :: out
  out = arr(i) % x
end subroutine driver
end module symrec_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="driver", entry="symrec_mod::driver").build()
    sdfg.validate()
    # The contract: a free caller-bindable offset, not a baked constant.
    assert "offset_arr_x_d0" in sdfg.arglist()
    assert dict(getattr(sdfg, "_fortran_offset_values", {})).get("offset_arr_x_d0") is None
    arr_x = np.asfortranarray(np.array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5], dtype=np.float64))
    out = np.zeros(1, dtype=np.float64, order="F")
    sdfg(arr_x=arr_x, n=np.int32(-2), m=np.int32(3), i=np.int32(0), out=out, offset_arr_x_d0=np.int64(-2))
    # arr(0)%x is buffer[2] = 3.5.
    assert float(out[0]) == 3.5, f"arr(0)%x should be 3.5; got {float(out[0])}"


def test_deferred_record_lb(tmp_path: Path):
    """``rec(0)%x`` with an allocatable ``rec(:)`` bound by the caller at
    -2: same free-offset contract as the symbolic case."""
    src = """
module defrec_mod
type :: t
  real(kind=8) :: x
end type
contains
subroutine driver(rec, i, out)
  implicit none
  type(t), allocatable, intent(in) :: rec(:)
  integer, intent(in) :: i
  real(kind=8), intent(out) :: out
  out = rec(i) % x
end subroutine driver
end module defrec_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="driver", entry="defrec_mod::driver").build()
    sdfg.validate()
    assert "offset_rec_x_d0" in sdfg.arglist()
    assert dict(getattr(sdfg, "_fortran_offset_values", {})).get("offset_rec_x_d0") is None
    rec_x = np.asfortranarray(np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float64))
    out = np.zeros(1, dtype=np.float64, order="F")
    sdfg(rec_x=rec_x, i=np.int32(0), out=out, offset_rec_x_d0=np.int64(-2))
    # rec(0)%x is buffer[2] = 3.5.
    assert float(out[0]) == 3.5, f"rec(0)%x should be 3.5; got {float(out[0])}"


def test_record_member_lb_composition(tmp_path: Path):
    """``tobj(0)%k(2)`` with ``tobj(-2:1)`` of ``k(-3:5)``:
    ``mergeMemberLowerBounds`` carries the member lb into the companion
    hint, so the memlet renders ``tobj_k[2, 5]``."""
    src = """
module disagree_mod
type :: t
  integer :: k(-3:5)
end type
contains
subroutine driver(tobj, out)
  implicit none
  type(t), intent(in) :: tobj(-2:1)
  integer, intent(out) :: out(2)
  out(1) = tobj(0) % k(2)
  out(2) = tobj(-2) % k(-3)
end subroutine driver
end module disagree_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="driver", entry="disagree_mod::driver").build()
    sdfg.validate()
    tobj_k = np.asfortranarray(np.array([[10 + r + c for c in range(-3, 6)] for r in range(-2, 2)], dtype=np.int32))
    out = np.zeros(2, dtype=np.int32, order="F")
    sdfg(tobj_k=tobj_k, out=out)
    # tobj(0)%k(2) = 12, tobj(-2)%k(-3) = 5.
    assert (int(out[0]), int(out[1])) == (12, 5), f"expected (12, 5); got {(int(out[0]), int(out[1]))}"


def test_deferred_member_lb(tmp_path: Path):
    """``tobj(0)%k(i)`` with an allocatable member ``k(:)`` of member lb 0:
    the member dim has no static bound anywhere, so its offset must stay
    free and bindable -- but it is baked to 1 and ``k(0)`` reads
    ``tobj_k[2, -1]`` instead of ``tobj_k[2, 0]``."""
    src = """
module defmem_mod
type :: t
  integer, allocatable :: k(:)
end type
contains
subroutine driver(tobj, i, out)
  implicit none
  type(t), intent(in) :: tobj(-2:1)
  integer, intent(in) :: i
  integer, intent(out) :: out(2)
  out(1) = tobj(0) % k(i)
  out(2) = tobj(0) % k(0)
end subroutine driver
end module defmem_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="driver", entry="defmem_mod::driver").build()
    sdfg.validate()
    base = np.asfortranarray(
        np.array([[[100 + r, 200 + r, 300 + r] for _ in range(1)] for r in range(-2, 2)], dtype=np.int32)
    )
    tobj_k = np.asfortranarray(np.ascontiguousarray(base.reshape(4, 3, order="F"), dtype=np.int32))
    out = np.zeros(2, dtype=np.int32, order="F")
    kw = dict(tobj_k=tobj_k, i=np.int32(1), out=out)
    if "tobj_k_d1" in sdfg.arglist():  # deferred member extent: 3 elements
        kw["tobj_k_d1"] = np.int32(3)
    if "offset_tobj_k_d1" in sdfg.arglist():  # true member lb for this test
        kw["offset_tobj_k_d1"] = np.int32(0)
    sdfg(**kw)
    # tobj(0)%k(1) = 200, tobj(0)%k(0) = 100.
    assert (int(out[0]), int(out[1])) == (200, 100), f"expected (200, 100); got {(int(out[0]), int(out[1]))}"


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
