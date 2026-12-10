# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Holes left by blue round 3 (issue #26 class, follow-up).

* Computed (non-leaf-symbolic) pointer lbs on a rank-changing remap:
  ``p2(lo+1:lo+2, 0:1) => big1d(4:7)``. The remap lb renderer only folds
  converts / constants / loads / ``*`` (``renderExtent`` /
  ``renderExt``), so ``lo+1`` degrades to ``"?"`` and descriptors bakes
  the view offset to the constant 1 (``1 if offset is None``) instead of
  ``lo+1``. (The view extent ``p2_d0`` likewise needs an explicit bind:
  the symbolic extent is not inferred either; that shape gap is noted
  but not what this test pins.)
* Symbolic record lbs: ``arr(n:m)%x``. ``collectChainLowerBounds``' root
  fill and ``stampOuterLowerBounds`` only trace constants, so a
  non-constant record lb stays at the baked default 1 and ``arr(0)%x``
  reads ``arr_x[-1]`` (garbage) instead of ``arr_x[2]``.
* Deferred (allocatable) record dims: no static bound exists anywhere, so
  the companion must stay free with a caller binding (like a
  deferred-shape dummy allocatable); instead the offset is baked to 1
  and ``rec(0)%x`` reads garbage.
* Record lb composed with member lb: ``tobj(0)%k(2)`` with
  ``tobj(-2:1)`` of ``k(-3:5)``. The ``rewriteDesignate`` splice drops
  the member's component shape, the flat companion keeps only the
  stamped record lb (``lower_bounds == ['-2']`` for a rank-2 companion),
  the member dim falls back to 1, and the memlet renders
  ``tobj_k[0, -4]`` instead of ``tobj_k[2, 5]``.

All four tests assert CORRECT values and FAIL with blue round 3 applied;
each exercises only code paths that round leaves untouched, so they fail
identically on the unpatched base (the first was additionally verified
against a from-tree base rebuild).
"""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg


def test_rankchange_computed_pointer_lb(tmp_path: Path):
    """``p2(lo+1:lo+2, 0:1) => big1d(4:7)`` with ``lo = 4``: the view offset
    must be ``lo+1 = 5``, not the baked 1 (reads land 4 low: 83 for 31)."""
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
    """``arr(0)%x`` with ``arr(n:m)``, ``n = -2``: record 0 is buffer[2]
    (3.5), but the untraced symbolic lb bakes offset 1 (garbage)."""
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
    arr_x = np.asfortranarray(np.array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5], dtype=np.float64))
    out = np.zeros(1, dtype=np.float64, order="F")
    sdfg(arr_x=arr_x, n=np.int32(-2), m=np.int32(3), i=np.int32(0), out=out)
    assert float(out[0]) == 3.5, f"arr(0)%x should be 3.5; got {float(out[0])}"


def test_deferred_record_lb(tmp_path: Path):
    """``rec(0)%x`` with an allocatable ``rec(:)`` bound by the caller at
    -2: record 0 is buffer[2] (3.5), but the baked offset 1 reads garbage
    (and no free offset is offered to bind)."""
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
    rec_x = np.asfortranarray(np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float64))
    out = np.zeros(1, dtype=np.float64, order="F")
    sdfg(rec_x=rec_x, i=np.int32(0), out=out)
    assert float(out[0]) == 3.5, f"rec(0)%x should be 3.5; got {float(out[0])}"


def test_record_member_lb_composition(tmp_path: Path):
    """``tobj(0)%k(2)`` with ``tobj(-2:1)`` of ``k(-3:5)``: element (0, 2)
    is buffer[2][5] (12), but the dropped member lb renders
    ``tobj_k[0, -4]`` and fails validation."""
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


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
