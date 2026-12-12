# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""RED round-3 clean pins: new non-default-bound behaviors that work.

All tests assert CORRECT values and PASS with blue round 3 applied; they
pin the boundary of each fix so regressions surface.
"""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg


def test_rankchange_2d_to_1d_nondefault_bounds(tmp_path: Path):
    """Rank change 2-D -> 1-D with non-1 lbs now takes the marked multi-D
    path: ``p1d(-2:21) => mat(:, 2:3)``, ``mat(-3:8, -1:6)``."""
    src = """
module r21_mod
contains
subroutine r21(mat, out)
  implicit none
  integer, intent(in), target :: mat(-3:8, -1:6)
  integer, intent(out) :: out
  integer, pointer :: p1d(:)
  p1d(-2:21) => mat(:, 2:3)
  out = p1d(-2) + p1d(21)
end subroutine r21
end module r21_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="r21", entry="r21_mod::r21").build()
    sdfg.validate()
    mat = np.asfortranarray(np.array([[1000 + 10 * r + c for c in range(-1, 7)] for r in range(-3, 9)], dtype=np.int32))
    out = np.zeros(1, dtype=np.int32, order="F")
    sdfg(mat=mat, out=out)
    assert int(out[0]) == 2055, f"expected 2055, got {int(out[0])}"


def test_rankchange_mixed_lb_dims(tmp_path: Path):
    """Rank change with mixed lb-1 / non-1 pointer dims."""
    src = """
module mixlb_mod
contains
subroutine mixlb(big1d, out)
  implicit none
  integer, intent(in), target :: big1d(-3:8)
  integer, intent(out) :: out
  integer, pointer :: p2(:, :)
  p2(1:2, 0:1) => big1d(4:7)
  out = p2(1, 0) + p2(2, 1)
end subroutine mixlb
end module mixlb_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="mixlb", entry="mixlb_mod::mixlb").build()
    sdfg.validate()
    big1d = np.asfortranarray(np.array([10 + k for k in range(-3, 9)], dtype=np.int32))
    out = np.zeros(1, dtype=np.int32, order="F")
    sdfg(big1d=big1d, out=out)
    assert int(out[0]) == 31, f"expected 31, got {int(out[0])}"


def test_record_lb_zero(tmp_path: Path):
    """Record lb 0 (not just negative): ``arr(0)%x`` and ``arr(3)%x``."""
    src = """
module reczero_mod
type :: t
  real(kind=8) :: x
end type
contains
subroutine driver(arr, i, out)
  implicit none
  type(t), intent(in) :: arr(0:3)
  integer, intent(in) :: i
  real(kind=8), intent(out) :: out(2)
  out(1) = arr(i) % x
  out(2) = arr(0) % x
end subroutine driver
end module reczero_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="driver", entry="reczero_mod::driver").build()
    sdfg.validate()
    arr_x = np.asfortranarray(np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float64))
    out = np.zeros(2, dtype=np.float64, order="F")
    sdfg(arr_x=arr_x, i=np.int32(3), out=out)
    assert (float(out[0]), float(out[1])) == (4.5, 1.5)


def test_multidim_record_lb(tmp_path: Path):
    """2-D record array with non-1 lbs on both record dims."""
    src = """
module rec2d_mod
type :: t
  real(kind=8) :: x
end type
contains
subroutine driver(arr, out)
  implicit none
  type(t), intent(in) :: arr(-2:1, 0:1)
  real(kind=8), intent(out) :: out
  out = arr(0, 1) % x
end subroutine driver
end module rec2d_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="driver", entry="rec2d_mod::driver").build()
    sdfg.validate()
    arr_x = np.asfortranarray(
        np.array([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]], dtype=np.float64).reshape(4, 2, order="F")
    )
    out = np.zeros(1, dtype=np.float64, order="F")
    sdfg(arr_x=arr_x, out=out)
    assert float(out[0]) == 6.0


def test_prepend_path_record_section(tmp_path: Path):
    """Scalar record index + member section on a non-1-lb record."""
    src = """
module aospre_mod
type :: t
  integer :: k(3)
end type
contains
subroutine inner(v, out)
  implicit none
  integer, intent(in) :: v(:)
  integer, intent(out) :: out
  out = v(1) + v(2) + v(3)
end subroutine inner
subroutine driver(rec, out)
  implicit none
  type(t), intent(in) :: rec(-2:1)
  integer, intent(out) :: out
  call inner(rec(0) % k(:), out)
end subroutine driver
end module aospre_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name="driver", entry="aospre_mod::driver").build()
    sdfg.validate()
    offsets = dict(getattr(sdfg, "_fortran_offset_values", sdfg.constants))
    assert offsets.get("offset_rec_k_d0") == -2
    assert offsets.get("offset_rec_k_d1") == 1, "the fixed-shape k(3) member has an authoritative default lower bound"
    rec_k = np.asfortranarray(np.array([[10 + r, 20 + r, 30 + r] for r in range(-2, 2)], dtype=np.int32))
    out = np.zeros(1, dtype=np.int32, order="F")
    sdfg(rec_k=rec_k, out=out)
    assert int(out[0]) == 60, f"expected 60, got {int(out[0])}"


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
