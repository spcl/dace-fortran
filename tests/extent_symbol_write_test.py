# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fortran fixes explicit bounds at entry: a body assigning an extent leaves the array's bounds alone."""

import dace
import numpy as np
import pytest

from tests._util import build_sdfg


@pytest.mark.parametrize(
    ("declaration", "write"),
    [
        ("real(8), intent(inout) :: a(n, 3)", "a(n + 1, 2) = 5.0d0"),
        ("real(8), intent(inout) :: a(4, 3)\n  real(8) :: w(n, 2)", "w(n + 1, 2) = 5.0d0\n  a(4, 2) = w(n + 1, 2)"),
    ],
    ids=["dummy", "automatic"],
)
def test_writing_an_extent_symbol_keeps_the_bounds(tmp_path, declaration, write):
    src = f"""
subroutine shrink(n, a)
  integer, intent(inout) :: n
  {declaration}
  n = n - 1
  {write}
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="shrink", entry="shrink").build()
    a = np.zeros((4, 3), order="F")
    # A dummy that sizes no array of the SDFG is data: INTENT(INOUT) comes back.
    n = np.array([4], dtype=np.int32) if "n" in sdfg.arrays else np.int32(4)
    sdfg(n=n, a=a)
    if "n" in sdfg.arrays:
        assert n[0] == 3
    assert a[3, 1] == 5.0 and np.count_nonzero(a) == 1


def test_extent_of_an_allocatable_may_be_assigned(tmp_path):
    """``ALLOCATE`` fixes the extent, so reassigning the name changes nothing."""
    src = """
subroutine grow(n, s)
  integer, intent(inout) :: n
  real(8), intent(out) :: s(1)
  real(8), allocatable :: w(:)
  allocate (w(n))
  w = 2.0d0
  n = n + 1
  s(1) = sum(w)
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="grow", entry="grow").build()
    s = np.zeros(1)
    sdfg(n=np.int32(3), s=s)
    assert s[0] == 6.0


@pytest.mark.parametrize("kind, dtype", [(4, dace.int32), (8, dace.int64)])
def test_scalar_only_inside_an_extent_expression_is_a_symbol(tmp_path, kind, dtype):
    """QE vexx's ``ylmk0(ngms, lmaxq * lmaxq)``: ``lmaxq`` sizes the array and is no array argument itself."""
    src = f"""
module sizes
  implicit none
  integer({kind}) :: lmaxq
contains
  subroutine clear(n, y)
    integer, intent(in) :: n
    real(8), intent(inout) :: y(n, lmaxq * lmaxq)
    y = 0.0d0
  end subroutine clear
end module sizes
"""
    sdfg = build_sdfg(src, tmp_path, name=f"clear_{kind}", entry="sizes::clear").build()
    assert sdfg.symbols["lmaxq"] == dtype
    assert "lmaxq" not in sdfg.arrays
    y = np.ones((3, 5), order="F")
    sdfg(n=3, lmaxq=2, y=y)
    assert not y[:, :4].any() and y[:, 4].all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
