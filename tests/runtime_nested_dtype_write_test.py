# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression: runtime-sized local arrays of nested records must flatten.

The nested-member write ``ln(i, j)%p1%lon`` used to remain a component
scalar-store when the outer extents were symbolic, so no indexed write access
was recorded for ``ln_p1_lon`` and tasklet emission asserted.  Constant extents
already took the nested flattening path.
"""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg

_SRC = """
module lib
  implicit none
  type geo
    real(8) :: lon
    real(8) :: lat
  end type geo
  type line
    type(geo) :: p1
    type(geo) :: p2
  end type line
contains
  subroutine kern(n, m, src, out)
    integer, intent(in) :: n, m
    real(8), intent(in) :: src(n, m)
    real(8), intent(out) :: out(n, m)
    type(line) :: ln(n, m)
    integer :: i, j
    do j = 1, m
      do i = 1, n
        ln(i, j)%p1%lon = src(i, j)
        ln(i, j)%p1%lat = src(i, j) + 1.0d0
        ln(i, j)%p2%lon = 2.0d0 * src(i, j)
        ln(i, j)%p2%lat = 3.0d0 * src(i, j)
        out(i, j) = ln(i, j)%p1%lon + ln(i, j)%p1%lat &
                    + ln(i, j)%p2%lon + ln(i, j)%p2%lat
      end do
    end do
  end subroutine kern
end module lib
"""


def test_runtime_local_nested_record_member_writes(tmp_path: Path):
    sdfg = build_sdfg(_SRC, tmp_path / "sdfg", name="kern", entry="lib::kern").build()
    sdfg.validate()

    for leaf in ("p1_lon", "p1_lat", "p2_lon", "p2_lat"):
        name = f"ln_{leaf}"
        assert name in sdfg.arrays, f"missing companion {name}; arrays={sorted(sdfg.arrays)}"
        assert len(sdfg.arrays[name].shape) == 2, sdfg.arrays[name].shape

    n, m = 4, 3
    rng = np.random.default_rng(0)
    src = np.asfortranarray(rng.standard_normal((n, m)))
    out = np.asfortranarray(np.zeros((n, m)))
    sdfg(src=src, out=out, n=np.int32(n), m=np.int32(m), src_d0=n, src_d1=m, out_d0=n, out_d1=m)
    np.testing.assert_allclose(out, 7.0 * src + 1.0, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))


def test_runtime_sized_record_that_cannot_be_flattened_raises(tmp_path: Path):
    """The pointer array ``q`` has no local companion, so the records stay whole: a write through ``a%x`` has no
    storage and the build refuses it."""
    src = """
subroutine unflattened(n, d)
  implicit none
  type inner_t
    real(8) :: x
    real(8), pointer :: q(:)
  end type
  type outer_t
    type(inner_t) :: a
  end type
  integer, intent(in) :: n
  real(8), intent(out) :: d(n)
  type(outer_t) :: s(n)
  integer :: i
  do i = 1, n
    s(i)%a%x = i
  end do
  do i = 1, n
    d(i) = s(i)%a%x
  end do
end subroutine
"""
    with pytest.raises(Exception, match="would be lost"):
        build_sdfg(src, tmp_path, name="unflattened", entry="unflattened").build()
