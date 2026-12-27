# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: a POINTER record member with lower bound 0, passed to an explicit-shape dummy, was read one element off."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg

SOURCE = """
module lib
  implicit none
  type vec
    real(8) :: x(3)
  end type
  type diag
    type(vec), pointer :: v(:) => null()
  end type
contains
  subroutine inner(a, n, r)
    integer, intent(in) :: n
    type(vec), intent(in) :: a(n + 1)
    real(8), intent(inout) :: r(n + 1)
    integer :: j
    do j = 1, n + 1
      r(j) = sum(a(j)%x)
    end do
  end subroutine

  subroutine kern(d, n, r)
    type(diag), intent(in) :: d
    integer, intent(in) :: n
    real(8), intent(inout) :: r(n + 1)
    call inner(d%v, n, r)
  end subroutine
end module
"""


# Reproducer (never remove): indices kept in the dummy's bounds, passes/FoldCopyInOut.cpp
def test_record_member_with_lower_bound_zero_is_read_from_its_first_element(tmp_path: Path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="kern", entry="lib::kern").build()
    n = 3
    # d%v(0:n), with d%v(j)%x = [j, 10j, 100j].
    d_v_x = np.asfortranarray(np.outer(np.arange(n + 1.0), [1.0, 10.0, 100.0]))
    r = np.zeros(n + 1, order="F")
    sdfg(d_v_x=d_v_x, n=n, r=r, d_v_x_d0=n + 1, d_v_x_d1=3, offset_d_v_x_d0=0, offset_d_v_x_d1=1)
    np.testing.assert_array_equal(r, 111.0 * np.arange(n + 1.0))
