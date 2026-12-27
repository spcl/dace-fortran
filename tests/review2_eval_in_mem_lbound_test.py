# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An array function result with a lower bound other than 1 keeps its elements in an expression."""

import numpy as np

from tests._util import build_sdfg

SOURCE = """
module m
contains
  function f(x) result(r)
    real(8), intent(in) :: x
    real(8) :: r(0:2)
    integer :: i
    do i = 0, 2
      r(i) = x + i
    end do
  end function
  subroutine run(x, y)
    real(8), intent(in) :: x
    real(8), intent(out) :: y(3)
    y = f(x) * 2.0d0
  end subroutine
end module
"""


# Reproducer (never remove): UnwrapEvalInMem read the result declare (lower bound 0) with the 1-based index of the buffer.
def test_array_result_with_lower_bound_zero(tmp_path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="run", entry="m::run").build()
    y = np.zeros(3)
    sdfg(x=np.float64(10.0), y=y)
    np.testing.assert_array_equal(y, [20.0, 22.0, 24.0])
