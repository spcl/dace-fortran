# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A dummy bound to an array element keeps that element when the index changes."""

import numpy as np

from tests._util import build_sdfg

SOURCE = """
module m
contains
  subroutine bump(x, j)
    real(8), intent(inout) :: x
    integer, intent(inout) :: j
    j = j + 1
    x = x + 10.0d0
  end subroutine
  subroutine run(a, iout)
    real(8), intent(inout) :: a(3)
    integer, intent(out) :: iout(1)
    integer :: i
    i = 1
    call bump(a(i), i)
    iout(1) = i
  end subroutine
end module
"""


# Reproducer (never remove): the element subscript was read again at the use, after the callee had changed it.
def test_element_is_fixed_at_the_call(tmp_path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="run", entry="m::run").build()
    a = np.array([1.0, 2.0, 3.0])
    iout = np.zeros(1, dtype=np.int32)
    sdfg(a=a, iout=iout)
    np.testing.assert_array_equal(a, [11.0, 2.0, 3.0])
    assert iout[0] == 2
