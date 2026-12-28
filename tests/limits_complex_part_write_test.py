# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: assigning the real or imaginary part of a complex element replaced the whole element."""

import numpy as np

from tests._util import build_sdfg

SOURCE = """
subroutine main(c, z, v)
  implicit none
  complex(8), intent(inout) :: c(3), z
  real(8), intent(in) :: v
  integer :: i
  do i = 1, 3
    c(i)%im = v + i
  end do
  c(2)%re = c(2)%re + c(2)%im
  z%im = v
end subroutine
"""


# Reproducer (never remove): `c(i)%im = v` stored (v, 0), bridge/ast/assigns.cpp
def test_writing_one_part_keeps_the_other(tmp_path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="main", entry="main").build()
    c = np.array([1 + 1j, 2 + 2j, 3 + 3j])
    z = np.array([1 + 1j])
    sdfg(c=c, z=z, v=7.0)
    np.testing.assert_array_equal(c, [1 + 8j, 11 + 9j, 3 + 10j])
    np.testing.assert_array_equal(z, [1 + 7j])


PLAIN_ARRAY_SOURCE = """
subroutine main(c, v)
  implicit none
  complex(8), intent(inout) :: c(3)
  real(8), intent(in) :: v
  c(2)%im = v
end subroutine
"""


# Reproducer (never remove): `c(2)%im = v` of a plain complex array stored (v, 0), bridge/ast/assigns.cpp
def test_writing_the_imaginary_part_of_a_plain_array_element(tmp_path):
    sdfg = build_sdfg(PLAIN_ARRAY_SOURCE, tmp_path, name="main", entry="main").build()
    c = np.array([1 + 1j, 2 + 2j, 3 + 3j])
    sdfg(c=c, v=7.0)
    np.testing.assert_array_equal(c, [1 + 1j, 2 + 7j, 3 + 3j])
