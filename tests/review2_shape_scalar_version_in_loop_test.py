# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A reassigned extent scalar is read with its new value inside a loop."""

import numpy as np

from tests._util import build_sdfg

SOURCE = """
subroutine probe(y, z)
  integer, intent(out) :: y(5)
  real(8), intent(out) :: z(1)
  real(8), allocatable :: a(:)
  integer :: m, i
  m = 3
  allocate(a(m))
  a = 1.0d0
  z(1) = sum(a)
  m = 5
  do i = 1, 5
    y(i) = m
  end do
end subroutine
"""


# Reproducer (never remove): VersionShapeScalars redirected only the loads in the block of the store, so a load inside
# a loop kept reading the first version of `m`.
def test_loop_reads_the_reassigned_extent(tmp_path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="probe", entry="probe").build()
    y = np.zeros(5, dtype=np.int32)
    z = np.zeros(1)
    sdfg(y=y, z=z)
    np.testing.assert_array_equal(y, [5, 5, 5, 5, 5])
    assert z[0] == 3.0
