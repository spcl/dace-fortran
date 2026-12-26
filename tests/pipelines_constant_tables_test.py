# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A local array indexed through a PARAMETER table does not keep the loop around it sequential."""

import numpy as np

from dace_fortran.pipelines import num_loops, num_maps, optimize
from tests._util import build_sdfg

SOURCE = """
subroutine species(n, q, out)
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: q(n, 6)
  real(8), intent(out) :: out(n, 6)
  integer, parameter :: order(6) = (/ 6, 5, 1, 3, 2, 4 /)
  real(8) :: sink(6)
  integer :: i, ix, iq
  do i = 1, n
    do ix = 1, 6
      iq = order(ix)
      sink(iq) = 0.0d0
      if (q(i, iq) > 0.5d0) sink(iq) = 2.0d0 * q(i, iq)
    end do
    do ix = 1, 6
      iq = order(ix)
      out(i, iq) = q(i, iq) - sink(iq)
    end do
  end do
end subroutine species
"""


# Reproducer: with dace-extended 1.2.0, graupel's column loop stayed sequential and LoopToMap ran past 15 minutes: the
# unrolled `iqx = qx_ind(ix)` left `sink(iqx)` with a symbolic index, whose reads no store was proven to cover
def test_a_loop_over_a_local_array_indexed_through_a_table_maps(tmp_path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="species", entry="species").build()
    optimize(sdfg)
    assert num_loops(sdfg) == 0
    assert num_maps(sdfg) >= 1

    q = np.asfortranarray(np.random.default_rng(7).random((9, 6)))
    out = np.zeros_like(q)
    sdfg(n=9, q=q, out=out)
    np.testing.assert_array_equal(out, np.where(q > 0.5, q - 2.0 * q, q))
