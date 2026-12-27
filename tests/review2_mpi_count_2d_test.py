# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An explicit MPI count smaller than a rank-2 buffer must limit the transfer."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_on_root, build_sdfg

_SRC = """
subroutine count2d(a, b, c, n, ierr)
  implicit none
  real(8), intent(in) :: a(3, 4)
  real(8), intent(inout) :: b(3, 4), c(3, 4)
  integer, intent(in) :: n
  integer, intent(out) :: ierr
  integer :: mpi_sum
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Allreduce, MPI_Bcast
  mpi_sum = 3
  call MPI_Allreduce(a, b, n, MPI_DOUBLE_PRECISION, mpi_sum, MPI_COMM_WORLD, ierr)
  call MPI_Bcast(c, n, MPI_DOUBLE_PRECISION, 0, MPI_COMM_WORLD, ierr)
end subroutine
"""


@pytest.mark.mpi
def test_count_limits_a_rank2_buffer(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD

    def build():
        return build_sdfg(_SRC, tmp_path / "sdfg", name="count2d", entry="count2d").build()

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    a = np.asfortranarray(np.arange(1.0, 13.0).reshape(3, 4, order="F"))
    b = np.full((3, 4), -7.0, order="F")
    c = np.asfortranarray(a + 100.0 * comm.Get_rank())
    expected_b = b.copy(order="F")
    expected_b[:, 0] = a[:, 0] * comm.Get_size()
    expected_c = c.copy(order="F")
    expected_c[:, 0] = a[:, 0]
    func(a=a, b=b, c=c, n=3, ierr=np.zeros(1, dtype=np.int32))
    np.testing.assert_array_equal(b, expected_b)
    np.testing.assert_array_equal(c, expected_c)
