# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Every MPI call moves as many elements as its count says, not the whole buffer."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_on_root, build_sdfg

_SRC = """
subroutine count_limits(a, b, c, g, h, n, me, ierr)
  implicit none
  real(8), intent(in) :: a(3, 4)
  real(8), intent(inout) :: b(3, 4), c(3, 4), g(3, 4), h(3, 4)
  integer, intent(in) :: n, me
  integer, intent(out) :: ierr
  integer :: counts(0:1)
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUS_IGNORE = -1
  external :: MPI_Send, MPI_Recv, MPI_Gather, MPI_Alltoall
  counts(0) = n - 1
  if (me == 0) then
    call MPI_Send(a(2, 2), n, MPI_DOUBLE_PRECISION, 1, 7, MPI_COMM_WORLD, ierr)
    call MPI_Send(a(:, 3:4), counts(0), MPI_DOUBLE_PRECISION, 1, 8, MPI_COMM_WORLD, ierr)
  else if (me == 1) then
    call MPI_Recv(b(3, 1), n, MPI_DOUBLE_PRECISION, 0, 7, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
    call MPI_Recv(c(:, 2:3), counts(0), MPI_DOUBLE_PRECISION, 0, 8, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
  end if
  call MPI_Gather(a, 2, MPI_DOUBLE_PRECISION, g, 2, MPI_DOUBLE_PRECISION, 0, MPI_COMM_WORLD, ierr)
  call MPI_Alltoall(a, 2, MPI_DOUBLE_PRECISION, h, 2, MPI_DOUBLE_PRECISION, MPI_COMM_WORLD, ierr)
end subroutine
"""


@pytest.mark.mpi
def test_count_limits_every_buffer(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()

    def build():
        return build_sdfg(_SRC, tmp_path / "sdfg", name="count_limits", entry="count_limits").build()

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    values = np.arange(1.0, 13.0)
    a = values.reshape(3, 4, order="F").copy(order="F")
    b, c, g, h = (np.full((3, 4), -7.0, order="F") for _ in range(4))
    expected = {name: np.full(12, -7.0) for name in "bcgh"}
    if rank == 1:
        expected["b"][2:7] = values[4:9]
        expected["c"][3:7] = values[6:10]
    if rank == 0:
        expected["g"][: 2 * size] = np.tile(values[:2], size)
    expected["h"][: 2 * size] = np.tile(values[2 * rank : 2 * rank + 2], size)
    func(a=a, b=b, c=c, g=g, h=h, n=5, me=rank, ierr=np.zeros(1, dtype=np.int32))
    for name, result in zip("bcgh", (b, c, g, h), strict=True):
        np.testing.assert_array_equal(result.ravel(order="F"), expected[name], err_msg=name)


@pytest.mark.parametrize("name", ["mpi_allgather", "mpi_sendrecv"])
def test_an_mpi_call_without_a_lowering_raises_with_its_name(tmp_path: Path, name: str):
    src = f"""
subroutine main(a, b, ierr)
  implicit none
  real(8), intent(in) :: a(4)
  real(8), intent(inout) :: b(4)
  integer, intent(out) :: ierr
  external :: {name}
  call {name}(a, b, ierr)
end subroutine
"""
    with pytest.raises(NotImplementedError, match=name):
        build_sdfg(src, tmp_path, name="main", entry="main").build()
