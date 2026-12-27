# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A scalar MPI operand given as an array element (tag, color, key) must compile and use that element."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_on_root, build_sdfg

_TAG = """
subroutine element_tag(s, r, tags, k, me, reqs)
  implicit none
  real(8), intent(in) :: s(4)
  real(8), intent(inout) :: r(4)
  integer, intent(in) :: tags(4), k, me
  integer, intent(inout) :: reqs(2)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUS_IGNORE = -1
  external :: MPI_Isend, MPI_Irecv, MPI_Wait
  call MPI_Irecv(r, 4, MPI_DOUBLE_PRECISION, me, tags(k), MPI_COMM_WORLD, reqs(1), ierr)
  call MPI_Isend(s, 4, MPI_DOUBLE_PRECISION, me, tags(k), MPI_COMM_WORLD, reqs(2), ierr)
  call MPI_Wait(reqs(1), MPI_STATUS_IGNORE, ierr)
  call MPI_Wait(reqs(2), MPI_STATUS_IGNORE, ierr)
end subroutine
"""

_SPLIT = """
subroutine element_split(colors, keys, k, nprocs, myrank)
  implicit none
  integer, intent(in) :: colors(4), keys(4), k
  integer, intent(out) :: nprocs, myrank
  integer :: newcomm, ierr
  integer, parameter :: MPI_COMM_WORLD = 0
  external :: MPI_Comm_split, MPI_Comm_size, MPI_Comm_rank
  call MPI_Comm_split(MPI_COMM_WORLD, colors(k), keys(k), newcomm, ierr)
  call MPI_Comm_size(newcomm, nprocs, ierr)
  call MPI_Comm_rank(newcomm, myrank, ierr)
end subroutine
"""


def _compile(src: str, tmp_path: Path, name: str, comm):
    from dace.sdfg import utils

    def build():
        return build_sdfg(src, tmp_path / "sdfg", name=name, entry=name).build()

    return utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)


@pytest.mark.mpi
def test_tag_from_an_array_element(tmp_path: Path):
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    func = _compile(_TAG, tmp_path, "element_tag", comm)
    s = np.arange(1.0, 5.0)
    r = np.zeros(4)
    tags = np.array([-1, 7, -1, -1], dtype=np.int32)
    func(s=s, r=r, tags=tags, k=2, me=comm.Get_rank(), reqs=np.zeros(2, dtype=np.int32))
    np.testing.assert_array_equal(r, s)


@pytest.mark.mpi
def test_color_and_key_from_array_elements(tmp_path: Path):
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    func = _compile(_SPLIT, tmp_path, "element_split", comm)
    nprocs = np.zeros(1, dtype=np.int32)
    myrank = np.zeros(1, dtype=np.int32)
    colors = np.array([-1, 5, -1, -1], dtype=np.int32)
    keys = np.array([0, comm.Get_rank(), 0, 0], dtype=np.int32)
    func(colors=colors, keys=keys, k=2, nprocs=nprocs, myrank=myrank)
    assert nprocs[0] == comm.Get_size()
    assert myrank[0] == comm.Get_rank()
