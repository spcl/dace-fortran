# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: an integer an MPI call receives did not count as written."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_on_root, build_sdfg, have_flang

pytestmark = pytest.mark.skipif(not have_flang(), reason="flang-new not available")

SRC = """
module m
  implicit none
contains
  subroutine kern(a, kout)
    real(8), intent(inout) :: a(3, 3)
    integer, intent(out) :: kout
    integer :: k, two
    k = 1
    two = 2
    call work(a(:, k), k, two)
    kout = k
  end subroutine

  subroutine work(row, k, two)
    real(8), intent(inout) :: row(3)
    integer, intent(inout) :: k
    integer, intent(in) :: two
    integer, parameter :: MPI_COMM_WORLD = 0, MPI_INTEGER = 7
    integer :: ierr, mpi_max
    external :: MPI_Allreduce
    mpi_max = 2
    call MPI_Allreduce(two, k, 1, MPI_INTEGER, mpi_max, MPI_COMM_WORLD, ierr)
    row(1) = 5.0d0
  end subroutine
end module
"""


# Reproducer (never remove): `row` is a(:,1) for the whole call, but was read with the received k,
# passes/subscript_snapshot.h
@pytest.mark.mpi
def test_a_section_keeps_the_subscript_an_mpi_call_overwrites(tmp_path: Path) -> None:
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD

    def build():
        return build_sdfg(SRC, tmp_path, name="mpi_written_subscript", entry="m::kern").build()

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    a = np.zeros((3, 3), order="F")
    kout = np.zeros(1, dtype=np.int32)
    func(a=a, kout=kout)
    expected = np.zeros((3, 3))
    expected[0, 0] = 5.0
    np.testing.assert_array_equal(a, expected)
    assert kout[0] == 2
