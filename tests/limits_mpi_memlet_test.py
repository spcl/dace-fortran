# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limits of MPI buffer operands: counts read from data, views, request-wise holds, communicator elements."""

from pathlib import Path

import pytest

from tests._util import build_sdfg

HEAD = """
  implicit none
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUS_IGNORE = -1
  integer :: ierr, req
  external :: MPI_Send, MPI_Isend, MPI_Irecv, MPI_Wait, MPI_Gather, MPI_Alltoall
"""


def build(tmp_path: Path, source: str):
    sdfg = build_sdfg(source, tmp_path / "sdfg", name="k", entry="k").build()
    sdfg.validate()
    return sdfg


# Reproducer (never remove): a symbol and one that reads it were assigned on the same edge, builder/emit_library.py
@pytest.mark.parametrize(
    "call",
    [
        "call MPI_Send(buf(i), counts(i), MPI_DOUBLE_PRECISION, 0, 1, MPI_COMM_WORLD, ierr)",
        "call MPI_Gather(buf(1), 1, MPI_DOUBLE_PRECISION, all(1), 1, MPI_DOUBLE_PRECISION, 0, MPI_COMM_WORLD, ierr)",
        "call MPI_Alltoall(buf, counts(i), MPI_DOUBLE_PRECISION, all, counts(i), MPI_DOUBLE_PRECISION, "
        "MPI_COMM_WORLD, ierr)",
    ],
    ids=["send", "gather", "alltoall"],
)
def test_a_count_read_from_data_builds(tmp_path: Path, call: str):
    build(
        tmp_path,
        f"""
subroutine k(buf, all, counts, i){HEAD}  real(8), intent(inout) :: buf(8), all(8)
  integer, intent(in) :: counts(4), i
  {call}
end subroutine
""",
    )


# Reproducer (never remove): a buffer that is a view had no link to its source, neither at the call nor at the wait
def test_a_pointer_buffer_is_posted_and_held(tmp_path: Path):
    build(
        tmp_path,
        f"""
subroutine k(a, n, j, parallel){HEAD}  real(8), intent(inout), target :: a(8, 4)
  integer, intent(in) :: n, j, parallel
  real(8), pointer :: p(:)
  p => a(:, j)
  if (parallel > 0) then
    call MPI_Isend(p, n, MPI_DOUBLE_PRECISION, 0, 1, MPI_COMM_WORLD, req, ierr)
    call MPI_Wait(req, MPI_STATUS_IGNORE, ierr)
  end if
  call MPI_Send(p, n, MPI_DOUBLE_PRECISION, 0, 2, MPI_COMM_WORLD, ierr)
end subroutine
""",
    )


# Reproducer (never remove): the element of the communicator array was bound after the state that reads it
def test_a_communicator_element_is_bound_before_it_is_read(tmp_path: Path):
    sdfg = build(
        tmp_path,
        f"""
subroutine k(a, h, comms, i){HEAD}  real(8), intent(in) :: a(8)
  real(8), intent(out) :: h(8)
  integer, intent(in) :: comms(4), i
  call MPI_Alltoall(a, 2, MPI_DOUBLE_PRECISION, h, 2, MPI_DOUBLE_PRECISION, comms(i), ierr)
end subroutine
""",
    )

    assert not {str(s) for s in sdfg.free_symbols if str(s).startswith("__mpi")}


SECTION_SEND = """
subroutine k(a, n){head}  integer, intent(in) :: n
  real(8), intent(in) :: a(8, n)
  integer :: m
  m = {count}
  call MPI_Send(a(1:2, 1:n), m, MPI_DOUBLE_PRECISION, 0, 1, MPI_COMM_WORLD, ierr)
end subroutine
"""


# Reproducer (never remove): a count equal to the section extent only at run time was refused
def test_a_count_that_may_equal_the_section_extent_builds(tmp_path: Path):
    build(tmp_path, SECTION_SEND.format(head=HEAD, count="2 * n"))


def test_a_count_that_cannot_equal_the_section_extent_is_refused(tmp_path: Path):
    source = SECTION_SEND.format(head=HEAD, count="0").replace("1:n), m,", "1:3), 5,")

    with pytest.raises(NotImplementedError, match="count"):
        build(tmp_path, source)
