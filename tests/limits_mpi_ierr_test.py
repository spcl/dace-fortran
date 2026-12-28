# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The ``ierr`` of an MPI call reaches the program: ``MPI_SUCCESS``, since the DaCe nodes return no code."""

from pathlib import Path

from dace.sdfg.nodes import AccessNode, Tasklet

from tests._util import build_sdfg

# The operator is a variable: a ``parameter`` is folded, and a reduction refuses an operator without its name.
EVERY_CALL = """
module mpiops
  implicit none
  integer :: mpi_sum = 3
end module

subroutine every_call(sbuf, rbuf, reqs, comm, color, rank, nproc, newcomm, ierrs, ierr)
  use mpiops, only: mpi_sum
  implicit none
  real(8), intent(inout) :: sbuf(4), rbuf(4)
  integer, intent(inout) :: reqs(2), comm, color, rank, nproc, newcomm, ierrs(0:14)
  integer, intent(out) :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  integer, parameter :: MPI_STATUS_IGNORE = -1, MPI_STATUSES_IGNORE = -1
  external :: MPI_Send, MPI_Recv, MPI_Isend, MPI_Irecv, MPI_Wait, MPI_Waitall, MPI_Barrier, MPI_Bcast
  external :: MPI_Reduce, MPI_Allreduce, MPI_Alltoall, MPI_Gather, MPI_Comm_rank, MPI_Comm_size, MPI_Comm_split
  call MPI_Send(sbuf, 4, MPI_DOUBLE_PRECISION, 0, 1, MPI_COMM_WORLD, ierrs(0))
  call MPI_Recv(rbuf, 4, MPI_DOUBLE_PRECISION, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierrs(1))
  call MPI_Isend(sbuf, 4, MPI_DOUBLE_PRECISION, 0, 2, MPI_COMM_WORLD, reqs(1), ierrs(2))
  call MPI_Irecv(rbuf, 4, MPI_DOUBLE_PRECISION, 0, 2, MPI_COMM_WORLD, reqs(2), ierrs(3))
  call MPI_Wait(reqs(1), MPI_STATUS_IGNORE, ierrs(4))
  call MPI_Waitall(1, reqs(2), MPI_STATUSES_IGNORE, ierrs(5))
  call MPI_Barrier(MPI_COMM_WORLD, ierrs(6))
  call MPI_Bcast(sbuf, 4, MPI_DOUBLE_PRECISION, 0, MPI_COMM_WORLD, ierrs(7))
  call MPI_Reduce(sbuf, rbuf, 4, MPI_DOUBLE_PRECISION, MPI_SUM, 0, MPI_COMM_WORLD, ierrs(8))
  call MPI_Allreduce(sbuf, rbuf, 4, MPI_DOUBLE_PRECISION, MPI_SUM, MPI_COMM_WORLD, ierrs(9))
  call MPI_Alltoall(sbuf, 1, MPI_DOUBLE_PRECISION, rbuf, 1, MPI_DOUBLE_PRECISION, MPI_COMM_WORLD, ierrs(10))
  call MPI_Gather(sbuf, 1, MPI_DOUBLE_PRECISION, rbuf, 1, MPI_DOUBLE_PRECISION, 0, MPI_COMM_WORLD, ierrs(11))
  call MPI_Comm_rank(comm, rank, ierrs(12))
  call MPI_Comm_size(comm, nproc, ierrs(13))
  call MPI_Comm_split(comm, color, rank, newcomm, ierrs(14))
  call MPI_Barrier(MPI_COMM_WORLD, ierr)
end subroutine
"""

LOCAL_IERR = """
subroutine local_ierr(failed)
  implicit none
  integer, intent(out) :: failed
  integer, parameter :: MPI_COMM_WORLD = 0
  integer :: tested, ignored
  external :: MPI_Barrier
  failed = 0
  call MPI_Barrier(MPI_COMM_WORLD, tested)
  if (tested /= 0) failed = 1
  call MPI_Barrier(MPI_COMM_WORLD, ignored)
end subroutine
"""


def _stores(sdfg, name: str) -> list[int]:
    """The elements of ``name`` that tasklets write."""
    return sorted(
        int(edge.data.subset.min_element()[0])
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, AccessNode) and node.data == name
        for edge in state.in_edges(node)
        if isinstance(edge.src, Tasklet)
    )


def test_every_call_stores_its_ierr(tmp_path: Path):
    sdfg = build_sdfg(EVERY_CALL, tmp_path / "sdfg", name="every_call", entry="every_call").build()

    assert _stores(sdfg, "ierrs") == list(range(15))
    assert _stores(sdfg, "scal_ierr") == [0]  # the working copy of ``ierr``, copied out to the dummy
    assert any(
        node.data == "ierr" and state.in_degree(node)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, AccessNode)
    )
    sdfg.validate()


def test_a_local_ierr_is_stored_only_if_the_program_reads_it(tmp_path: Path):
    sdfg = build_sdfg(LOCAL_IERR, tmp_path / "sdfg", name="local_ierr", entry="local_ierr").build()

    assigned = {name for edge in sdfg.all_interstate_edges() for name in edge.data.assignments}
    assert _stores(sdfg, "tested") or "tested" in assigned
    assert not _stores(sdfg, "ignored") and "ignored" not in assigned
