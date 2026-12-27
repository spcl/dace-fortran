# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A wait keeps the buffers of the posts it completes, also when they sit in the same branch."""

from pathlib import Path

from dace.libraries.comm.nodes.irecv import Irecv
from dace.libraries.comm.nodes.isend import Isend
from dace.libraries.comm.nodes.wait import Waitall
from dace.sdfg.state import ConditionalBlock

from tests._util import build_sdfg

_SRC = """
subroutine held(x, y, nf, parallel, me, reqs)
  implicit none
  real(8), intent(in) :: x(4)
  real(8), intent(inout) :: y(4)
  integer, intent(in) :: nf, parallel, me
  integer, intent(inout) :: reqs(2)
  real(8), allocatable :: sbuf(:), rbuf(:)
  integer :: n, i, ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUSES_IGNORE = -1
  external :: MPI_Isend, MPI_Irecv, MPI_Waitall
  call MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE, ierr)
  if (parallel > 0) then
    n = 0
    n = n + nf
    allocate(sbuf(n), rbuf(n))
    call MPI_Irecv(rbuf, n, MPI_DOUBLE_PRECISION, me, 1, MPI_COMM_WORLD, reqs(1), ierr)
    do i = 1, n
      sbuf(i) = x(i)
    end do
    call MPI_Isend(sbuf, n, MPI_DOUBLE_PRECISION, me, 1, MPI_COMM_WORLD, reqs(2), ierr)
    call MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE, ierr)
    do i = 1, n
      y(i) = rbuf(i)
    end do
  end if
  call MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE, ierr)
end subroutine
"""


def _in_a_branch(state) -> bool:
    region = state.parent_graph
    while region is not region.sdfg:
        if isinstance(region, ConditionalBlock):
            return True
        region = region.parent_graph
    return False


def test_the_completing_wait_holds_the_buffers_posted_in_its_branch(tmp_path: Path):
    sdfg = build_sdfg(_SRC, tmp_path / "sdfg", name="held", entry="held").build()
    posted: set[str] = set()
    held: list[tuple[bool, set[str]]] = []
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, Isend):
                posted |= {e.data.data for e in state.in_edges_by_connector(node, "_buffer")}
            elif isinstance(node, Irecv):
                posted |= {e.data.data for e in state.out_edges_by_connector(node, "_buffer")}
            elif isinstance(node, Waitall):
                buffers = {e.data.data for e in state.in_edges(node) if e.dst_conn.startswith("_in_buffer")}
                held.append((_in_a_branch(state), buffers))
    assert len(posted) == 2
    assert [buffers for inside, buffers in held if inside] == [posted]
    # Before the posts, and behind the branch that sizes the buffers.
    assert [buffers for inside, buffers in held if not inside] == [set(), set()]
