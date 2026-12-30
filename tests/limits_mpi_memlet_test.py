# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limits of MPI buffer operands: counts read from data, views, request-wise holds, communicator elements."""

from pathlib import Path

import dace
import pytest
from dace.libraries.comm.nodes.wait import Wait
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion

from dace_fortran.array_placement import MpiPost, MpiWait, drop_holds_outside_sizing
from tests._util import build_sdfg

HEAD = """
  implicit none
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUS_IGNORE = -1
  integer, parameter :: MPI_STATUSES_IGNORE = -1
  integer :: ierr, req
  external :: MPI_Send, MPI_Isend, MPI_Irecv, MPI_Wait, MPI_Waitall, MPI_Gather, MPI_Alltoall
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


def sized_in_a_branch(wait_request: str) -> tuple[dace.SDFG, Wait, list[MpiPost], dict]:
    """``sbuf(m)`` is sized and sent with request ``sent`` in a branch, which waits on ``wait_request``; a later wait
    outside the branch holds it too."""
    sdfg = dace.SDFG("sized")
    sdfg.add_symbol("m", dace.int32)
    sdfg.add_array("sbuf", ["m"], dace.float64, transient=True)
    branch = ConditionalBlock("if_parallel", sdfg=sdfg, parent=sdfg)
    sdfg.add_node(branch, is_start_block=True)
    arm = ControlFlowRegion("arm", sdfg=sdfg, parent=branch)
    branch.add_branch(dace.properties.CodeBlock("m > 0"), arm)
    sizing = arm.add_state("sizing", is_start_block=True)
    inside = arm.add_state("inside")
    arm.add_edge(sizing, inside, dace.InterstateEdge(assignments={"m": "8"}))
    outside = sdfg.add_state("outside")
    sdfg.add_edge(branch, outside, dace.InterstateEdge())
    posts = [MpiPost("sbuf", "sent", "0")]
    waits = {}
    held = []
    for state, request in ((inside, wait_request), (outside, "sent")):
        wait = Wait(f"wait_{state.label}")
        wait.add_in_connector("_in_buffer0")
        wait.add_out_connector("_out_buffer0")
        state.add_edge(state.add_access("sbuf"), None, wait, "_in_buffer0", dace.Memlet("sbuf[0:m]"))
        state.add_edge(wait, "_out_buffer0", state.add_access("sbuf"), None, dace.Memlet("sbuf[0:m]"))
        waits[wait] = MpiWait(request, "0", "1", False, tuple(posts))
        held.append(wait)
    return sdfg, held[1], posts, waits


# Reproducer (never remove): a wait on another request counted as completing the send, array_placement.py
def test_a_wait_on_another_request_does_not_keep_a_sized_buffer():
    sdfg, _, posts, waits = sized_in_a_branch("received")

    with pytest.raises(NotImplementedError, match="known to complete"):
        drop_holds_outside_sizing(sdfg, posts, waits)


def test_a_wait_on_the_request_keeps_a_sized_buffer():
    sdfg, outer_wait, posts, waits = sized_in_a_branch("sent")

    drop_holds_outside_sizing(sdfg, posts, waits)

    assert "_in_buffer0" not in outer_wait.in_connectors


SENT_TWICE = """
subroutine k(counts, parallel){head}  integer, intent(in) :: counts(2), parallel
  integer :: first, second, m
  real(8), allocatable :: sbuf(:)
  if (parallel > 0) then
    m = counts(1)
    allocate(sbuf(m))
    sbuf = 1.0d0
    call MPI_Isend(sbuf, m, MPI_DOUBLE_PRECISION, 0, 1, MPI_COMM_WORLD, first, ierr)
    call MPI_Wait(first, MPI_STATUS_IGNORE, ierr)
    call MPI_Isend(sbuf, m, MPI_DOUBLE_PRECISION, 0, 2, MPI_COMM_WORLD, {request}, ierr)
  end if
  call MPI_Wait({request}, MPI_STATUS_IGNORE, ierr)
end subroutine
"""


# Reproducer (never remove): the wait of the first send counted for the second one on the same request, and the buffer
# was freed while MPI sent it, builder/emit_library.py
@pytest.mark.parametrize("request_name", ["first", "second"])
def test_a_second_send_of_a_sized_buffer_completed_outside_its_branch_is_refused(tmp_path: Path, request_name):
    with pytest.raises(NotImplementedError, match="known to complete"):
        build(tmp_path, SENT_TWICE.format(head=HEAD, request=request_name))


ICON_REQUEST_COPY = """
subroutine k(r, counts, parallel){head}  real(8), intent(inout) :: r(8)
  integer, intent(in) :: counts(2), parallel
  integer :: sent, m, requests(2)
  real(8), allocatable :: sbuf(:)
  if (parallel > 0) then
    m = counts(1)
    allocate(sbuf(m))
    sbuf = 1.0d0
    call MPI_Isend(sbuf, m, MPI_DOUBLE_PRECISION, 0, 1, MPI_COMM_WORLD, sent, ierr)
    requests(1) = sent
    call MPI_Waitall(1, requests, MPI_STATUSES_IGNORE, ierr)
  end if
  if (parallel > 0) then
    call MPI_Irecv(r, 8, MPI_DOUBLE_PRECISION, 0, 1, MPI_COMM_WORLD, req, ierr)
    call MPI_Wait(req, MPI_STATUS_IGNORE, ierr)
  end if
end subroutine
"""


# Reproducer (never remove): a wait on a copy of the request handle counted as another request, array_placement.py
def test_a_wait_on_a_copy_of_the_request_keeps_a_sized_buffer(tmp_path: Path):
    sdfg = build(tmp_path, ICON_REQUEST_COPY.format(head=HEAD))

    sizes = {str(s) for s in sdfg.arrays["sbuf"].free_symbols}
    sized_in = [
        block
        for block in sdfg.all_control_flow_blocks()
        if isinstance(block, ConditionalBlock)
        and any(edge.data.assignments.keys() & sizes for edge in block.all_interstate_edges())
    ]
    assert sized_in, "sbuf is not sized inside a branch, so the wait after it proves nothing"
