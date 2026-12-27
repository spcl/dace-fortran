# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""MPI operands: byte counts and read statuses are refused, element actuals, reversed sections and waits on part of a
request array move the elements Fortran names."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_on_root, build_sdfg

BYTE_SEND = """
subroutine byte_send(buf)
  implicit none
  real(8), intent(in) :: buf(8)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_BYTE = 1
  external :: MPI_Send
  call MPI_Send(buf, 8, MPI_BYTE, 0, 42, MPI_COMM_WORLD, ierr)
end subroutine
"""

STATUS_ARGUMENT = """
subroutine status_argument(req, status)
  implicit none
  integer, intent(inout) :: req, status(6, 2)
  integer :: ierr
  external :: MPI_Wait
  call MPI_Wait(req, status(1:6, 2), ierr)
end subroutine
"""

STATUS_READ = """
subroutine status_read(buf, source)
  implicit none
  real(8), intent(inout) :: buf(4)
  integer, intent(out) :: source
  integer :: status(6), ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Recv
  call MPI_Recv(buf, 4, MPI_DOUBLE_PRECISION, 0, 42, MPI_COMM_WORLD, status, ierr)
  source = status(1)
end subroutine
"""

OFFSET_WAITALL = """
subroutine offset_waitall(sbuf, rbuf, reqs, dst, src, ierr)
  implicit none
  real(8), intent(in) :: sbuf(4)
  real(8), intent(out) :: rbuf(4)
  integer, intent(inout) :: reqs(3)
  integer, intent(in) :: dst, src
  integer, intent(out) :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUSES_IGNORE = -1
  external :: MPI_Isend, MPI_Irecv, MPI_Waitall
  call MPI_Irecv(rbuf, 4, MPI_DOUBLE_PRECISION, src, 42, MPI_COMM_WORLD, reqs(2), ierr)
  call MPI_Isend(sbuf, 4, MPI_DOUBLE_PRECISION, dst, 42, MPI_COMM_WORLD, reqs(3), ierr)
  call MPI_Waitall(2, reqs(2), MPI_STATUSES_IGNORE, ierr)
end subroutine
"""

# A rank sends to itself. The element actual ``a(2, 2)`` passes six elements in array element order, across a column.
UNALIGNED_ELEMENT = """
subroutine unaligned_element(a, b, me)
  implicit none
  real(8), intent(in) :: a(4, 4)
  real(8), intent(inout) :: b(6)
  integer, intent(in) :: me
  integer :: req, ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUS_IGNORE = -1
  external :: MPI_Irecv, MPI_Send, MPI_Wait
  call MPI_Irecv(b, 6, MPI_DOUBLE_PRECISION, me, 7, MPI_COMM_WORLD, req, ierr)
  call MPI_Send(a(2, 2), 6, MPI_DOUBLE_PRECISION, me, 7, MPI_COMM_WORLD, ierr)
  call MPI_Wait(req, MPI_STATUS_IGNORE, ierr)
end subroutine
"""

# A rank sends to itself: reversed sections on the send and on the receive side.
REVERSED_SECTIONS = """
subroutine reversed_sections(a, b, c, d, me)
  implicit none
  real(8), intent(in) :: a(5, 1), c(3)
  real(8), intent(inout) :: b(3), d(5, 1)
  integer, intent(in) :: me
  integer :: req, ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUS_IGNORE = -1
  external :: MPI_Irecv, MPI_Isend, MPI_Send, MPI_Recv, MPI_Wait
  call MPI_Irecv(b, 3, MPI_DOUBLE_PRECISION, me, 8, MPI_COMM_WORLD, req, ierr)
  call MPI_Send(a(5:1:-2, 1), 3, MPI_DOUBLE_PRECISION, me, 8, MPI_COMM_WORLD, ierr)
  call MPI_Wait(req, MPI_STATUS_IGNORE, ierr)
  call MPI_Isend(c, 3, MPI_DOUBLE_PRECISION, me, 9, MPI_COMM_WORLD, req, ierr)
  call MPI_Recv(d(5:1:-2, 1), 3, MPI_DOUBLE_PRECISION, me, 9, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
  call MPI_Wait(req, MPI_STATUS_IGNORE, ierr)
end subroutine
"""


def _build(src: str, tmp: Path, name: str):
    return build_sdfg(src, tmp / "sdfg", name=name, entry=name).build()


@pytest.mark.parametrize(
    ("src", "name", "match"),
    [
        (BYTE_SEND, "byte_send", "MPI_BYTE is unsupported"),
        (STATUS_ARGUMENT, "status_argument", "reads the status"),
        (STATUS_READ, "status_read", "reads the status"),
    ],
)
def test_operand_that_cannot_be_lowered_is_refused(tmp_path: Path, src: str, name: str, match: str):
    with pytest.raises(NotImplementedError, match=match):
        _build(src, tmp_path, name)


def test_waitall_converts_the_named_part_of_the_request_array(tmp_path: Path):
    from dace.sdfg.nodes import Tasklet

    sdfg = _build(OFFSET_WAITALL, tmp_path, "offset_waitall")
    [(node, state)] = [
        (n, p)
        for n, p in sdfg.all_nodes_recursive()
        if isinstance(n, Tasklet) and "MPI_Request_f2c" in n.code.as_string
    ]
    (edge,) = state.in_edges(node)
    assert int(edge.data.subset.min_element()[0]) == 1
    assert int(edge.data.subset.num_elements()) == 2
    sdfg.validate()


def _run_on_self(tmp_path: Path, src: str, name: str, **arrays: np.ndarray):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    sdfg = build_on_root(comm, lambda: _build(src, tmp_path, name), broadcast=False)
    func = utils.distributed_compile(sdfg, comm)
    func(me=comm.Get_rank(), **arrays)


@pytest.mark.mpi
def test_element_actual_across_a_column_sends_array_element_order(tmp_path: Path):
    a = np.arange(16.0).reshape((4, 4), order="F").copy(order="F")
    b = np.full(6, -1.0)
    _run_on_self(tmp_path, UNALIGNED_ELEMENT, "unaligned_element", a=a, b=b)
    np.testing.assert_array_equal(b, a.ravel(order="F")[5:11])


@pytest.mark.mpi
def test_reversed_sections_move_the_selected_elements(tmp_path: Path):
    a = np.arange(1.0, 6.0).reshape((5, 1)).copy(order="F")
    b = np.full(3, -1.0)
    c = np.array([10.0, 20.0, 30.0])
    d = np.full((5, 1), -1.0, order="F")
    _run_on_self(tmp_path, REVERSED_SECTIONS, "reversed_sections", a=a, b=b, c=c, d=d)
    np.testing.assert_array_equal(b, [5.0, 3.0, 1.0])
    np.testing.assert_array_equal(d[:, 0], [30.0, -1.0, 20.0, -1.0, 10.0])
