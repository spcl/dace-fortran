# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Non-ignored MPI receive statuses and completed request handles retain their Fortran semantics."""

import re
from pathlib import Path

import numpy as np
import pytest

from tests._util import build_on_root, build_sdfg

WAIT_STATUS = """
subroutine wait_status(buf, req, status, me)
  implicit none
  real(8), intent(inout) :: buf(2)
  integer, intent(inout) :: req(1), status(6, 2)
  integer, intent(in) :: me
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  integer, parameter :: MPI_ANY_SOURCE = -1, MPI_ANY_TAG = -1
  external :: MPI_Send, MPI_Irecv, MPI_Wait
  status = -7
  if (me == 0) then
    call MPI_Send(buf, 2, MPI_DOUBLE_PRECISION, 1, 73, MPI_COMM_WORLD, ierr)
  else
    call MPI_Irecv(buf, 2, MPI_DOUBLE_PRECISION, MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, req(1), ierr)
    call MPI_Wait(req(1), status(:, 2), ierr)
  end if
end subroutine
"""

ELEMENT_WAIT_STATUS = """
subroutine element_wait_status(buf, req, status, me)
  implicit none
  real(8), intent(inout) :: buf(2)
  integer, intent(inout) :: req(1), status(6, 2)
  integer, intent(in) :: me
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  integer, parameter :: MPI_ANY_SOURCE = -1, MPI_ANY_TAG = -1
  external :: MPI_Send, MPI_Irecv, MPI_Wait
  status = -7
  if (me == 0) then
    call MPI_Send(buf, 2, MPI_DOUBLE_PRECISION, 1, 74, MPI_COMM_WORLD, ierr)
  else
    call MPI_Irecv(buf, 2, MPI_DOUBLE_PRECISION, MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, req(1), ierr)
    call MPI_Wait(req(1), status(1, 2), ierr)
  end if
end subroutine
"""


RECV_STATUS = """
subroutine recv_status(buf, status, me)
  implicit none
  real(8), intent(inout) :: buf(4)
  integer, intent(inout) :: status(6, 2)
  integer, intent(in) :: me
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  integer, parameter :: MPI_ANY_SOURCE = -1, MPI_ANY_TAG = -1
  external :: MPI_Send, MPI_Recv
  status = -7
  if (me == 0) then
    call MPI_Send(buf, 2, MPI_DOUBLE_PRECISION, 1, 83, MPI_COMM_WORLD, ierr)
  else
    call MPI_Recv(buf(3:4), 2, MPI_DOUBLE_PRECISION, MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, status(:, 2), ierr)
  end if
end subroutine
"""

WAITALL_STATUS = """
subroutine waitall_status(sbuf, rbuf, reqs, statuses, dst, src, nwait)
  implicit none
  real(8), intent(in) :: sbuf(2)
  real(8), intent(out) :: rbuf(2)
  integer, intent(inout) :: reqs(2), statuses(24)
  integer, intent(in) :: dst, src, nwait
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Isend, MPI_Irecv, MPI_Waitall
  statuses = -7
  call MPI_Irecv(rbuf, 2, MPI_DOUBLE_PRECISION, src, 91, MPI_COMM_WORLD, reqs(1), ierr)
  call MPI_Isend(sbuf, 2, MPI_DOUBLE_PRECISION, dst, 91, MPI_COMM_WORLD, reqs(2), ierr)
  call MPI_Waitall(nwait, reqs, statuses(7:24), ierr)
end subroutine
"""

WAITALL_ONE = """
subroutine waitall_one(sbuf, rbuf, reqs, statuses, dst, src)
  implicit none
  real(8), intent(in) :: sbuf(2)
  real(8), intent(out) :: rbuf(2)
  integer, intent(inout) :: reqs(2), statuses(6, 3)
  integer, intent(in) :: dst, src
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Isend, MPI_Irecv, MPI_Waitall
  statuses = -7
  call MPI_Irecv(rbuf, 2, MPI_DOUBLE_PRECISION, src, 101, MPI_COMM_WORLD, reqs(1), ierr)
  call MPI_Isend(sbuf, 2, MPI_DOUBLE_PRECISION, dst, 101, MPI_COMM_WORLD, reqs(2), ierr)
  call MPI_Waitall(1, reqs(1), statuses(:, 2), ierr)
  call MPI_Waitall(1, reqs(2), statuses(:, 3), ierr)
end subroutine
"""

PARTIAL_STATUS = """
subroutine partial_status(req, status)
  implicit none
  integer, intent(inout) :: req, status(6, 2)
  integer :: ierr
  external :: MPI_Wait
  call MPI_Wait(req, status(2:6, 2), ierr)
end subroutine
"""

BAD_RECV = """
subroutine bad_recv(buf, statuses, ncount, ierr)
  implicit none
  real(8), intent(inout) :: buf(1)
  integer, intent(inout) :: statuses(6, 2)
  integer, intent(in) :: ncount
  integer, intent(out) :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Recv
  statuses = -7
  call MPI_Recv(buf, ncount, MPI_DOUBLE_PRECISION, 0, 7, MPI_COMM_WORLD, statuses(:, 2), ierr)
end subroutine
"""


TRUNCATED_STATUS = """
subroutine truncated_recv(buf, statuses, me, ierr)
  implicit none
  real(8), intent(inout) :: buf(2)
  integer, intent(inout) :: statuses(6, 2)
  integer, intent(in) :: me
  integer, intent(out) :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Send, MPI_Recv
  statuses = -7
  if (me == 0) then
    call MPI_Send(buf, 2, MPI_DOUBLE_PRECISION, 1, 111, MPI_COMM_WORLD, ierr)
  else
    call MPI_Recv(buf, 1, MPI_DOUBLE_PRECISION, 0, 111, MPI_COMM_WORLD, statuses(:, 2), ierr)
  end if
end subroutine

subroutine truncated_wait(buf, req, statuses, me, ierr)
  implicit none
  real(8), intent(inout) :: buf(2)
  integer, intent(inout) :: req(1), statuses(6, 2)
  integer, intent(in) :: me
  integer, intent(out) :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Send, MPI_Irecv, MPI_Wait
  statuses = -7
  if (me == 0) then
    call MPI_Send(buf, 2, MPI_DOUBLE_PRECISION, 1, 111, MPI_COMM_WORLD, ierr)
  else
    call MPI_Irecv(buf, 1, MPI_DOUBLE_PRECISION, 0, 111, MPI_COMM_WORLD, req(1), ierr)
    call MPI_Wait(req(1), statuses(:, 2), ierr)
  end if
end subroutine
"""


BAD_ISEND = """
subroutine bad_isend(buf, reqs, ierr)
  implicit none
  real(8), intent(in) :: buf(1)
  integer, intent(inout) :: reqs(1)
  integer, intent(out) :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Isend
  call MPI_Isend(buf, 1, MPI_DOUBLE_PRECISION, 99, 7, MPI_COMM_WORLD, reqs(1), ierr)
end subroutine
"""


BAD_WAITALL = """
subroutine bad_waitall(reqs, statuses, nwait, ierr)
  implicit none
  integer, intent(inout) :: reqs(1), statuses(6, 3)
  integer, intent(in) :: nwait
  integer, intent(out) :: ierr
  external :: MPI_Waitall
  statuses = -7
  call MPI_Waitall(nwait, reqs, statuses(:, 2), ierr)
end subroutine
"""

IGNORED_STATUS_CONSTANTS = """
subroutine ignored_status_constants(reqs)
  implicit none
  integer, intent(inout) :: reqs(2)
  integer :: ierr
  integer, parameter :: MPI_STATUS_IGNORE = -1, MPI_STATUSES_IGNORE = 1
  external :: MPI_Wait, MPI_Waitall
  call MPI_Wait(reqs(1), MPI_STATUS_IGNORE, ierr)
  call MPI_Waitall(1, reqs(2), MPI_STATUSES_IGNORE, ierr)
end subroutine
"""


EMPTY_WAITALL = """
subroutine empty_waitall(reqs, statuses)
  implicit none
  integer, intent(inout) :: reqs(2), statuses(6)
  integer :: ierr
  integer, parameter :: MPI_STATUS_SIZE = 6
  external :: MPI_Waitall
  statuses = -7
  call MPI_Waitall(0, reqs, statuses, ierr)
end subroutine
"""


def build_source(src: str, tmp: Path, name: str):
    return build_sdfg(src, tmp / "sdfg", name=name, entry=name).build()


def test_status_section_cannot_drop_rows(tmp_path: Path):
    with pytest.raises(NotImplementedError, match="every row"):
        build_source(PARTIAL_STATUS, tmp_path, "partial_status")


def test_folded_status_sentinels_do_not_become_compiler_temporaries(tmp_path: Path):
    from dace_fortran.libraries.mpi import FortranWait, FortranWaitall

    sdfg = build_source(IGNORED_STATUS_CONSTANTS, tmp_path, "ignored_status_constants")
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, (FortranWait, FortranWaitall)):
            assert "_status" not in node.out_connectors


def test_waitall_one_is_not_lowered_to_wait(tmp_path: Path):
    from dace_fortran.libraries.mpi import FortranWait, FortranWaitall

    sdfg = build_source(WAITALL_ONE, tmp_path, "waitall_one")
    nodes = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, (FortranWait, FortranWaitall))]
    assert len(nodes) == 2
    assert all(isinstance(node, FortranWaitall) for node in nodes)
    sdfg.validate()


@pytest.mark.mpi
def test_wait_copies_receive_source_and_tag_to_status_section(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_source(WAIT_STATUS, tmp_path, "wait_status")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    buf = np.array([42.0, 43.0]) if rank == 0 else np.full(2, -9.0)
    req = np.full(1, -9, dtype=np.int32)
    status = np.full((6, 2), -8, dtype=np.int32, order="F")
    func(buf=buf, req=req, status=status, me=rank)
    np.testing.assert_array_equal(buf, [42.0, 43.0])
    if rank == 1:
        assert status[0, 1] == 0
        assert status[1, 1] == 73
        assert req[0] == 0
    np.testing.assert_array_equal(status[:, 0], np.full(6, -7, dtype=np.int32))


@pytest.mark.mpi
def test_wait_status_element_actual_starts_at_selected_column(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_source(ELEMENT_WAIT_STATUS, tmp_path, "element_wait_status")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    buf = np.array([42.0, 43.0]) if rank == 0 else np.full(2, -9.0)
    req = np.full(1, -9, dtype=np.int32)
    status = np.full((6, 2), -8, dtype=np.int32, order="F")
    func(buf=buf, req=req, status=status, me=rank)
    np.testing.assert_array_equal(buf, [42.0, 43.0])
    if rank == 1:
        assert status[0, 1] == 0
        assert status[1, 1] == 74
        assert req[0] == MPI.REQUEST_NULL.py2f()
    np.testing.assert_array_equal(status[:, 0], np.full(6, -7, dtype=np.int32))


@pytest.mark.mpi
def test_recv_copies_receive_source_and_tag_to_status_section(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_source(RECV_STATUS, tmp_path, "recv_status")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    buf = np.array([52.0, 53.0, -9.0, -9.0]) if rank == 0 else np.full(4, -9.0)
    status = np.full((6, 2), -8, dtype=np.int32, order="F")
    func(buf=buf, status=status, me=rank)
    want = np.array([52.0, 53.0, -9.0, -9.0]) if rank == 0 else np.array([-9.0, -9.0, 52.0, 53.0])
    np.testing.assert_array_equal(buf, want)
    if rank == 1:
        assert status[0, 1] == 0
        assert status[1, 1] == 83
    np.testing.assert_array_equal(status[:, 0], np.full(6, -7, dtype=np.int32))


def exchange_with_waitall(tmp_path: Path, source: str, name: str, runtime_count: bool):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_source(source, tmp_path, name)

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    sbuf = np.array([100 * rank + 1, 100 * rank + 2], dtype=np.float64)
    rbuf = np.full(2, -9.0)
    reqs = np.full(2, -9, dtype=np.int32)
    statuses = np.full(24, -8, dtype=np.int32) if runtime_count else np.full((6, 3), -8, dtype=np.int32, order="F")
    kwargs = dict(sbuf=sbuf, rbuf=rbuf, reqs=reqs, statuses=statuses, dst=1 - rank, src=1 - rank)
    if runtime_count:
        kwargs["nwait"] = 2
    func(**kwargs)
    np.testing.assert_array_equal(rbuf, [100 * (1 - rank) + 1, 100 * (1 - rank) + 2])
    if runtime_count:
        assert statuses[6] == 1 - rank
        assert statuses[7] == 91
        np.testing.assert_array_equal(statuses[:6], np.full(6, -7, dtype=np.int32))
        np.testing.assert_array_equal(statuses[18:], np.full(6, -7, dtype=np.int32))
    else:
        assert statuses[0, 1] == 1 - rank
        assert statuses[1, 1] == 101
        np.testing.assert_array_equal(statuses[:, 0], np.full(6, -7, dtype=np.int32))
    np.testing.assert_array_equal(reqs, np.full(2, MPI.REQUEST_NULL.py2f(), dtype=np.int32))


@pytest.mark.mpi
def test_waitall_copies_each_fortran_status_at_runtime_count(tmp_path: Path):
    exchange_with_waitall(tmp_path, WAITALL_STATUS, "waitall_status", runtime_count=True)


@pytest.mark.mpi
def test_waitall_one_keeps_waitall_and_copies_status_sections(tmp_path: Path):
    exchange_with_waitall(tmp_path, WAITALL_ONE, "waitall_one", runtime_count=False)


@pytest.mark.mpi
@pytest.mark.parametrize("entry", ["truncated_recv", "truncated_wait"])
def test_truncated_receive_preserves_completion_status_and_request(tmp_path: Path, entry: str):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_source(TRUNCATED_STATUS, tmp_path, entry)

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    buf = np.array([61.0, 62.0]) if rank == 0 else np.full(2, -9.0)
    req = np.full(1, -8, dtype=np.int32)
    statuses = np.full((6, 2), -8, dtype=np.int32, order="F")
    ierr = np.full(1, -9, dtype=np.int32)
    previous = comm.Get_errhandler()
    comm.Set_errhandler(MPI.ERRORS_RETURN)
    try:
        kwargs = dict(buf=buf, statuses=statuses, me=rank, ierr=ierr)
        if entry == "truncated_wait":
            kwargs["req"] = req
        func(**kwargs)
    finally:
        comm.Set_errhandler(previous)
    if rank == 1:
        assert ierr[0] == MPI.ERR_TRUNCATE
        assert statuses[0, 1] == 0
        assert statuses[1, 1] == 111
        if entry == "truncated_wait":
            assert req[0] == MPI.REQUEST_NULL.py2f()
    np.testing.assert_array_equal(statuses[:, 0], np.full(6, -7, dtype=np.int32))


@pytest.mark.mpi
def test_failed_receive_preserves_statuses_and_buffer(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2

    def build():
        return build_source(BAD_RECV, tmp_path, "bad_recv")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    buf = np.array([-9.0])
    statuses = np.full((6, 2), -8, dtype=np.int32, order="F")
    ierr = np.full(1, -9, dtype=np.int32)
    previous = comm.Get_errhandler()
    comm.Set_errhandler(MPI.ERRORS_RETURN)
    try:
        func(buf=buf, statuses=statuses, ncount=-1, ierr=ierr)
    finally:
        comm.Set_errhandler(previous)
    assert ierr[0] == MPI.ERR_COUNT
    np.testing.assert_array_equal(buf, [-9.0])
    np.testing.assert_array_equal(statuses, np.full((6, 2), -7, dtype=np.int32, order="F"))


def test_failed_nonblocking_post_converts_request_only_on_success(tmp_path: Path):
    sdfg = build_source(BAD_ISEND, tmp_path, "bad_isend")
    sdfg.expand_library_nodes()
    code = "\n".join(c.clean_code for c in sdfg.generate_code())
    # DaCe extended writes the array in the statement, DaCe through the connector pointing into it
    assert re.search(r"== MPI_SUCCESS\) (_f|reqs|\([^;=]*\breqs\b[^;=]*\))\[0\] = MPI_Request_c2f", code)


@pytest.mark.mpi
def test_failed_nonblocking_post_preserves_fortran_request(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2

    def build():
        return build_source(BAD_ISEND, tmp_path, "bad_isend")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    buf = np.array([1.0])
    reqs = np.full(1, -7, dtype=np.int32)
    ierr = np.full(1, -9, dtype=np.int32)
    previous = comm.Get_errhandler()
    comm.Set_errhandler(MPI.ERRORS_RETURN)
    try:
        func(buf=buf, reqs=reqs, ierr=ierr)
    finally:
        comm.Set_errhandler(previous)
    assert ierr[0] == MPI.ERR_RANK
    np.testing.assert_array_equal(reqs, [-7])


@pytest.mark.mpi
def test_waitall_non_status_error_preserves_statuses(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2

    def build():
        return build_source(BAD_WAITALL, tmp_path, "bad_waitall")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    reqs = np.full(1, MPI.REQUEST_NULL.py2f(), dtype=np.int32)
    statuses = np.full((6, 3), -8, dtype=np.int32, order="F")
    ierr = np.full(1, -9, dtype=np.int32)
    previous = comm.Get_errhandler()
    comm.Set_errhandler(MPI.ERRORS_RETURN)
    try:
        func(reqs=reqs, statuses=statuses, nwait=-1, ierr=ierr)
    finally:
        comm.Set_errhandler(previous)
    assert ierr[0] == MPI.ERR_ARG
    np.testing.assert_array_equal(reqs, [MPI.REQUEST_NULL.py2f()])
    np.testing.assert_array_equal(statuses[:, 1], np.full(6, -7, dtype=np.int32))

    np.testing.assert_array_equal(np.delete(statuses, 1, axis=1), np.full((6, 2), -7, dtype=np.int32))


@pytest.mark.mpi
def test_empty_waitall_preserves_requests_and_statuses(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_source(EMPTY_WAITALL, tmp_path, "empty_waitall")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    reqs = np.full(2, -9, dtype=np.int32)
    statuses = np.full(6, -8, dtype=np.int32)
    func(reqs=reqs, statuses=statuses)
    np.testing.assert_array_equal(reqs, [-9, -9])
    np.testing.assert_array_equal(statuses, np.full(6, -7, dtype=np.int32))
