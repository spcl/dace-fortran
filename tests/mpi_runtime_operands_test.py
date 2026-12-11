# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Runtime MPI handles, wildcards, indexed scalars, and nonzero request ranges."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_on_root, build_sdfg

VARIABLE_WILDCARDS = """
subroutine variable_wildcards(buf, me, ierr)
  implicit none
  real(8), intent(inout) :: buf(4)
  integer, intent(in) :: me
  integer, intent(out) :: ierr
  integer :: src, tag, req
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUS_IGNORE = -1
  integer, parameter :: MPI_ANY_SOURCE = -1, MPI_ANY_TAG = -1
  external :: MPI_Send, MPI_Irecv, MPI_Wait
  if (me == 0) then
    call MPI_Send(buf, 4, MPI_DOUBLE_PRECISION, 1, 42, MPI_COMM_WORLD, ierr)
  else
    src = MPI_ANY_SOURCE
    tag = MPI_ANY_TAG
    call MPI_Irecv(buf, 4, MPI_DOUBLE_PRECISION, src, tag, MPI_COMM_WORLD, req, ierr)
    call MPI_Wait(req, MPI_STATUS_IGNORE, ierr)
  end if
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

INDEXED_QUERY_AND_BCAST = """
subroutine indexed_query_and_bcast(buf, ranks, sizes, roots, comms, ierrs)
  implicit none
  real(8), intent(inout) :: buf(2)
  integer, intent(out) :: ranks(2), sizes(2), ierrs(2)
  integer, intent(inout) :: roots(2), comms(2)
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Comm_rank, MPI_Comm_size, MPI_Bcast
  comms(2) = MPI_COMM_WORLD
  roots(2) = 0
  call MPI_Comm_rank(comms(2), ranks(2), ierrs(2))
  call MPI_Comm_size(comms(2), sizes(2), ierrs(2))
  call MPI_Bcast(buf, 2, MPI_DOUBLE_PRECISION, roots(2), comms(2), ierrs(2))
end subroutine
"""

INDEXED_COUNT_EXCHANGE = """
subroutine indexed_count_exchange(sbuf, rbuf, counts, me)
  implicit none
  real(8), intent(in) :: sbuf(10)
  real(8), intent(inout) :: rbuf(10)
  integer, intent(inout) :: counts(2)
  integer, intent(in) :: me
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUS_IGNORE = -1
  external :: MPI_Send, MPI_Recv
  counts(1) = 9
  counts(2) = 3
  if (me == 0) then
    call MPI_Send(sbuf, counts(2), MPI_DOUBLE_PRECISION, 1, 52, MPI_COMM_WORLD, ierr)
  else
    call MPI_Recv(rbuf, counts(2), MPI_DOUBLE_PRECISION, 0, 52, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
  end if
end subroutine
"""

IN_PLACE_ALLREDUCE = """
subroutine in_place_allreduce(buf)
  implicit none
  integer, intent(inout) :: buf(2)
  integer :: ierr, MPI_IN_PLACE, MPI_SUM
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_INTEGER = 7
  external :: MPI_Allreduce
  MPI_SUM = 3
  call MPI_Allreduce(MPI_IN_PLACE, buf, 2, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, ierr)
end subroutine
"""

ORDINARY_IN_PLACE_SUBSTRING = """
subroutine ordinary_in_place_substring(not_mpi_in_place_data, reduced, ierr)
  implicit none
  real(8), intent(in) :: not_mpi_in_place_data(2)
  real(8), intent(out) :: reduced(2)
  integer, intent(out) :: ierr
  integer :: mpi_sum
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Allreduce
  mpi_sum = 3
  call MPI_Allreduce(not_mpi_in_place_data, reduced, 2, MPI_DOUBLE_PRECISION, mpi_sum, MPI_COMM_WORLD, ierr)
end subroutine
"""


BCAST_ERROR = """
subroutine bcast_error(buf, ierr)
  implicit none
  real(8), intent(inout) :: buf(2)
  integer, intent(out) :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Bcast
  call MPI_Bcast(buf, 2, MPI_DOUBLE_PRECISION, 2, MPI_COMM_WORLD, ierr)
end subroutine
"""

BARRIER_WITHOUT_IERR = """
subroutine barrier_without_ierr()
  implicit none
  integer, parameter :: MPI_COMM_WORLD = 0
  external :: MPI_Barrier
  call MPI_Barrier(MPI_COMM_WORLD)
end subroutine
"""

COMM_SELF_COPY = """
subroutine comm_self_copy(subrank, subsize)
  implicit none
  integer, intent(out) :: subrank, subsize
  integer :: ierr, mpi_comm_world_copy
  integer, parameter :: MPI_COMM_SELF = 1
  external :: MPI_Comm_rank, MPI_Comm_size
  mpi_comm_world_copy = MPI_COMM_SELF
  call MPI_Comm_rank(mpi_comm_world_copy, subrank, ierr)
  call MPI_Comm_size(mpi_comm_world_copy, subsize, ierr)
end subroutine
"""


MATCH_SIZE_EXCHANGE = """
subroutine match_size_exchange(sbuf, rbuf, dtype, me, ierr)
  implicit none
  real(8), intent(in) :: sbuf(2)
  real(8), intent(out) :: rbuf(2)
  integer, intent(in) :: dtype, me
  integer, intent(out) :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_STATUS_IGNORE = -1
  external :: MPI_Send, MPI_Recv
  if (me == 0) then
    call MPI_Send(sbuf, 2, dtype, 1, 53, MPI_COMM_WORLD, ierr)
  else
    call MPI_Recv(rbuf, 2, dtype, 0, 53, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
  end if
end subroutine
"""


def build_source(src: str, tmp: Path, name: str):
    return build_sdfg(src, tmp / "sdfg", name=name, entry=name).build()


def test_in_place_is_not_treated_as_an_ordinary_integer_buffer(tmp_path: Path):
    with pytest.raises(RuntimeError, match="MPI_IN_PLACE"):
        build_source(IN_PLACE_ALLREDUCE, tmp_path, "in_place_allreduce")


def test_ordinary_buffer_name_containing_mpi_in_place_is_accepted(tmp_path: Path):
    sdfg = build_source(ORDINARY_IN_PLACE_SUBSTRING, tmp_path, "ordinary_in_place_substring")
    sdfg.validate()


def test_legacy_call_without_ierr_is_rejected(tmp_path: Path):
    with pytest.raises(RuntimeError, match="including ierr"):
        build_source(BARRIER_WITHOUT_IERR, tmp_path, "barrier_without_ierr")


def test_waitall_uses_the_actual_request_range(tmp_path: Path):
    from dace.sdfg.nodes import Tasklet

    sdfg = build_source(OFFSET_WAITALL, tmp_path, "offset_waitall")
    converters = [
        (n, p)
        for n, p in sdfg.all_nodes_recursive()
        if isinstance(n, Tasklet) and "MPI_Request_f2c" in n.code.as_string
    ]
    assert len(converters) == 1
    node, state = converters[0]
    (edge,) = list(state.in_edges(node))
    assert int(edge.data.subset.min_element()[0]) == 1
    assert int(edge.data.subset.num_elements_exact()) == 2
    copybacks = [
        n.code.as_string
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, Tasklet) and "MPI_Request_c2f(_r[__i])" in n.code.as_string
    ]
    assert len(copybacks) == 1
    assert "MPI_REQUEST_NULL" not in copybacks[0].upper()
    sdfg.validate()


def test_runtime_wildcards_use_mpi_constants_not_extraction_values(tmp_path: Path):
    from dace.sdfg.nodes import Tasklet

    sdfg = build_source(VARIABLE_WILDCARDS, tmp_path, "variable_wildcards")
    code = "\n".join(n.code.as_string for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Tasklet))
    assert "MPI_ANY_SOURCE" in code
    assert "MPI_ANY_TAG" in code
    sdfg.validate()


def test_indexed_query_roots_and_communicators_use_the_selected_element(tmp_path: Path):
    from dace.libraries.comm.nodes.comm_rank import CommRank
    from dace.libraries.comm.nodes.comm_size import CommSize
    from dace.sdfg.nodes import Tasklet

    sdfg = build_source(INDEXED_QUERY_AND_BCAST, tmp_path, "indexed_query_and_bcast")
    for cls, connector in ((CommRank, "_rank"), (CommSize, "_size")):
        node = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, cls))
        state = next(p for n, p in sdfg.all_nodes_recursive() if n is node)
        edges = [e for e in state.all_edges(node) if connector in (e.src_conn, e.dst_conn)]
        assert len(edges) == 1
        assert "[1]" in str(edges[0].data).replace(" ", "")
    converters = [
        (node, state)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, Tasklet) and node.label.startswith("_mpi_root_c2c_")
    ]
    assert len(converters) == 1
    node, state = converters[0]
    (edge,) = list(state.in_edges(node))
    assert "[1]" in str(edge.data).replace(" ", "")
    assert "MPI_ROOT" in node.code.as_string
    sdfg.validate()


def test_indexed_count_limits_the_message_to_the_selected_element(tmp_path: Path):
    from dace.libraries.comm.nodes.send import Send

    sdfg = build_source(INDEXED_COUNT_EXCHANGE, tmp_path, "indexed_count_exchange")
    send = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Send))
    state = next(p for n, p in sdfg.all_nodes_recursive() if n is send)
    edge = next(e for e in state.in_edges(send) if e.dst_conn == "_buffer")
    assert str(edge.data.subset) != "0:9"
    assert "__mpi_count" in str(edge.data.subset)
    sdfg.validate()


@pytest.mark.mpi
def test_indexed_count_sends_only_three_elements(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_source(INDEXED_COUNT_EXCHANGE, tmp_path, "indexed_count_exchange")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    sbuf = np.arange(10, dtype=np.float64)
    rbuf = np.full(10, -7.0)
    counts = np.full(2, -9, dtype=np.int32)
    func(sbuf=sbuf, rbuf=rbuf, counts=counts, me=rank)
    if rank == 1:
        np.testing.assert_array_equal(rbuf[:3], [0.0, 1.0, 2.0])
        np.testing.assert_array_equal(rbuf[3:], np.full(7, -7.0))


def test_type_match_size_real8_is_an_accepted_double_datatype(tmp_path: Path):
    from dace.sdfg.nodes import Tasklet

    sdfg = build_source(MATCH_SIZE_EXCHANGE, tmp_path, "match_size_exchange")
    guards = [
        n.code.as_string
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, Tasklet) and "datatype does not match buffer element type double" in n.code.as_string
    ]
    assert len(guards) == 2
    assert all("MPI_REAL8" in guard for guard in guards)
    sdfg.validate()


@pytest.mark.mpi
def test_type_match_size_real8_exchange(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_source(MATCH_SIZE_EXCHANGE, tmp_path, "match_size_exchange")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    dtype = np.array(MPI.Datatype.Match_size(MPI.TYPECLASS_REAL, 8).py2f(), dtype=np.int32)
    sbuf = np.array([41.0, 42.0])
    rbuf = np.full(2, -7.0)
    ierr = np.full(1, -9, dtype=np.int32)
    func(sbuf=sbuf, rbuf=rbuf, dtype=dtype, me=rank, ierr=ierr)
    if rank == 1:
        np.testing.assert_array_equal(rbuf, sbuf)
    assert ierr[0] == MPI.SUCCESS


@pytest.mark.mpi
def test_variable_wildcards_receive_the_sent_values(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_source(VARIABLE_WILDCARDS, tmp_path, "variable_wildcards")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    buf = np.arange(10, 14, dtype=np.float64) if rank == 0 else np.full(4, -7.0)
    ierr = np.full(1, -9, dtype=np.int32)
    func(buf=buf, me=rank, ierr=ierr)
    np.testing.assert_array_equal(buf, np.arange(10, 14, dtype=np.float64))
    assert ierr[0] == MPI.SUCCESS


@pytest.mark.mpi
def test_waitall_completes_slots_two_and_three_only(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_source(OFFSET_WAITALL, tmp_path, "offset_waitall")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    sbuf = np.arange(100 * rank, 100 * rank + 4, dtype=np.float64)
    rbuf = np.full(4, -7.0)
    reqs = np.full(3, -9, dtype=np.int32)
    ierr = np.full(1, -9, dtype=np.int32)
    func(sbuf=sbuf, rbuf=rbuf, reqs=reqs, dst=1 - rank, src=1 - rank, ierr=ierr)
    np.testing.assert_array_equal(rbuf, np.arange(100 * (1 - rank), 100 * (1 - rank) + 4, dtype=np.float64))
    assert ierr[0] == MPI.SUCCESS
    assert reqs[0] == -9
    np.testing.assert_array_equal(reqs[1:], np.full(2, MPI.REQUEST_NULL.py2f(), dtype=np.int32))


@pytest.mark.mpi
def test_indexed_queries_and_root_broadcast_on_every_rank(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    assert size >= 2

    def build():
        return build_source(INDEXED_QUERY_AND_BCAST, tmp_path, "indexed_query_and_bcast")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    buf = np.array([42.0, 43.0]) if rank == 0 else np.full(2, -7.0)
    ranks = np.full(2, -9, dtype=np.int32)
    sizes = np.full(2, -9, dtype=np.int32)
    roots = np.full(2, -8, dtype=np.int32)
    comms = np.full(2, -8, dtype=np.int32)
    ierrs = np.full(2, -9, dtype=np.int32)
    func(buf=buf, ranks=ranks, sizes=sizes, roots=roots, comms=comms, ierrs=ierrs)
    np.testing.assert_array_equal(buf, [42.0, 43.0])
    assert ranks[0] == -9 and ranks[1] == rank
    assert sizes[0] == -9 and sizes[1] == size
    assert roots[0] == -8 and roots[1] == 0
    np.testing.assert_array_equal(ierrs, [-9, MPI.SUCCESS])


@pytest.mark.mpi
def test_mpi_failure_returns_the_actual_error_code(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2

    def build():
        return build_source(BCAST_ERROR, tmp_path, "bcast_error")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    buf = np.array([42.0, 43.0])
    ierr = np.full(1, -9, dtype=np.int32)
    previous = comm.Get_errhandler()
    comm.Set_errhandler(MPI.ERRORS_RETURN)
    try:
        func(buf=buf, ierr=ierr)
    finally:
        comm.Set_errhandler(previous)
    assert ierr[0] == MPI.ERR_ROOT


@pytest.mark.mpi
def test_world_name_inside_user_variable_does_not_change_communicator(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() >= 2

    def build():
        return build_source(COMM_SELF_COPY, tmp_path, "comm_self_copy")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    subrank = np.full(1, -9, dtype=np.int32)
    subsize = np.full(1, -9, dtype=np.int32)
    func(subrank=subrank, subsize=subsize)
    np.testing.assert_array_equal(subrank, [0])
    np.testing.assert_array_equal(subsize, [1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
