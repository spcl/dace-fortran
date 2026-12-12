# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Explicit MPI counts and datatypes, including padded buffers and sequence association."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_on_root, build_sdfg

SECTION_EXCHANGE = """
subroutine section_exchange(sbuf, rbuf, reqs, me)
  implicit none
  real(8), intent(inout) :: sbuf(10), rbuf(10)
  integer, intent(in) :: me
  integer, intent(inout) :: reqs(2)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUS_IGNORE = -1
  integer, parameter :: MPI_ANY_SOURCE = -1, MPI_ANY_TAG = -1
  external :: MPI_Isend, MPI_Irecv, MPI_Wait
  call MPI_Irecv(rbuf(3:8), 3, MPI_DOUBLE_PRECISION, MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, reqs(1), ierr)
  call MPI_Isend(sbuf(5:10), 3, MPI_DOUBLE_PRECISION, 1 - me, 42, MPI_COMM_WORLD, reqs(2), ierr)
  call MPI_Wait(reqs(1), MPI_STATUS_IGNORE, ierr)
  call MPI_Wait(reqs(2), MPI_STATUS_IGNORE, ierr)
end subroutine
"""

WHOLE_EXCHANGE = """
subroutine whole_exchange(sbuf, rbuf, reqs, me, n)
  implicit none
  real(8), intent(in) :: sbuf(6)
  real(8), intent(inout) :: rbuf(6)
  integer, intent(inout) :: reqs(2)
  integer, intent(in) :: me, n
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUS_IGNORE = -1
  external :: MPI_Isend, MPI_Irecv, MPI_Wait
  call MPI_Irecv(rbuf, n, MPI_DOUBLE_PRECISION, 1 - me, 43, MPI_COMM_WORLD, reqs(1), ierr)
  call MPI_Isend(sbuf, n, MPI_DOUBLE_PRECISION, 1 - me, 43, MPI_COMM_WORLD, reqs(2), ierr)
  call MPI_Wait(reqs(1), MPI_STATUS_IGNORE, ierr)
  call MPI_Wait(reqs(2), MPI_STATUS_IGNORE, ierr)
end subroutine
"""

PADDED_COLLECTIVES = """
subroutine padded_collectives(asend, arecv, gsend, grecv)
  implicit none
  real(8), intent(in) :: asend(6), gsend(3)
  real(8), intent(out) :: arecv(6), grecv(6)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Alltoall, MPI_Gather
  call MPI_Alltoall(asend, 2, MPI_DOUBLE_PRECISION, arecv, 2, MPI_DOUBLE_PRECISION, MPI_COMM_WORLD, ierr)
  call MPI_Gather(gsend, 2, MPI_DOUBLE_PRECISION, grecv, 2, MPI_DOUBLE_PRECISION, 0, MPI_COMM_WORLD, ierr)
end subroutine
"""

ELEMENT_COLLECTIVES = """
subroutine element_collectives(values, reduced, matrix)
  implicit none
  real(8), intent(inout) :: values(4), matrix(2, 2)
  real(8), intent(out) :: reduced(2)
  integer :: ierr, mpi_sum
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Bcast, MPI_Allreduce
  mpi_sum = 3
  call MPI_Bcast(values(2), 1, MPI_DOUBLE_PRECISION, 0, MPI_COMM_WORLD, ierr)
  call MPI_Allreduce(values(3), reduced(2), 1, MPI_DOUBLE_PRECISION, mpi_sum, MPI_COMM_WORLD, ierr)
  call MPI_Bcast(matrix, 4, MPI_DOUBLE_PRECISION, 0, MPI_COMM_WORLD, ierr)
end subroutine
"""


UNALIGNED_ELEMENT = """
subroutine unaligned_element(buf)
  implicit none
  real(8), intent(in) :: buf(4, 4)
  integer :: ierr, req
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Isend
  call MPI_Isend(buf(1, 2), 3, MPI_DOUBLE_PRECISION, 0, 42, MPI_COMM_WORLD, req, ierr)
end subroutine
"""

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


ZERO_SCALAR_BCAST = """
subroutine zero_scalar_bcast(buf, ierr)
  implicit none
  real(8), intent(inout) :: buf
  integer, intent(out) :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Bcast
  call MPI_Bcast(buf, 0, MPI_DOUBLE_PRECISION, 0, MPI_COMM_WORLD, ierr)
end subroutine
"""

ZERO_SCALAR_COLLECTIVES = """
subroutine zero_scalar_collectives(buf, reduced, count, ierrs)
  implicit none
  real(8), intent(inout) :: buf, reduced
  integer, intent(in) :: count
  integer, intent(out) :: ierrs(3)
  integer :: mpi_sum
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Bcast, MPI_Allreduce, MPI_Reduce
  mpi_sum = 3
  call MPI_Bcast(buf, count, MPI_DOUBLE_PRECISION, 0, MPI_COMM_WORLD, ierrs(1))
  call MPI_Allreduce(buf, reduced, count, MPI_DOUBLE_PRECISION, mpi_sum, MPI_COMM_WORLD, ierrs(2))
  call MPI_Reduce(buf, reduced, count, MPI_DOUBLE_PRECISION, mpi_sum, 0, MPI_COMM_WORLD, ierrs(3))
end subroutine
"""


ZERO_SCALAR_EXCHANGE = """
subroutine zero_scalar_exchange(buf, me, count, ierr)
  implicit none
  real(8), intent(inout) :: buf
  integer, intent(in) :: me, count
  integer, intent(out) :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUS_IGNORE = -1
  external :: MPI_Send, MPI_Recv
  if (me == 0) then
    call MPI_Send(buf, count, MPI_DOUBLE_PRECISION, 1, 54, MPI_COMM_WORLD, ierr)
  else
    call MPI_Recv(buf, count, MPI_DOUBLE_PRECISION, 0, 54, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
  end if
end subroutine
"""


def build_source(src: str, tmp: Path, name: str):
    return build_sdfg(src, tmp / "sdfg", name=name, entry=name).build()


def test_section_count_limits_each_endpoint_to_three_elements(tmp_path: Path):
    from dace.libraries.comm.nodes.irecv import Irecv
    from dace.libraries.comm.nodes.isend import Isend

    sdfg = build_source(SECTION_EXCHANGE, tmp_path, "section_exchange")
    endpoints = [(n, p) for n, p in sdfg.all_nodes_recursive() if isinstance(n, (Isend, Irecv))]
    assert len(endpoints) == 2
    sizes = []
    for node, parent in endpoints:
        edges = [e for e in parent.all_edges(node) if "_buffer" in (e.src_conn, e.dst_conn)]
        assert len(edges) == 1
        sizes.append(int(edges[0].data.subset.num_elements_exact()))
    assert sorted(sizes) == [3, 3]
    sdfg.validate()


def test_unaligned_sequence_association_fails_explicitly(tmp_path: Path):
    with pytest.raises(NotImplementedError, match=r"count 3.*whole.*4"):
        build_source(UNALIGNED_ELEMENT, tmp_path, "unaligned_element")


def test_byte_datatype_is_not_reinterpreted_as_element_count(tmp_path: Path):
    with pytest.raises(NotImplementedError, match=r"MPI_BYTE.*unsupported"):
        build_source(BYTE_SEND, tmp_path, "byte_send")


def test_padded_collective_nodes_keep_explicit_send_and_receive_counts(tmp_path: Path):
    from dace.libraries.comm.nodes.alltoall import Alltoall
    from dace.libraries.comm.nodes.gather import Gather

    sdfg = build_source(PADDED_COLLECTIVES, tmp_path, "padded_collectives")
    for cls in (Alltoall, Gather):
        nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, cls)]
        assert len(nodes) == 1
        assert {"_sendcount", "_recvcount"} <= set(nodes[0].in_connectors)
    sdfg.validate()


def test_zero_count_scalar_buffers_pass_zero_to_each_collective(tmp_path: Path):
    from dace.sdfg.nodes import Tasklet

    literal = build_source(ZERO_SCALAR_BCAST, tmp_path / "literal", "zero_scalar_bcast")
    literal.expand_library_nodes()
    literal_codes = [
        n.code.as_string
        for n, _ in literal.all_nodes_recursive()
        if isinstance(n, Tasklet) and "MPI_Bcast" in n.code.as_string
    ]
    assert len(literal_codes) == 1 and "int(_count)" in literal_codes[0]

    sdfg = build_source(ZERO_SCALAR_COLLECTIVES, tmp_path / "dynamic", "zero_scalar_collectives")
    sdfg.expand_library_nodes()
    for operation in ("MPI_Bcast", "MPI_Allreduce", "MPI_Reduce"):
        codes = [
            n.code.as_string
            for n, _ in sdfg.all_nodes_recursive()
            if isinstance(n, Tasklet) and operation in n.code.as_string
        ]
        assert len(codes) == 1 and "int(_count)" in codes[0]
    sdfg.validate()

    exchange = build_source(ZERO_SCALAR_EXCHANGE, tmp_path / "exchange", "zero_scalar_exchange")
    exchange.expand_library_nodes()
    for operation in ("MPI_Send", "MPI_Recv"):
        codes = [
            n.code.as_string
            for n, _ in exchange.all_nodes_recursive()
            if isinstance(n, Tasklet) and operation in n.code.as_string
        ]
        assert len(codes) == 1 and "int(_count)" in codes[0]
    exchange.validate()


@pytest.mark.mpi
def test_zero_count_scalar_exchange_leaves_the_buffer_unchanged(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_source(ZERO_SCALAR_EXCHANGE, tmp_path, "zero_scalar_exchange")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    buf = np.array([100.0 + rank])
    ierr = np.full(1, -9, dtype=np.int32)
    func(buf=buf, me=rank, count=0, ierr=ierr)
    np.testing.assert_array_equal(buf, [100.0 + rank])
    assert ierr[0] == MPI.SUCCESS

    func(buf=buf, me=rank, count=1, ierr=ierr)
    np.testing.assert_array_equal(buf, [100.0])
    assert ierr[0] == MPI.SUCCESS


@pytest.mark.mpi
def test_zero_count_scalar_collectives_leave_both_buffers_unchanged(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_source(ZERO_SCALAR_COLLECTIVES, tmp_path, "zero_scalar_collectives")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    buf = np.array([100.0 + rank])
    reduced = np.array([-7.0])
    ierrs = np.full(3, -9, dtype=np.int32)
    func(buf=buf, reduced=reduced, count=0, ierrs=ierrs)
    np.testing.assert_array_equal(buf, [100.0 + rank])
    np.testing.assert_array_equal(reduced, [-7.0])
    np.testing.assert_array_equal(ierrs, np.full(3, MPI.SUCCESS))

    func(buf=buf, reduced=reduced, count=1, ierrs=ierrs)
    np.testing.assert_array_equal(buf, [100.0])
    if rank == 0:
        np.testing.assert_array_equal(reduced, [200.0])
    np.testing.assert_array_equal(ierrs, np.full(3, MPI.SUCCESS))


@pytest.mark.mpi
def test_section_exchange_preserves_start_and_count(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_source(SECTION_EXCHANGE, tmp_path, "section_exchange")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    sbuf = np.full(10, -9.0)
    sbuf[4:10] = 100 * rank + np.arange(6)
    rbuf = np.full(10, -7.0)
    reqs = np.full(2, -9, dtype=np.int32)
    func(sbuf=sbuf, rbuf=rbuf, reqs=reqs, me=rank)
    want = np.full(10, -7.0)
    want[2:5] = 100 * (1 - rank) + np.arange(3)
    np.testing.assert_array_equal(rbuf, want)
    np.testing.assert_array_equal(reqs, np.full(2, MPI.REQUEST_NULL.py2f(), dtype=np.int32))


@pytest.mark.mpi
def test_whole_buffers_use_explicit_count_and_leave_padding_untouched(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_source(WHOLE_EXCHANGE, tmp_path, "whole_exchange")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    sbuf = 100 * rank + np.arange(1, 7, dtype=np.float64)
    rbuf = np.full(6, -7.0)
    reqs = np.full(2, -9, dtype=np.int32)
    func(sbuf=sbuf, rbuf=rbuf, reqs=reqs, me=rank, n=3)
    want = np.full(6, -7.0)
    want[:3] = 100 * (1 - rank) + np.arange(1, 4)
    np.testing.assert_array_equal(rbuf, want)
    np.testing.assert_array_equal(reqs, np.full(2, MPI.REQUEST_NULL.py2f(), dtype=np.int32))


@pytest.mark.mpi
def test_collective_element_actuals_retain_sequence_association_start(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_source(ELEMENT_COLLECTIVES, tmp_path, "element_collectives")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    values = 100 * rank + np.arange(1, 5, dtype=np.float64)
    matrix = 100 * rank + np.arange(5, 9, dtype=np.float64).reshape((2, 2), order="F")
    reduced = np.full(2, -7.0)
    func(values=values, reduced=reduced, matrix=matrix)
    np.testing.assert_array_equal(values, [100 * rank + 1, 2, 100 * rank + 3, 100 * rank + 4])
    np.testing.assert_array_equal(reduced, [-7.0, 106.0])
    np.testing.assert_array_equal(matrix, np.arange(5, 9, dtype=np.float64).reshape((2, 2), order="F"))


@pytest.mark.mpi
def test_padded_alltoall_and_gather_leave_padding_untouched(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_source(PADDED_COLLECTIVES, tmp_path, "padded_collectives")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    asend = np.full(6, -11.0)
    for dest in range(2):
        asend[2 * dest : 2 * dest + 2] = 100 * rank + 10 * dest + np.array([1, 2])
    arecv = np.full(6, -7.0)
    gsend = np.array([100 * rank + 3, 100 * rank + 4, -11.0])
    grecv = np.full(6, -5.0)
    func(asend=asend, arecv=arecv, gsend=gsend, grecv=grecv)

    awant = np.full(6, -7.0)
    for src in range(2):
        awant[2 * src : 2 * src + 2] = 100 * src + 10 * rank + np.array([1, 2])
    np.testing.assert_array_equal(arecv, awant)
    gwant = np.full(6, -5.0)
    if rank == 0:
        gwant[:4] = [3, 4, 103, 104]
    np.testing.assert_array_equal(grecv, gwant)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
