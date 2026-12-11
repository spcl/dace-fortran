# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Literal MPI ranks/tags/roots lower to materialised scalars, wildcards to C values.

A literal ``MPI_Send(buf, n, dt, 1, 42, ...)`` has no traceable name; the bridge
stashes the value and the emitter materialises a scalar for the connector (same
shape as the abort-code path). ``MPI_ANY_SOURCE = -1`` (stub spelling) maps to
C ``MPI_ANY_SOURCE = -1`` instead of staging the Fortran value.
"""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_on_root, build_sdfg

LITERAL_SEND = """
subroutine litsend(buf, n)
  implicit none
  integer, intent(in) :: n
  real(8), intent(inout) :: buf(n)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0
  integer, parameter :: MPI_DOUBLE_PRECISION = 17
  external :: MPI_Send
  call MPI_Send(buf, n, MPI_DOUBLE_PRECISION, 1, 42, MPI_COMM_WORLD, ierr)
end subroutine litsend
"""

LITERAL_ROOTED = """
module lit_root_ops
  implicit none
  integer :: mpi_sum = 1
end module
subroutine litrooted(sbuf, rbuf, counts, displs, n)
  use lit_root_ops
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: sbuf(n)
  real(8), intent(out) :: rbuf(n * n)
  integer, intent(inout) :: counts(n), displs(n)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0
  integer, parameter :: MPI_DOUBLE_PRECISION = 17
  external :: MPI_Gather, MPI_Reduce, MPI_Bcast
  call MPI_Gather(sbuf, n, MPI_DOUBLE_PRECISION, rbuf, n, MPI_DOUBLE_PRECISION, 0, MPI_COMM_WORLD, ierr)
  call MPI_Reduce(sbuf, rbuf, n, MPI_DOUBLE_PRECISION, mpi_sum, 0, MPI_COMM_WORLD, ierr)
  call MPI_Bcast(rbuf, n * n, MPI_DOUBLE_PRECISION, 0, MPI_COMM_WORLD, ierr)
end subroutine
subroutine dyn_gatherv(sbuf, rbuf, counts, displs, n)
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: sbuf(n)
  real(8), intent(out) :: rbuf(n * n)
  integer, intent(inout) :: counts(n), displs(n)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0
  integer, parameter :: MPI_DOUBLE_PRECISION = 17
  external :: MPI_Gatherv
  call MPI_Gatherv(sbuf, n, MPI_DOUBLE_PRECISION, rbuf, counts, displs, MPI_DOUBLE_PRECISION, 0, MPI_COMM_WORLD, ierr)
end subroutine
"""


MULTI_INDEX_REQUEST = """
subroutine multireq(buf, n)
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: buf(n)
  integer :: ierr, reqs(2, 2)
  integer, parameter :: MPI_COMM_WORLD = 0
  integer, parameter :: MPI_DOUBLE_PRECISION = 17
  external :: MPI_Isend
  call MPI_Isend(buf, n, MPI_DOUBLE_PRECISION, 1, 42, MPI_COMM_WORLD, reqs(1, 2), ierr)
end subroutine
subroutine badtag(buf, n)
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: buf(n)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0
  integer, parameter :: MPI_DOUBLE_PRECISION = 17
  external :: MPI_Send
  call MPI_Send(buf, n, MPI_DOUBLE_PRECISION, 1, -7, MPI_COMM_WORLD, ierr)
end subroutine
subroutine baddest(buf, n)
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: buf(n)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0
  integer, parameter :: MPI_DOUBLE_PRECISION = 17
  external :: MPI_Send
  call MPI_Send(buf, n, MPI_DOUBLE_PRECISION, -7, 42, MPI_COMM_WORLD, ierr)
end subroutine
"""


WILDCARD_RECV = """
subroutine wildrecv(buf, n)
  implicit none
  integer, intent(in) :: n
  real(8), intent(out) :: buf(n)
  integer :: ierr, rreq
  integer, parameter :: MPI_COMM_WORLD = 0
  integer, parameter :: MPI_DOUBLE_PRECISION = 17
  integer, parameter :: MPI_STATUS_IGNORE = -1
  integer, parameter :: MPI_ANY_SOURCE = -1
  integer, parameter :: MPI_ANY_TAG = -1
  external :: MPI_Irecv, MPI_Wait
  call MPI_Irecv(buf, n, MPI_DOUBLE_PRECISION, MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, rreq, ierr)
  call MPI_Wait(rreq, MPI_STATUS_IGNORE, ierr)
end subroutine wildrecv
"""

LITERAL_WILDCARD_EXCHANGE = """
subroutine literal_wildcard_exchange(buf, n, rank)
  implicit none
  integer, intent(in) :: n, rank
  real(8), intent(inout) :: buf(n)
  integer :: ierr, rreq
  integer, parameter :: MPI_COMM_WORLD = 0
  integer, parameter :: MPI_DOUBLE_PRECISION = 17
  integer, parameter :: MPI_STATUS_IGNORE = -1
  integer, parameter :: MPI_ANY_SOURCE = -1
  integer, parameter :: MPI_ANY_TAG = -1
  external :: MPI_Send, MPI_Irecv, MPI_Wait
  if (rank == 0) then
    call MPI_Send(buf, n, MPI_DOUBLE_PRECISION, 1, 42, MPI_COMM_WORLD, ierr)
  else
    call MPI_Irecv(buf, n, MPI_DOUBLE_PRECISION, MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, rreq, ierr)
    call MPI_Wait(rreq, MPI_STATUS_IGNORE, ierr)
  end if
end subroutine
"""


NULL_HANDLE_EXCHANGE = """
subroutine null_handles(buf, n)
  implicit none
  integer, intent(in) :: n
  real(8), intent(inout) :: buf(n)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0
  integer, parameter :: MPI_DOUBLE_PRECISION = 17
  integer, parameter :: MPI_STATUS_IGNORE = -1
  integer, parameter :: MPI_PROC_NULL = -2
  integer, parameter :: MPI_ANY_TAG = -1
  external :: MPI_Send, MPI_Recv
  call MPI_Send(buf, n, MPI_DOUBLE_PRECISION, MPI_PROC_NULL, 42, MPI_COMM_WORLD, ierr)
  call MPI_Recv(buf, n, MPI_DOUBLE_PRECISION, MPI_PROC_NULL, MPI_ANY_TAG, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
end subroutine
"""


LITERAL_BCAST = """
subroutine litbcast(buf, n)
  implicit none
  integer, intent(in) :: n
  real(8), intent(inout) :: buf(n)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0
  integer, parameter :: MPI_DOUBLE_PRECISION = 17
  external :: MPI_Bcast
  call MPI_Bcast(buf, n, MPI_DOUBLE_PRECISION, 0, MPI_COMM_WORLD, ierr)
end subroutine litbcast
"""


def build_source(src: str, tmp: Path, name: str, entry: str):
    sdfg_dir = tmp / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    return build_sdfg(src, sdfg_dir, name=name, entry=entry).build()


def test_literal_dest_and_tag_materialise(tmp_path: Path):
    from dace.libraries.comm.nodes.send import Send

    sdfg = build_source(LITERAL_SEND, tmp_path, "litsend", "litsend")
    sends = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Send)]
    assert len(sends) == 1, f"expected 1 Send node, got {len(sends)}"
    sdfg.validate()


def test_literal_roots_materialise_for_rooted_collectives(tmp_path: Path):
    from dace.libraries.comm.nodes.gather import Gather
    from dace.libraries.comm.nodes.reduce import Reduce

    sdfg = build_source(LITERAL_ROOTED, tmp_path, "litrooted", "litrooted")
    for cls in (Gather, Reduce):
        nodes = [(node, parent) for node, parent in sdfg.all_nodes_recursive() if isinstance(node, cls)]
        assert len(nodes) == 1
        node, parent = nodes[0]
        roots = [edge.data.data for edge in parent.in_edges(node) if edge.dst_conn == "_root"]
        assert len(roots) == 1 and roots[0].startswith("_mpi_root_")
    sdfg.validate()


def test_gatherv_runtime_counts_fail_explicitly(tmp_path: Path):
    with pytest.raises(NotImplementedError, match=r"MPI_Gatherv.*runtime counts"):
        build_source(LITERAL_ROOTED, tmp_path, "dyn_gatherv", "dyn_gatherv")


def test_multi_index_request_slot_fails_explicitly(tmp_path: Path):
    with pytest.raises(RuntimeError, match="multi-index request element"):
        build_source(MULTI_INDEX_REQUEST, tmp_path, "multireq", "multireq")


def test_invalid_negative_literal_tag_fails_explicitly(tmp_path: Path):
    with pytest.raises(NotImplementedError, match="invalid literal tag -7"):
        build_source(MULTI_INDEX_REQUEST, tmp_path, "badtag", "badtag")


def test_invalid_negative_destination_is_rejected(tmp_path: Path):
    with pytest.raises(NotImplementedError, match="invalid literal dest -7"):
        build_source(MULTI_INDEX_REQUEST, tmp_path, "baddest", "baddest")


def test_wildcard_source_maps_to_c_value(tmp_path: Path):
    from dace.libraries.comm.nodes.irecv import Irecv
    from dace.sdfg.nodes import Tasklet

    sdfg = build_source(WILDCARD_RECV, tmp_path, "wildrecv", "wildrecv")
    recvs = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Irecv)]
    assert len(recvs) == 1, f"expected 1 Irecv node, got {len(recvs)}"
    seeds = [n.code.as_string for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Tasklet)]
    flat = [(c or "").replace(" ", "").replace("(", "").replace(")", "") for c in seeds]
    assert any("_c=MPI_ANY_SOURCE" in c for c in flat), "expected the C MPI_ANY_SOURCE constant"
    sdfg.validate()


@pytest.mark.mpi
def test_literal_send_and_wildcard_receive_exchange_values(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_source(
            LITERAL_WILDCARD_EXCHANGE, tmp_path, "literal_wildcard_exchange", "literal_wildcard_exchange"
        )

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    buf = np.arange(42, 46, dtype=np.float64) if rank == 0 else np.full(4, -7.0)
    func(buf=buf, n=4, rank=rank)
    comm.Barrier()
    np.testing.assert_array_equal(buf, np.arange(42, 46, dtype=np.float64))


@pytest.mark.mpi
def test_literal_rooted_collectives_compute_gather_reduction_and_broadcast(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_source(LITERAL_ROOTED, tmp_path, "litrooted", "litrooted")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    sbuf = np.array([rank + 1, 10 * (rank + 1)], dtype=np.float64)
    rbuf = np.full(4, -5.0)
    unused = np.zeros(2, dtype=np.int32)
    func(sbuf=sbuf, rbuf=rbuf, counts=unused, displs=unused, n=2, mpi_sum=np.array([MPI.SUM.py2f()], dtype=np.int32))
    np.testing.assert_array_equal(rbuf, np.array([3.0, 30.0, 2.0, 20.0]))


@pytest.mark.mpi
def test_proc_null_send_and_receive_leave_the_buffer_unchanged(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2

    def build():
        return build_source(NULL_HANDLE_EXCHANGE, tmp_path, "null_handles", "null_handles")

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    buf = np.arange(10, 14, dtype=np.float64)
    func(buf=buf, n=4)
    np.testing.assert_array_equal(buf, np.arange(10, 14, dtype=np.float64))


def test_literal_bcast_root_materialises(tmp_path: Path):
    from dace.libraries.comm.nodes.bcast import Bcast

    sdfg = build_source(LITERAL_BCAST, tmp_path, "litbcast", "litbcast")
    nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Bcast)]
    assert len(nodes) == 1, f"expected 1 Bcast node, got {len(nodes)}"
    sdfg.validate()
