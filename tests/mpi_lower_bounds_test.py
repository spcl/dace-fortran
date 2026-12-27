# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""MPI subscripts use each Fortran array's actual lower bound."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_on_root, build_sdfg

DEFERRED_BOUND_EXCHANGE = """
subroutine deferred_bound_exchange(rbuf, me)
  implicit none
  real(8), intent(out) :: rbuf(4)
  integer, intent(in) :: me
  real(8), allocatable :: sbuf(:)
  integer, allocatable :: srcs(:)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUS_IGNORE = -1
  external :: MPI_Send, MPI_Recv
  allocate(sbuf(0:3), srcs(0:0))
  sbuf = [1.0d0, 2.0d0, 3.0d0, 4.0d0]
  srcs(0) = 0
  if (me == 0) then
    call MPI_Send(sbuf(0:3), 4, MPI_DOUBLE_PRECISION, 1, 76, MPI_COMM_WORLD, ierr)
  else
    call MPI_Recv(rbuf, 4, MPI_DOUBLE_PRECISION, srcs(0), 76, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
  end if
  deallocate(sbuf, srcs)
end subroutine
"""


LOWER_BOUND_EXCHANGE = """
subroutine lower_bound_exchange(sbuf, rbuf, dests, srcs, tags, reqs, counts, ierrs, me)
  implicit none
  real(8), intent(in) :: sbuf(0:3)
  real(8), intent(out) :: rbuf(-2:1)
  integer, intent(inout) :: dests(0:0), srcs(-1:-1), tags(2:2)
  integer, intent(inout) :: reqs(0:1), counts(-2:0), ierrs(0:0)
  integer, intent(in) :: me
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUSES_IGNORE = -1
  external :: MPI_Isend, MPI_Irecv, MPI_Waitall
  dests(0) = 1 - me
  srcs(-1) = 1 - me
  tags(2) = 75
  counts(-2) = 4
  counts(0) = 2
  call MPI_Irecv(rbuf(-2:1), counts(-2), MPI_DOUBLE_PRECISION, srcs(-1), tags(2), &
                 MPI_COMM_WORLD, reqs(1), ierrs(0))
  call MPI_Isend(sbuf(0:3), counts(-2), MPI_DOUBLE_PRECISION, dests(0), tags(2), &
                 MPI_COMM_WORLD, reqs(0), ierrs(0))
  call MPI_Waitall(counts(0), reqs(0), MPI_STATUSES_IGNORE, ierrs(0))
end subroutine
"""


def build_source(tmp_path: Path):
    return build_sdfg(
        LOWER_BOUND_EXCHANGE, tmp_path / "sdfg", name="lower_bound_exchange", entry="lower_bound_exchange"
    ).build()


def test_nondefault_bounds_produce_first_storage_request(tmp_path: Path):
    from dace.sdfg.nodes import Tasklet

    sdfg = build_source(tmp_path)
    converters = [
        node
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, Tasklet) and "MPI_Request_f2c" in node.code.as_string
    ]
    assert len(converters) == 1
    state = next(parent for node, parent in sdfg.all_nodes_recursive() if node is converters[0])
    (edge,) = list(state.in_edges(converters[0]))
    assert int(edge.data.subset.min_element()[0]) == 0
    assert "__mpi_nreq" in str(edge.data.subset.num_elements_exact())
    sdfg.validate()


@pytest.mark.mpi
def test_deferred_shape_bounds_rebase_buffer_sections_and_scalar_operands(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_sdfg(
            DEFERRED_BOUND_EXCHANGE,
            tmp_path / "deferred",
            name="deferred_bound_exchange",
            entry="deferred_bound_exchange",
        ).build()

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    rbuf = np.full(4, -7.0)
    func(rbuf=rbuf, me=rank)
    if rank == 1:
        np.testing.assert_array_equal(rbuf, [1.0, 2.0, 3.0, 4.0])


@pytest.mark.mpi
def test_nondefault_bounds_exchange_correct_data_on_every_rank(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_source(tmp_path)

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    sbuf = 100 * rank + np.arange(1, 5, dtype=np.float64)
    rbuf = np.full(4, -7.0)
    dests = np.full(1, -9, dtype=np.int32)
    srcs = np.full(1, -9, dtype=np.int32)
    tags = np.full(1, -9, dtype=np.int32)
    reqs = np.full(2, -9, dtype=np.int32)
    counts = np.full(3, -9, dtype=np.int32)
    ierrs = np.full(1, -9, dtype=np.int32)
    func(
        sbuf=sbuf,
        rbuf=rbuf,
        dests=dests,
        srcs=srcs,
        tags=tags,
        reqs=reqs,
        counts=counts,
        ierrs=ierrs,
        me=rank,
    )
    np.testing.assert_array_equal(rbuf, 100 * (1 - rank) + np.arange(1, 5, dtype=np.float64))
    np.testing.assert_array_equal(reqs, np.full(2, MPI.REQUEST_NULL.py2f(), dtype=np.int32))
    assert ierrs[0] == MPI.SUCCESS


PART_EXCHANGE = """
subroutine part_exchange(reqs, me)
  implicit none
  integer, intent(inout) :: reqs(4)
  integer, intent(in) :: me
  real(8), allocatable :: buf(:)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUSES_IGNORE = -1
  external :: MPI_Send, MPI_Waitall
  allocate(buf(0:9))
  buf = 1.0d0
  call MPI_Send(buf(2:5), 4, MPI_DOUBLE_PRECISION, me, 1, MPI_COMM_WORLD, ierr)
  call MPI_Waitall(2, reqs(3:4), MPI_STATUSES_IGNORE, ierr)
  deallocate(buf)
end subroutine
"""


# Reproducer (never remove): buf(2:5) of buf(0:9) was sent from position 1 and reqs(3:4) waited on reqs(1:2)
def test_sections_start_where_the_program_says(tmp_path: Path):
    from dace.libraries.comm.nodes.send import Send
    from dace.sdfg.nodes import Tasklet

    sdfg = build_sdfg(PART_EXCHANGE, tmp_path, name="part_exchange", entry="part_exchange").build()
    starts: dict[str, int] = {}
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, Send):
            (edge,) = state.in_edges_by_connector(node, "_buffer")
            starts["send"] = int(edge.data.subset.min_element()[0])
        elif isinstance(node, Tasklet) and "MPI_Request_f2c" in node.code.as_string:
            (edge,) = state.in_edges(node)
            starts["wait"] = int(edge.data.subset.min_element()[0])
    assert starts == {"send": 2, "wait": 2}


@pytest.mark.parametrize(
    "declaration, requests, message",
    [("reqs(4)", "reqs(1:3:2)", "unit-stride"), ("reqs(2, 2)", "reqs(1:2, 1)", "multi-index")],
)
def test_a_request_section_that_cannot_be_waited_on_is_refused(
    tmp_path: Path, capfd: pytest.CaptureFixture[str], declaration, requests, message
):
    source = PART_EXCHANGE.replace("reqs(4)", declaration).replace("reqs(3:4)", requests)

    with pytest.raises(RuntimeError) as refusal:
        build_sdfg(source, tmp_path, name="part_exchange", entry="part_exchange").build()
    # A pass prints its diagnostic and the pipeline raises a general error.
    assert message in str(refusal.value) + capfd.readouterr().err


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
