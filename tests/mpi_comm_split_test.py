# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fortran communicator handles returned by MPI_Comm_split must drive later MPI calls."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_on_root, build_sdfg

_SPLIT_QUERY = """
subroutine split_query(color, key, nprocs, myrank)
  implicit none
  integer, intent(in) :: color, key
  integer, intent(out) :: nprocs, myrank
  integer :: newcomm, ierr
  integer, parameter :: MPI_COMM_WORLD = 0
  external :: MPI_Comm_split, MPI_Comm_size, MPI_Comm_rank
  call MPI_Comm_split(MPI_COMM_WORLD, color, key, newcomm, ierr)
  call MPI_Comm_size(newcomm, nprocs, ierr)
  call MPI_Comm_rank(newcomm, myrank, ierr)
end subroutine split_query
"""

_SPLIT_EXCHANGE = """
subroutine split_exchange(buf, rbuf, color, key)
  implicit none
  integer, intent(in) :: color, key
  real(8), intent(inout) :: buf(8)
  real(8), intent(out) :: rbuf(8)
  integer :: newcomm, crank, ierr
  integer, parameter :: MPI_COMM_WORLD = 0
  integer, parameter :: MPI_DOUBLE_PRECISION = 17
  integer, parameter :: MPI_STATUS_IGNORE = -1
  external :: MPI_Comm_split, MPI_Comm_rank, MPI_Send, MPI_Recv
  call MPI_Comm_split(MPI_COMM_WORLD, color, key, newcomm, ierr)
  call MPI_Comm_rank(newcomm, crank, ierr)
  if (crank == 0) then
    call MPI_Send(buf, 8, MPI_DOUBLE_PRECISION, 1, 7, newcomm, ierr)
    call MPI_Recv(rbuf, 8, MPI_DOUBLE_PRECISION, 1, 7, newcomm, &
                  MPI_STATUS_IGNORE, ierr)
  else
    call MPI_Recv(rbuf, 8, MPI_DOUBLE_PRECISION, 0, 7, newcomm, &
                  MPI_STATUS_IGNORE, ierr)
    call MPI_Send(buf, 8, MPI_DOUBLE_PRECISION, 0, 7, newcomm, ierr)
  end if
end subroutine split_exchange
"""
PROMOTED_IERR = """
module promoted_ierr_mod
  implicit none
  integer :: shared_ierr
contains
subroutine promoted_ierr(observed)
  implicit none
  integer, intent(out) :: observed
  integer :: crank
  integer, parameter :: MPI_COMM_WORLD = 0
  external :: MPI_Comm_rank
  call MPI_Comm_rank(MPI_COMM_WORLD, crank, shared_ierr)
  if (shared_ierr == 0) then
    observed = crank
  else
    observed = -1
  end if
end subroutine
end module
"""


BAD_SPLIT = """
subroutine bad_split(color, newcomm, observed, ierr)
  implicit none
  integer, intent(in) :: color
  integer, intent(inout) :: newcomm
  integer, intent(out) :: observed, ierr
  integer, parameter :: MPI_COMM_WORLD = 0
  external :: MPI_Comm_split
  call MPI_Comm_split(MPI_COMM_WORLD, color, 0, newcomm, ierr)
  if (newcomm == -7) then
    observed = 0
  else
    observed = 1
  end if
end subroutine
"""


def _build(source: str, out_dir: Path, name: str, entry: str):
    return build_sdfg(source, out_dir, name=name, entry=entry).build()


def _distributed_compile(source: str, out_dir: Path, name: str, entry: str, comm):
    from dace.sdfg import utils

    def build():
        return _build(source, out_dir, name, entry)

    return utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)


def test_split_converts_c_handle_back_to_fortran(tmp_path: Path):
    import dace
    from dace.libraries.comm.nodes.comm_split import CommSplit
    from dace.sdfg.nodes import Tasklet

    sdfg = _build(_SPLIT_QUERY, tmp_path / "sdfg", "split_query", "split_query")
    splits = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, CommSplit)]
    assert len(splits) == 1

    conversions = [
        (node, state)
        for state in sdfg.states()
        for node in state.nodes()
        if isinstance(node, Tasklet) and "MPI_Comm_c2f((MPI_Comm)_c)" in (node.code.as_string or "").replace(" ", "")
    ]
    assert len(conversions) == 1
    conversion, state = conversions[0]
    assert conversion.language == dace.dtypes.Language.CPP
    assert conversion.environments == {"dace.libraries.comm.environments.mpi.MPI"}
    assert conversion.in_connectors["_c"] == dace.int64
    assert conversion.in_connectors["_ierr"] == dace.int32
    assert "if (_ierr == MPI_SUCCESS)" in conversion.code.as_string
    assert conversion.out_connectors["_f"] == dace.pointer(sdfg.arrays["newcomm"].dtype)

    c_inputs = [edge for edge in state.in_edges(conversion) if edge.dst_conn == "_c"]
    f_outputs = [edge for edge in state.out_edges(conversion) if edge.src_conn == "_f"]
    assert len(c_inputs) == 1
    assert len(f_outputs) == 1
    split_state = next(parent for node, parent in sdfg.all_nodes_recursive() if node is splits[0])
    split_outputs = [edge for edge in split_state.out_edges(splits[0]) if edge.src_conn == "_newcomm"]
    assert len(split_outputs) == 1
    assert c_inputs[0].data.data.startswith("__newcomm_newcomm_")
    assert c_inputs[0].data.data == split_outputs[0].data.data
    assert f_outputs[0].data.data == "newcomm"
    assert str(f_outputs[0].data.subset) == "0"
    assert "_mpi_order_in" in splits[0].in_connectors
    assert "_mpi_order_out" in splits[0].out_connectors
    sdfg.validate()


@pytest.mark.mpi
def test_failed_split_preserves_fortran_communicator(mpi_tmp_path: Path):
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2
    func = _distributed_compile(BAD_SPLIT, mpi_tmp_path / "failed", "bad_split", "bad_split", comm)
    newcomm = np.full(1, -7, dtype=np.int32)
    observed = np.full(1, -9, dtype=np.int32)
    ierr = np.full(1, -9, dtype=np.int32)
    previous = comm.Get_errhandler()
    comm.Set_errhandler(MPI.ERRORS_RETURN)
    try:
        func(color=-1, newcomm=newcomm, observed=observed, ierr=ierr)
    finally:
        comm.Set_errhandler(previous)
    assert ierr[0] == MPI.ERR_ARG
    np.testing.assert_array_equal(newcomm, [-7])
    np.testing.assert_array_equal(observed, [0])


def test_promoted_ierr_uses_backing_storage(tmp_path: Path):
    sdfg = _build(PROMOTED_IERR, tmp_path / "sdfg", "promoted_ierr", "promoted_ierr_mod::promoted_ierr")
    assignments = [
        value
        for edge in sdfg.all_interstate_edges()
        for target, value in edge.data.assignments.items()
        if target == "shared_ierr"
    ]
    assert any(value.endswith("[0]") for value in assignments)
    sdfg.validate()


def test_failed_query_preserves_the_promoted_symbol(tmp_path: Path):
    sdfg = _build(BAD_SPLIT, tmp_path / "sdfg", "bad_split", "bad_split")
    assignments = [
        (target, value)
        for edge in sdfg.all_interstate_edges()
        for target, value in edge.data.assignments.items()
        if target == "newcomm_local"
    ]
    assert any("if ierr[0] == 0 else newcomm_local" in value for _, value in assignments)


def test_query_outputs_are_stored_only_after_success(tmp_path: Path):
    from dace.sdfg.nodes import Tasklet

    sdfg = _build(_SPLIT_QUERY, tmp_path / "sdfg", "split_query", "split_query")
    sdfg.expand_library_nodes()
    expected = {"MPI_Comm_rank": "_rank", "MPI_Comm_size": "_size", "MPI_Comm_split": "_newcomm"}
    for operation, output in expected.items():
        tasklet = next(
            node
            for node, _ in sdfg.all_nodes_recursive()
            if isinstance(node, Tasklet) and operation in node.code.as_string
        )
        assert f"if (_ierr == MPI_SUCCESS) {output}[0] = " in tasklet.code.as_string


@pytest.mark.mpi
def test_promoted_module_ierr_is_returned_and_drives_control_flow(mpi_tmp_path: Path):
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    func = _distributed_compile(
        PROMOTED_IERR,
        mpi_tmp_path / "promoted_ierr",
        "promoted_ierr",
        "promoted_ierr_mod::promoted_ierr",
        comm,
    )
    observed = np.full(1, -9, dtype=np.int32)
    func(observed=observed, shared_ierr=17)
    np.testing.assert_array_equal(observed, [comm.Get_rank()])


@pytest.mark.mpi
def test_split_queries_report_subgroup_size_and_rank(mpi_tmp_path: Path):
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    world_rank = comm.Get_rank()
    world_size = comm.Get_size()
    assert world_size in (2, 4), "run this numerical regression with 2 or 4 MPI ranks"

    func = _distributed_compile(_SPLIT_QUERY, mpi_tmp_path / "query", "split_query", "split_query", comm)
    nprocs = np.full(1, -1, dtype=np.int32)
    myrank = np.full(1, -1, dtype=np.int32)
    func(color=world_rank % 2, key=world_rank, nprocs=nprocs, myrank=myrank)

    assert nprocs[0] == world_size // 2
    assert myrank[0] == world_rank // 2


@pytest.mark.mpi
def test_split_pair_send_recv_roundtrip(mpi_tmp_path: Path):
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    world_rank = comm.Get_rank()
    world_size = comm.Get_size()
    assert world_size in (2, 4), "run this numerical regression with 2 or 4 MPI ranks"

    func = _distributed_compile(_SPLIT_EXCHANGE, mpi_tmp_path / "exchange", "split_exchange", "split_exchange", comm)
    n = 8
    buf = np.full(n, world_rank + 20.0, dtype=np.float64)
    rbuf = np.full(n, -1.0, dtype=np.float64)
    func(buf=buf, rbuf=rbuf, color=world_rank // 2, key=world_rank)

    np.testing.assert_array_equal(rbuf, np.full(n, (world_rank ^ 1) + 20.0, dtype=np.float64))
