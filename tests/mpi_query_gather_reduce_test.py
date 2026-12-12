# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""P2b MPI reachability: the point-to-point/collective recognizer lowers the
query and rooted-collective family (MPI_Comm_rank/_size/_split, MPI_Abort,
MPI_Gather/_v, MPI_Reduce) to dace.libraries.comm nodes, and renders an
array-ELEMENT dest/src (neighbors(k)) as a single-element subset instead of
the whole array.

Structural tests: build + validate, node wired, no opaque call survives. No
mpirun needed. Communicator is a local MPI_COMM_WORLD parameter (synthetic
runtime scalar threaded as _comm); reduction ops ride use-mpi module handles
so the op name survives to the builder.
"""

from pathlib import Path

from tests._util import build_sdfg

_MPI_OP_MODULE = """
module mpiops
  implicit none
  integer :: mpi_sum = 1
  integer :: mpi_max = 2
end module
"""


def _first(sdfg, cls):
    return next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, cls))


def _build(src, tmp_path, name, entry):
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    return build_sdfg(src, sdfg_dir, name=name, entry=entry).build()


def test_comm_rank_size_query(tmp_path: Path):
    """MPI_Comm_rank/_size write into a Fortran integer scalar via the _rank/_size
    output connectors -- the pattern the inlined ocean solve_free_sfc needs."""
    from dace.libraries.comm.nodes.comm_rank import CommRank
    from dace.libraries.comm.nodes.comm_size import CommSize

    src = """
subroutine query(myrank, nprocs)
  implicit none
  integer, intent(out) :: myrank, nprocs
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0
  external :: MPI_Comm_rank, MPI_Comm_size
  call MPI_Comm_rank(MPI_COMM_WORLD, myrank, ierr)
  call MPI_Comm_size(MPI_COMM_WORLD, nprocs, ierr)
end subroutine query
"""
    sdfg = _build(src, tmp_path, "query", "query")
    rank, size = _first(sdfg, CommRank), _first(sdfg, CommSize)
    assert "_rank" in rank.out_connectors
    assert "_size" in size.out_connectors
    # The MPI_COMM_WORLD parameter threads in as a runtime communicator.
    assert "_comm" in rank.in_connectors and "_comm" in size.in_connectors
    assert "call" not in [vars(n).get("kind") for n, _ in sdfg.all_nodes_recursive()]
    sdfg.validate()


def test_comm_size_result_drives_a_branch(tmp_path: Path):
    """A query result used as a branch condition still lowers.

    ``IF (nranks <= 1) RETURN`` opens every ICON halo exchange, and reading the integer in a
    condition makes the bridge promote it to an SDFG symbol -- which has no descriptor for the
    library node to write.  The builder lands the result in a transient and assigns the symbol
    across the next interstate edge; without that the query wired a dangling access node and the
    build died in ``RemoveUnusedSymbols`` with ``KeyError: 'nranks'``."""
    from dace.libraries.comm.nodes.comm_size import CommSize

    src = """
subroutine guarded(out)
  implicit none
  real(8), intent(inout) :: out(4)
  integer :: nranks, ierr
  integer, parameter :: MPI_COMM_WORLD = 0
  external :: MPI_Comm_size
  call MPI_Comm_size(MPI_COMM_WORLD, nranks, ierr)
  if (nranks <= 1) return
  out(1) = 2.0d0
end subroutine guarded
"""
    sdfg = _build(src, tmp_path, "guarded", "guarded")
    assert _first(sdfg, CommSize) is not None
    # The promoted symbol must be assigned from the transient the node wrote, or the
    # branch reads an undefined symbol.
    assert any("nranks" in e.data.assignments for e in sdfg.all_interstate_edges()), (
        "the promoted query symbol is never assigned from the library node's result"
    )
    sdfg.validate()


def test_reduce_to_root(tmp_path: Path):
    """``MPI_Reduce`` -> DaCe ``Reduce`` with the resolved op and a ``_root``
    connector (rooted, unlike ``Allreduce``)."""
    from dace.libraries.comm.nodes.reduce import Reduce

    src = (
        _MPI_OP_MODULE
        + """
subroutine red(buf, rbuf, n, root)
  use mpiops
  implicit none
  integer, intent(in) :: n, root
  real(8), intent(in) :: buf(n)
  real(8), intent(out) :: rbuf(n)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0
  integer, parameter :: MPI_DOUBLE_PRECISION = 17
  external :: MPI_Reduce
  call MPI_Reduce(buf, rbuf, n, MPI_DOUBLE_PRECISION, mpi_sum, root, MPI_COMM_WORLD, ierr)
end subroutine red
"""
    )
    sdfg = _build(src, tmp_path, "red", "red")
    node = _first(sdfg, Reduce)
    assert node.op == "MPI_SUM"
    assert set(node.in_connectors) >= {"_inbuffer", "_root", "_comm"}
    assert "_outbuffer" in node.out_connectors
    sdfg.validate()


def test_gather_to_root(tmp_path: Path):
    """``MPI_Gather`` -> DaCe ``Gather`` (fixed per-rank count, rooted)."""
    from dace.libraries.comm.nodes.gather import Gather

    src = """
subroutine gath(sbuf, rbuf, n, root)
  implicit none
  integer, intent(in) :: n, root
  real(8), intent(in) :: sbuf(n)
  real(8), intent(out) :: rbuf(n)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0
  integer, parameter :: MPI_DOUBLE_PRECISION = 17
  external :: MPI_Gather
  call MPI_Gather(sbuf, n, MPI_DOUBLE_PRECISION, rbuf, n, MPI_DOUBLE_PRECISION, root, MPI_COMM_WORLD, ierr)
end subroutine gath
"""
    sdfg = _build(src, tmp_path, "gath", "gath")
    node = _first(sdfg, Gather)
    assert set(node.in_connectors) >= {"_inbuffer", "_root", "_comm"}
    assert "_outbuffer" in node.out_connectors
    sdfg.validate()


def test_send_to_array_element_dest(tmp_path: Path):
    """MPI_Send(buf, n, dt, neighbors(k), tag, comm) reads the destination rank
    from element neighbors(k-1) (0-based), not the whole array -- pins the subscript-drop miscompile (audit crit#4)."""
    from dace.libraries.comm.nodes.isend import Isend
    from dace.libraries.comm.nodes.send import Send

    src = """
subroutine ring(buf, n, neighbors, k)
  implicit none
  integer, intent(in) :: n, k
  integer, intent(in) :: neighbors(4)
  real(8), intent(in) :: buf(n)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0
  integer, parameter :: MPI_DOUBLE_PRECISION = 17
  external :: MPI_Send
  call MPI_Send(buf, n, MPI_DOUBLE_PRECISION, neighbors(k), 0, MPI_COMM_WORLD, ierr)
end subroutine ring
"""
    sdfg = _build(src, tmp_path, "ring", "ring")
    sends = [(n, p) for n, p in sdfg.all_nodes_recursive() if isinstance(n, (Send, Isend))]
    assert len(sends) == 1, f"expected one Send, got {len(sends)}"
    send, parent = sends[0]
    # Runtime rank conversion reads exactly neighbors(k), then feeds the converted scalar through an access node.
    dest_edge = next(e for e in parent.in_edges(send) if e.dst_conn in ("_dest", "_src"))
    (converted_edge,) = list(parent.in_edges(dest_edge.src))
    converter = converted_edge.src
    dest_subsets = [e.data.subset for e in parent.in_edges(converter) if "neighbors" in str(e.data.data)]
    assert dest_subsets, "no neighbors-fed memlet found on the destination conversion"
    for subset in dest_subsets:
        assert str(subset) != "0:4", f"dest collapsed onto whole neighbors array: {subset}"
    sdfg.validate()


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
