# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A strided Fortran row as an MPI point-to-point buffer: packed into a contiguous transient, never a derived datatype.

``a(1, 1:n)`` of a column-major ``a(m, n)`` is a section with stride ``m``. DaCe used to hand that section to MPI as an
``MPI_Type_vector`` built from the array strides. The lowering now packs it into a contiguous ``__mpi_pack_*``
transient before ``mpi_send`` and unpacks the transient after ``mpi_recv``, so every Send/Recv buffer memlet is
contiguous and no derived datatype reaches the generated code. A strided section passed to ``mpi_isend`` or ``mpi_irecv``
raises ``NotImplementedError`` at build time: its copy-in/copy-out temporary would be gone before the request
completes.

Run the numeric test under mpirun with >= 2 ranks::

    mpirun --oversubscribe -n 2 python -m pytest -m mpi -p no:cacheprovider tests/mpi_noncontiguous_buffer_test.py
"""

from pathlib import Path

import dace
import numpy as np
import pytest

from tests._util import build_on_root, build_sdfg

# Row 1 of ``a`` goes to the right neighbour and row 2 of ``b`` comes from the left one. Even ranks send first and
# odd ranks receive first, so a ring of blocking calls cannot deadlock.
ROW_RING = """
module row_ring_mod
contains
subroutine row_ring(a, b, m, n, me, dst, src, tag)
  implicit none
  integer, intent(in) :: m, n, me, dst, src, tag
  real(8), intent(in) :: a(m, n)
  real(8), intent(inout) :: b(m, n)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD=0, MPI_DOUBLE_PRECISION=17, MPI_STATUS_IGNORE=-1
  external :: MPI_Send, MPI_Recv
  if (mod(me, 2) == 0) then
    call mpi_send(a(1, 1:n), n, MPI_DOUBLE_PRECISION, dst, tag, MPI_COMM_WORLD, ierr)
    call mpi_recv(b(2, 1:n), n, MPI_DOUBLE_PRECISION, src, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
  else
    call mpi_recv(b(2, 1:n), n, MPI_DOUBLE_PRECISION, src, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
    call mpi_send(a(1, 1:n), n, MPI_DOUBLE_PRECISION, dst, tag, MPI_COMM_WORLD, ierr)
  end if
end subroutine
end module
"""

ROW_PAIR = """
module row_pair_mod
contains
subroutine row_pair(a, b, m, n, dst, src, tag)
  implicit none
  integer, intent(in) :: m, n, dst, src, tag
  real(8), intent(in) :: a(m, n)
  real(8), intent(inout) :: b(m, n)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD=0, MPI_DOUBLE_PRECISION=17, MPI_STATUS_IGNORE=-1
  external :: MPI_Send, MPI_Recv
  call mpi_send(a(1, 1:n), n, MPI_DOUBLE_PRECISION, dst, tag, MPI_COMM_WORLD, ierr)
  call mpi_recv(b(2, 1:n), n, MPI_DOUBLE_PRECISION, src, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
end subroutine
end module
"""

ROW_ISEND = """
module row_isend_mod
contains
subroutine row_isend(a, m, n, dst, tag)
  implicit none
  integer, intent(in) :: m, n, dst, tag
  real(8), intent(in) :: a(m, n)
  integer :: ierr, req
  integer, parameter :: MPI_COMM_WORLD=0, MPI_DOUBLE_PRECISION=17, MPI_STATUS_IGNORE=-1
  external :: MPI_Isend, MPI_Wait
  call mpi_isend(a(1, 1:n), n, MPI_DOUBLE_PRECISION, dst, tag, MPI_COMM_WORLD, req, ierr)
  call mpi_wait(req, MPI_STATUS_IGNORE, ierr)
end subroutine
end module
"""


def built_row_pair(tmp_path: Path) -> dace.SDFG:
    """Build the blocking row send and receive."""
    return build_sdfg(ROW_PAIR, tmp_path / "row_pair", name="row_pair", entry="row_pair_mod::row_pair").build()


def buffer_memlets(sdfg: dace.SDFG) -> list[dace.Memlet]:
    """Memlets on the ``_buffer`` connectors of every Send and Recv node."""
    from dace.libraries.comm.nodes.recv import Recv
    from dace.libraries.comm.nodes.send import Send

    return [
        e.data
        for state in sdfg.states()
        for node in state.nodes()
        if isinstance(node, (Send, Recv))
        for e in state.all_edges(node)
        if "_buffer" in (e.src_conn, e.dst_conn)
    ]


def test_row_buffers_are_contiguous_packed_transients(tmp_path: Path):
    """The blocking send and the receive each move one contiguous ``__mpi_pack_*`` buffer, not the strided row."""
    from dace.libraries.comm.utils import is_access_contiguous

    sdfg = built_row_pair(tmp_path)
    memlets = buffer_memlets(sdfg)
    assert len(memlets) == 2, f"expected one Send and one Recv buffer edge, got {len(memlets)}"
    names = [m.data for m in memlets]
    assert all(name.startswith("__mpi_pack_") for name in names), f"buffers are not packed: {names}"
    strided = [m for m in memlets if not is_access_contiguous(m, sdfg.arrays[m.data])]
    assert not strided, f"non-contiguous MPI buffer memlets: {strided}"


def test_row_exchange_emits_no_derived_datatype(tmp_path: Path):
    """The expanded MPI calls send and receive the row with count and datatype only: no ``MPI_Type_vector``."""
    sdfg = built_row_pair(tmp_path)
    sdfg.expand_library_nodes()
    code = "\n".join(c.clean_code for c in sdfg.generate_code())
    assert "MPI_Send(" in code and "MPI_Recv(" in code, "the expanded code issues no MPI_Send/MPI_Recv"
    assert "MPI_Type_vector" not in code


def test_strided_row_isend_is_rejected_at_build(tmp_path: Path):
    """A non-blocking send of a strided row stops the build: its packed copy would not outlive the request."""
    with pytest.raises(NotImplementedError, match="contiguous"):
        build_sdfg(ROW_ISEND, tmp_path / "row_isend", name="row_isend", entry="row_isend_mod::row_isend").build()


@pytest.mark.mpi
def test_row_sent_to_the_right_arrives_in_row_two_from_the_left(tmp_path: Path):
    """On every rank, row 2 of ``b`` holds the left neighbour's row 1 and every other row of ``b`` is untouched."""
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    assert size >= 2, "row exchange needs >= 2 ranks (mpirun --oversubscribe -n 2 ...)"

    def build():
        s = build_sdfg(ROW_RING, tmp_path / "row_ring", name="row_ring", entry="row_ring_mod::row_ring").build()
        s.name = "mpi_row_ring"
        return s

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    m, n = 4, 6
    left, right = (rank - 1) % size, (rank + 1) % size
    a = np.empty((m, n), dtype=np.float64, order="F")
    a[0, :] = 100 * rank + np.arange(1, n + 1)
    a[1:, :] = -9.0
    b = np.full((m, n), -1.0, dtype=np.float64, order="F")
    func(a=a, b=b, m=m, n=n, me=rank, dst=right, src=left, tag=7)

    np.testing.assert_array_equal(b[1, :], 100 * left + np.arange(1, n + 1, dtype=np.float64))
    np.testing.assert_array_equal(np.delete(b, 1, axis=0), np.full((m - 1, n), -1.0))
