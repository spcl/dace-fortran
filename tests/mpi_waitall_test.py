# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``MPI_Waitall`` over a request array lowers to a ``dace.libraries.comm`` ``Waitall`` node.

Recognises ``MPI_Waitall(count, array_of_requests, statuses, ierr)``, threaded after the
matching Isend/Irecv producers through the shared per-request opaque transient -- the array
analogue of ``mpi_wait`` -> ``Wait``. Lowering test only; no ranks required.
"""

from pathlib import Path

from tests._util import build_sdfg

#: nonblocking exchange, two requests in an array, completed by one MPI_Waitall -- the ICON
#: halo mpi_waitall(p_irequest, p_request, ...) shape in miniature
_WAITALL = """
module waitall_mod
contains
subroutine waitall_ring(buf, rbuf, n, dst, src, tag)
  implicit none
  integer, intent(in) :: n, dst, src, tag
  real(8), intent(inout) :: buf(n)
  real(8), intent(out) :: rbuf(n)
  integer :: ierr, requests(2)
  integer, parameter :: MPI_COMM_WORLD = 0
  integer, parameter :: MPI_DOUBLE_PRECISION = 17
  integer, parameter :: MPI_STATUSES_IGNORE = -1
  external :: MPI_Isend, MPI_Irecv, MPI_Waitall
  call MPI_Irecv(rbuf, n, MPI_DOUBLE_PRECISION, src, tag, MPI_COMM_WORLD, requests(1), ierr)
  call MPI_Isend(buf, n, MPI_DOUBLE_PRECISION, dst, tag, MPI_COMM_WORLD, requests(2), ierr)
  call MPI_Waitall(2, requests, MPI_STATUSES_IGNORE, ierr)
end subroutine waitall_ring
end module waitall_mod
"""


def test_mpi_waitall_lowers_to_waitall_libnode(tmp_path: Path):
    """``MPI_Waitall`` lowers to a ``dace.libraries.comm`` ``Waitall`` node beside the Isend/Irecv producers -- the only MPI nodes, none left external."""
    from dace.libraries.comm.nodes.node import CommNode
    from dace.libraries.comm.nodes.wait import Waitall

    sdfg = build_sdfg(_WAITALL, tmp_path / "sdfg", name="waitall", entry="waitall_mod::waitall_ring").build()
    waitall = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Waitall)]
    assert len(waitall) == 1
    mpi = sorted({type(n).__name__ for n, _ in sdfg.all_nodes_recursive() if isinstance(n, CommNode)})
    assert mpi == ["CommF2c", "FortranIrecv", "FortranIsend", "FortranWaitall"], (
        f"expected CommF2c and Fortran Irecv/Isend/Waitall MPI libnodes, got {mpi}"
    )


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
