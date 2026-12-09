# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A section actual bound to an explicit-shape dummy stays usable as a whole array.

``call post_send(sbuf(:, k), n, req)`` against ``real(8) :: buf(n)`` makes ``buf`` a
``section_alias``: a name for ``sbuf(:, k)`` with no SDFG descriptor of its own.  A
subscripted use is spliced back onto ``sbuf``, but a whole-array use (an MPI buffer
argument) reached ``ctx.sdfg.arrays['buf']`` and raised ``KeyError``.
"""

from pathlib import Path

from tests._util import build_sdfg

#: ICON's halo post_send shape: a column of a 2-D buffer passed to a rank-1 dummy that
#: hands the whole array to a nonblocking MPI call.
_SRC = """
module post_mod
contains
subroutine post_send(buf, n, req)
  implicit none
  integer, intent(in) :: n
  integer, intent(out) :: req
  real(8), intent(in) :: buf(n)
  integer :: ierr
  external :: MPI_Isend
  call MPI_Isend(buf, n, 17, 0, 0, 0, req, ierr)
end subroutine post_send
end module post_mod

subroutine run(sbuf, k, n)
  use post_mod, only: post_send
  implicit none
  real(8), intent(inout) :: sbuf(10, 4)
  integer, intent(in) :: k, n
  integer :: req
  call post_send(sbuf(:, k), n, req)
end subroutine run
"""


def test_section_actual_into_explicit_shape_dummy(tmp_path: Path):
    """The inlined dummy's MPI buffer resolves to the source array instead of a missing descriptor."""
    from dace.libraries.comm.nodes.isend import Isend

    sdfg = build_sdfg(_SRC, tmp_path / "sdfg", name="section_actual", entry="run").build()
    buffers = [
        edge.data.data
        for state in sdfg.states()
        for node in state.nodes()
        if isinstance(node, Isend)
        for edge in state.in_edges(node)
        if edge.dst_conn == "_buffer"
    ]
    assert buffers == ["sbuf"], f"expected the Isend buffer wired to sbuf, got {buffers}"
