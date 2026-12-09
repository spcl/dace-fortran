# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A section actual bound to an explicit-shape dummy stays usable as a whole array.

``call post_send(sbuf(:, k), n, req)`` against ``real(8) :: buf(n)`` makes ``buf`` a
``section_alias``: a name for ``sbuf(:, k)`` with no SDFG descriptor of its own.  A
subscripted use is spliced back onto ``sbuf``, but a whole-array use (an MPI buffer
argument) reached ``ctx.sdfg.arrays['buf']`` and raised ``KeyError``.
"""

from pathlib import Path

import pytest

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
    edges = [
        edge
        for state in sdfg.states()
        for node in state.nodes()
        if isinstance(node, Isend)
        for edge in state.in_edges(node)
        if edge.dst_conn == "_buffer"
    ]
    assert len(edges) == 1, f"expected one Isend buffer edge, got {len(edges)}"
    assert edges[0].data.data == "sbuf"
    # The column index must survive: the slab is sbuf[0:n, k-1], not the whole buffer.
    assert "k" in str(edges[0].data.subset), f"column index lost: {edges[0].data.subset}"


#: An indexed use of the section dummy: the element subscript must not be dropped.
_ELEMENT = """
module elem_mod
contains
subroutine post_send(buf, i, ierr)
  implicit none
  integer, intent(in) :: i
  integer, intent(out) :: ierr
  real(8), intent(in) :: buf(10)
  external :: MPI_Send
  call MPI_Send(buf(i), 1, 17, 0, 0, 0, ierr)
end subroutine post_send
end module elem_mod

subroutine run(sbuf, k, i)
  use elem_mod, only: post_send
  implicit none
  real(8), intent(inout) :: sbuf(10, 4)
  integer, intent(in) :: k, i
  integer :: ierr
  call post_send(sbuf(:, k), i, ierr)
end subroutine run
"""

#: A section OF a section dummy: ``middle`` forwards a slice of its own section dummy.
_CHAIN = """
module chain_mod
contains
subroutine inner(buf, n, req, ierr)
  implicit none
  integer, intent(in) :: n
  integer, intent(out) :: req, ierr
  real(8), intent(in) :: buf(n)
  external :: MPI_Isend
  call MPI_Isend(buf, n, 17, 0, 0, 0, req, ierr)
end subroutine inner

subroutine middle(buf, m, req, ierr)
  implicit none
  integer, intent(in) :: m
  integer, intent(out) :: req, ierr
  real(8), intent(in) :: buf(m)
  call inner(buf(1:m/2), m/2, req, ierr)
end subroutine middle
end module chain_mod

subroutine run(sbuf, k, m, req)
  use chain_mod, only: middle
  implicit none
  real(8), intent(inout) :: sbuf(10, 4)
  integer, intent(in) :: k, m
  integer, intent(out) :: req
  integer :: ierr
  call middle(sbuf(:, k), m, req, ierr)
end subroutine run
"""


def test_indexed_use_of_a_section_dummy_is_refused(tmp_path: Path):
    """``MPI_Send(buf(i), 1, ...)`` must not silently wire the whole column: the slab cannot carry ``i``."""
    with pytest.raises(NotImplementedError, match="indexed use"):
        build_sdfg(_ELEMENT, tmp_path / "sdfg", name="element", entry="run").build()


def test_section_of_a_section_dummy_is_refused(tmp_path: Path):
    """A section of a section is not spliced by section_alias_slab yet; it must name the chain, not KeyError."""
    with pytest.raises(NotImplementedError, match="chains through"):
        build_sdfg(_CHAIN, tmp_path / "sdfg", name="chain", entry="run").build()
