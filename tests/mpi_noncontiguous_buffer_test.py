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

from dace_fortran import extended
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

COUNTED_ROW_PAIR = (
    ROW_PAIR.replace("m, n, dst, src, tag", "m, n, k, dst, src, tag")
    .replace("a(1, 1:n), n,", "a(1, 1:n), k,")
    .replace("b(2, 1:n), n,", "b(2, 1:n), k,")
)
COUNTED_ROW_RING = (
    ROW_RING.replace("m, n, me, dst, src, tag", "m, n, k, me, dst, src, tag")
    .replace("a(1, 1:n), n,", "a(1, 1:n), k,")
    .replace("b(2, 1:n), n,", "b(2, 1:n), k,")
)
ZERO_ROW_PAIR = ROW_PAIR.replace("1:n), n, MPI_DOUBLE_PRECISION", "1:n), 0, MPI_DOUBLE_PRECISION")

COUNTED_CONTIGUOUS_NONBLOCK_RING = """
module counted_nonblock_mod
contains
subroutine counted_nonblock(a, b, n, k, dst, src, tag)
  implicit none
  integer, intent(in) :: n, k, dst, src, tag
  real(8), intent(in) :: a(n)
  real(8), intent(inout) :: b(n)
  integer :: ierr, recv_req, send_req
  integer, parameter :: MPI_COMM_WORLD=0, MPI_DOUBLE_PRECISION=17, MPI_STATUS_IGNORE=-1
  external :: MPI_Isend, MPI_Irecv, MPI_Wait
  call mpi_irecv(b(1:n), k, MPI_DOUBLE_PRECISION, src, tag, MPI_COMM_WORLD, recv_req, ierr)
  call mpi_isend(a(1:n), k, MPI_DOUBLE_PRECISION, dst, tag, MPI_COMM_WORLD, send_req, ierr)
  call mpi_wait(recv_req, MPI_STATUS_IGNORE, ierr)
  call mpi_wait(send_req, MPI_STATUS_IGNORE, ierr)
end subroutine
end module
"""

MULTI_TRIPLET_SEND = """
module multi_triplet_mod
contains
subroutine multi_triplet(a, m, n, dst, tag)
  implicit none
  integer, intent(in) :: m, n, dst, tag
  real(8), intent(in) :: a(m, m, n)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD=0, MPI_DOUBLE_PRECISION=17
  external :: MPI_Send
  call mpi_send(a(1:2, 1:2, 1), 4, MPI_DOUBLE_PRECISION, dst, tag, MPI_COMM_WORLD, ierr)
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


REVERSE_RING = """
subroutine reverse_ring(a, b, me, dst, src, tag)
  implicit none
  real(8), intent(in) :: a(5)
  real(8), intent(inout) :: b(5)
  integer, intent(in) :: me, dst, src, tag
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUS_IGNORE = -1
  external :: MPI_Send, MPI_Recv
  if (me == 0) then
    call MPI_Send(a(5:1:-2), 3, MPI_DOUBLE_PRECISION, dst, tag, MPI_COMM_WORLD, ierr)
    call MPI_Recv(b(5:1:-2), 3, MPI_DOUBLE_PRECISION, src, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
  else
    call MPI_Recv(b(5:1:-2), 3, MPI_DOUBLE_PRECISION, src, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
    call MPI_Send(a(5:1:-2), 3, MPI_DOUBLE_PRECISION, dst, tag, MPI_COMM_WORLD, ierr)
  end if
end subroutine
"""


REVERSE_MULTIDIM_SEND = """
subroutine reverse_multidim_send(buf, dest, tag, ierr)
  implicit none
  real(8), intent(in) :: buf(5, 1)
  integer, intent(in) :: dest, tag
  integer, intent(out) :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Send
  call MPI_Send(buf(5:1:-2, 1), 3, MPI_DOUBLE_PRECISION, dest, tag, MPI_COMM_WORLD, ierr)
end subroutine
"""

REVERSE_MULTIDIM_RING = """
subroutine reverse_multidim_ring(a, b, me, dst, src, tag)
  implicit none
  real(8), intent(in) :: a(5, 1)
  real(8), intent(inout) :: b(5, 1)
  integer, intent(in) :: me, dst, src, tag
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUS_IGNORE = -1
  external :: MPI_Send, MPI_Recv
  if (me == 0) then
    call MPI_Send(a(5:1:-2, 1), 3, MPI_DOUBLE_PRECISION, dst, tag, MPI_COMM_WORLD, ierr)
    call MPI_Recv(b(5:1:-2, 1), 3, MPI_DOUBLE_PRECISION, src, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
  else
    call MPI_Recv(b(5:1:-2, 1), 3, MPI_DOUBLE_PRECISION, src, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
    call MPI_Send(a(5:1:-2, 1), 3, MPI_DOUBLE_PRECISION, dst, tag, MPI_COMM_WORLD, ierr)
  end if
end subroutine
"""


BAD_PACKED_RECV = """
subroutine bad_packed_recv(buf, ncount, ierr)
  implicit none
  real(8), intent(inout) :: buf(5)
  integer, intent(in) :: ncount
  integer, intent(out) :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUS_IGNORE = -1
  external :: MPI_Recv
  call MPI_Recv(buf(1:5:2), ncount, MPI_DOUBLE_PRECISION, 0, 7, MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
end subroutine
"""


BAD_PACKED_SEND = """
subroutine bad_packed_send(buf, ncount, ierr)
  implicit none
  real(8), intent(in) :: buf(5)
  integer, intent(in) :: ncount
  integer, intent(out) :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Send
  call MPI_Send(buf(1:5:2), ncount, MPI_DOUBLE_PRECISION, 0, 7, MPI_COMM_WORLD, ierr)
end subroutine
"""


PROC_NULL_PACKED_RECV = """
subroutine proc_null_packed_recv(buf, ierr)
  implicit none
  real(8), intent(inout) :: buf(5)
  integer, intent(out) :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUS_IGNORE = -1
  integer, parameter :: MPI_PROC_NULL = -2
  external :: MPI_Recv
  call MPI_Recv(buf(1:5:2), 3, MPI_DOUBLE_PRECISION, MPI_PROC_NULL, 0, &
                MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
end subroutine
"""


SHORT_PACKED_RECV = """
subroutine short_packed_recv(sbuf, rbuf, me, ierr)
  implicit none
  real(8), intent(in) :: sbuf(1)
  real(8), intent(inout) :: rbuf(5)
  integer, intent(in) :: me
  integer, intent(out) :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUS_IGNORE = -1
  external :: MPI_Send, MPI_Recv
  if (me == 0) then
    call MPI_Send(sbuf, 1, MPI_DOUBLE_PRECISION, 1, 76, MPI_COMM_WORLD, ierr)
  else
    call MPI_Recv(rbuf(1:5:2), 3, MPI_DOUBLE_PRECISION, 0, 76, &
                  MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
  end if
end subroutine
"""


TRUNCATED_PACKED_RECV = """
subroutine truncated_packed_recv(sbuf, rbuf, me, ierr)
  implicit none
  real(8), intent(in) :: sbuf(4)
  real(8), intent(inout) :: rbuf(6)
  integer, intent(in) :: me
  integer, intent(out) :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUS_IGNORE = -1
  external :: MPI_Send, MPI_Recv
  if (me == 0) then
    call MPI_Send(sbuf, 4, MPI_DOUBLE_PRECISION, 1, 77, MPI_COMM_WORLD, ierr)
  else
    call MPI_Recv(rbuf(1:6:2), 3, MPI_DOUBLE_PRECISION, 0, 77, &
                  MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)
  end if
end subroutine
"""


PADDED_STRIDED_GATHER = """
subroutine padded_strided_gather(sbuf, rbuf, ierr)
  implicit none
  real(8), intent(in) :: sbuf(1)
  real(8), intent(inout) :: rbuf(5)
  integer, intent(out) :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Gather
  call MPI_Gather(sbuf, 1, MPI_DOUBLE_PRECISION, rbuf(1:5:2), 1, &
                  MPI_DOUBLE_PRECISION, 0, MPI_COMM_WORLD, ierr)
end subroutine
"""


PADDED_STRIDED_ALLTOALL = """
subroutine padded_strided_alltoall(sbuf, rbuf, ierr)
  implicit none
  real(8), intent(in) :: sbuf(4)
  real(8), intent(inout) :: rbuf(9)
  integer, intent(out) :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Alltoall
  call MPI_Alltoall(sbuf, 2, MPI_DOUBLE_PRECISION, rbuf(1:9:2), 2, &
                    MPI_DOUBLE_PRECISION, MPI_COMM_WORLD, ierr)
end subroutine
"""


SEND_ANY_TAG = """
subroutine send_any_tag(buf)
  implicit none
  real(8), intent(in) :: buf(1)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_ANY_TAG = -1
  external :: MPI_Send
  call MPI_Send(buf, 1, MPI_DOUBLE_PRECISION, 0, MPI_ANY_TAG, MPI_COMM_WORLD, ierr)
end subroutine
"""


ROOTED_ROW_REDUCE = """
module rooted_row_mod
  integer :: mpi_sum = 1
contains
subroutine rooted_row_reduce(a, b, m, n)
  implicit none
  integer, intent(in) :: m, n
  real(8), intent(in) :: a(m, n)
  real(8), intent(inout) :: b(m, n)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Reduce
  call MPI_Reduce(a(1, 1:n), b(2, 1:n), n, MPI_DOUBLE_PRECISION, mpi_sum, 0, MPI_COMM_WORLD, ierr)
end subroutine
end module
"""


def built_row_pair(tmp_path: Path) -> dace.SDFG:
    """Build the blocking row send and receive."""
    return build_sdfg(ROW_PAIR, tmp_path / "row_pair", name="row_pair", entry="row_pair_mod::row_pair").build()


def buffer_memlets(sdfg: dace.SDFG) -> list[dace.Memlet]:
    """Memlets on the ``_buffer`` connectors of every point-to-point transfer node."""
    from dace.libraries.comm.nodes.irecv import Irecv
    from dace.libraries.comm.nodes.isend import Isend
    from dace.libraries.comm.nodes.recv import Recv
    from dace.libraries.comm.nodes.send import Send

    return [
        e.data
        for state in sdfg.states()
        for node in state.nodes()
        if isinstance(node, (Send, Recv, Isend, Irecv))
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


def test_count_limits_packed_buffers_and_copies(tmp_path: Path):
    """Count ``k`` limits both transfers and is guarded against the full packed row section's extent."""
    sdfg = build_sdfg(
        COUNTED_ROW_PAIR, tmp_path / "counted_row_pair", name="counted_row_pair", entry="row_pair_mod::row_pair"
    ).build()
    memlets = buffer_memlets(sdfg)
    assert len(memlets) == 2
    assert all(m.data.startswith("__mpi_pack_") for m in memlets)
    count_data = [
        e.data.data
        for state in sdfg.states()
        for node in state.nodes()
        if type(node).__name__ in {"FortranSend", "FortranRecv"}
        for e in state.all_edges(node)
        if "_count" in (e.src_conn, e.dst_conn)
    ]
    assert count_data == ["k", "k"]
    sdfg.expand_library_nodes()
    code = "\n".join(c.clean_code for c in sdfg.generate_code())
    assert code.count("explicit count exceeds the buffer section extent") == 2
    # DaCe extended writes ``k`` in the call, DaCe copies it to the connector's local first
    if extended.available():
        assert code.count("int(k)") == 2
    else:
        assert code.count("int _count = k;") == code.count("int(_count)") == 2


def test_zero_count_moves_no_row_elements(tmp_path: Path):
    """A literal zero reaches both MPI operations; no row element is transferred or unpacked."""
    sdfg = build_sdfg(
        ZERO_ROW_PAIR, tmp_path / "zero_row_pair", name="zero_row_pair", entry="row_pair_mod::row_pair"
    ).build()
    memlets = buffer_memlets(sdfg)
    assert len(memlets) == 2
    assert all(m.data.startswith("__mpi_pack_") for m in memlets)
    sdfg.expand_library_nodes()
    code = "\n".join(c.clean_code for c in sdfg.generate_code())
    assert code.count(" = 0;") >= 2
    if extended.available():
        assert code.count("constexpr int _mpi_count_") == 2
        assert code.count("int(_mpi_count_") == 2
    else:
        assert code.count("int _count = _mpi_count_") == code.count("int(_count)") == 2
    assert "MPI_Get_count" in code


def test_count_limits_contiguous_nonblocking_buffers(tmp_path: Path):
    """Contiguous ``Isend``/``Irecv`` sections use their explicit count without a temporary."""
    sdfg = build_sdfg(
        COUNTED_CONTIGUOUS_NONBLOCK_RING,
        tmp_path / "counted_nonblock",
        name="counted_nonblock",
        entry="counted_nonblock_mod::counted_nonblock",
    ).build()
    memlets = buffer_memlets(sdfg)
    assert {m.data for m in memlets} == {"a", "b"}
    volumes = [m.subset.num_elements_exact() for m in memlets]
    assignments = {
        name: str(value) for edge in sdfg.all_interstate_edges() for name, value in edge.data.assignments.items()
    }
    assert len(volumes) == 2
    assert all(assignments.get(str(volume)) == "k" for volume in volumes), volumes


def test_multi_triplet_full_section_is_packed(tmp_path: Path):
    """A count equal to the extent transfers the complete multi-triplet section through its packed transient."""
    sdfg = build_sdfg(
        MULTI_TRIPLET_SEND,
        tmp_path / "multi_triplet",
        name="multi_triplet",
        entry="multi_triplet_mod::multi_triplet",
    ).build()
    sdfg.validate()
    memlets = buffer_memlets(sdfg)
    assert len(memlets) == 1
    assert memlets[0].data.startswith("__mpi_pack_")
    assert memlets[0].subset.num_elements_exact() == 4


def test_row_exchange_emits_no_derived_datatype(tmp_path: Path):
    """The expanded MPI calls send and receive the row with count and datatype only: no ``MPI_Type_vector``."""
    sdfg = built_row_pair(tmp_path)
    sdfg.expand_library_nodes()
    code = "\n".join(c.clean_code for c in sdfg.generate_code())
    assert "MPI_Send(" in code and "MPI_Recv(" in code, "the expanded code issues no MPI_Send/MPI_Recv"
    assert "MPI_Get_count" in code, "packed receives must distinguish written elements from untouched padding"
    assert "MPI_Type_vector" not in code


STRIDED_ISEND = """
subroutine strided_isend(a, req)
  implicit none
  real(8), intent(in) :: a(5)
  integer, intent(out) :: req
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17
  external :: MPI_Isend
  call MPI_Isend(a(1:5:2), 3, MPI_DOUBLE_PRECISION, 0, 7, MPI_COMM_WORLD, req, ierr)
end subroutine
"""


def test_multidimensional_reverse_section_uses_sign_aware_extent(tmp_path: Path):
    sdfg = build_sdfg(
        REVERSE_MULTIDIM_SEND,
        tmp_path / "reverse_multidim",
        name="reverse_multidim_send",
        entry="reverse_multidim_send",
    ).build()
    sdfg.validate()


def test_any_tag_is_rejected_for_send(tmp_path: Path):
    with pytest.raises(NotImplementedError, match="invalid literal tag"):
        build_sdfg(SEND_ANY_TAG, tmp_path / "send_any_tag", name="send_any_tag", entry="send_any_tag").build()


def test_strided_rooted_receive_is_rejected_at_build(tmp_path: Path, capfd: pytest.CaptureFixture[str]):
    """Off-root ranks must not copy an untouched temporary back into a receive buffer MPI ignores."""
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(
            ROOTED_ROW_REDUCE,
            tmp_path / "rooted_row_reduce",
            name="rooted_row_reduce",
            entry="rooted_row_mod::rooted_row_reduce",
        ).build()
    assert "cannot model a copy-in/copy-out pair" in capfd.readouterr().err


def test_strided_one_dimensional_isend_is_rejected_at_build(tmp_path: Path):
    """The explicit count must not turn ``a(1:5:2)`` into the contiguous prefix ``a(1:3)``."""
    with pytest.raises(NotImplementedError, match="non-contiguous"):
        build_sdfg(STRIDED_ISEND, tmp_path / "strided_isend", name="strided_isend", entry="strided_isend").build()


def test_strided_row_isend_is_rejected_at_build(tmp_path: Path):
    """A non-blocking send of a strided row stops the build: its packed copy would not outlive the request."""
    with pytest.raises(NotImplementedError, match="contiguous"):
        build_sdfg(ROW_ISEND, tmp_path / "row_isend", name="row_isend", entry="row_isend_mod::row_isend").build()


_WHOLE_2D_COUNT = """
module whole2d_mod
contains
subroutine whole2d(a, n1, n2, dst, tag)
  implicit none
  integer, intent(in) :: n1, n2, dst, tag
  real(8), intent(in) :: a(n1, n2)
  integer :: ierr, cnt
  integer, parameter :: MPI_COMM_WORLD=0, MPI_DOUBLE_PRECISION=17
  external :: MPI_Send
  cnt = n1 * n2
  call mpi_send(a, cnt, MPI_DOUBLE_PRECISION, dst, tag, MPI_COMM_WORLD, ierr)
end subroutine
end module whole2d_mod
"""

_WHOLE_2D_OPAQUE_COUNT = """
module whole2d_opaque_mod
contains
subroutine whole2d_opaque(a, n1, n2, dst, tag)
  implicit none
  integer, intent(in) :: n1, n2, dst, tag
  real(8), intent(in) :: a(n1, n2)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD=0, MPI_DOUBLE_PRECISION=17
  external :: MPI_Send, get_n
  integer :: get_n
  call mpi_send(a, get_n(), MPI_DOUBLE_PRECISION, dst, tag, MPI_COMM_WORLD, ierr)
end subroutine
end module whole2d_opaque_mod
"""


def test_whole_array_count_stays_rank_shaped(tmp_path: Path):
    """A whole-array 2-D buffer with a full-size count keeps a rank-2 memlet.

    Regression: resolving the count but emitting a flat ``0:count`` subset is
    rank-invalid on a multi-dim array (InvalidSDFGEdgeError). The bridge only
    narrows rank-1 whole arrays; anything else stays a whole-array transfer.
    """
    sdfg = build_sdfg(_WHOLE_2D_COUNT, tmp_path / "whole_2d", name="whole_2d", entry="whole2d_mod::whole2d").build()
    sdfg.validate()
    memlets = buffer_memlets(sdfg)
    assert len(memlets) == 1, f"expected one Send buffer edge, got {memlets}"
    assert memlets[0].data == "a", f"whole-array buffer must stay on the array, got {memlets[0].data}"
    assert len(memlets[0].subset.ranges) == 2, f"2-D buffer needs a rank-2 subset: {memlets[0].subset}"


def test_whole_array_opaque_count_stays_whole_array(tmp_path: Path):
    """A multi-dim whole-array buffer with an unrecoverable count (opaque call
    result) falls back to a rank-valid whole-array transfer instead of a
    rank-invalid flat ``0:count`` subset. Like raw MPI this trusts the caller
    that the count covers the buffer; the rank guard keeps the SDFG valid."""
    sdfg = build_sdfg(
        _WHOLE_2D_OPAQUE_COUNT,
        tmp_path / "whole_2d_opaque",
        name="whole_2d_opaque",
        entry="whole2d_opaque_mod::whole2d_opaque",
    ).build()
    sdfg.validate()
    memlets = buffer_memlets(sdfg)
    assert len(memlets) == 1, f"expected one Send buffer edge, got {memlets}"
    assert memlets[0].data == "a", f"whole-array buffer must stay on the array, got {memlets[0].data}"
    assert len(memlets[0].subset.ranges) == 2, f"2-D buffer needs a rank-2 subset: {memlets[0].subset}"


_WHOLE_1D_COMPUTED_COUNT = """
module whole1d_computed_mod
contains
subroutine whole1d_computed(a, n, k, dst, tag)
  implicit none
  integer, intent(in) :: n, k, dst, tag
  real(8), intent(in) :: a(n)
  integer :: ierr
  integer, parameter :: MPI_COMM_WORLD=0, MPI_DOUBLE_PRECISION=17
  external :: MPI_Send
  call mpi_send(a, k * k + 1, MPI_DOUBLE_PRECISION, dst, tag, MPI_COMM_WORLD, ierr)
end subroutine
end module whole1d_computed_mod
"""


def test_whole_array_computed_count_narrows_exactly(tmp_path: Path):
    """A whole-array 1-D buffer with an inline computed count transfers exactly
    that prefix: the bridge recovers the expression (``k*k+1``) instead of
    silently sending the whole array or leaking a compiler temporary."""
    sdfg = build_sdfg(
        _WHOLE_1D_COMPUTED_COUNT,
        tmp_path / "whole_1d_computed",
        name="whole_1d_computed",
        entry="whole1d_computed_mod::whole1d_computed",
    ).build()
    sdfg.validate()
    memlets = buffer_memlets(sdfg)
    assert len(memlets) == 1, f"expected one Send buffer edge, got {memlets}"
    assert len(memlets[0].subset.ranges) == 1, f"1-D buffer needs a rank-1 subset: {memlets[0].subset}"
    bound = str(memlets[0].subset.max_element()[0] + 1)
    assignments = {
        name: str(value) for edge in sdfg.all_interstate_edges() for name, value in edge.data.assignments.items()
    }
    from dace.sdfg.nodes import Tasklet

    source = assignments[bound]
    definitions = [
        node.code.as_string
        for state in sdfg.states()
        for node in state.nodes()
        if isinstance(node, Tasklet) and node.label == f"set_{source}"
    ]
    assert definitions == ["_out = ((_in_k * _in_k) + 1)"], (assignments, definitions)


@pytest.mark.parametrize(
    ("source", "name"),
    [
        (PADDED_STRIDED_GATHER, "padded_strided_gather"),
        (PADDED_STRIDED_ALLTOALL, "padded_strided_alltoall"),
    ],
)
def test_packed_collectives_with_ignored_or_padded_outputs_are_rejected(
    tmp_path: Path, source: str, name: str, capfd: pytest.CaptureFixture[str]
):
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(source, tmp_path / name, name=name, entry=name).build()
    assert "cannot model a copy-in/copy-out pair" in capfd.readouterr().err


@pytest.mark.mpi
def test_failed_packed_receive_preserves_original_buffer(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2

    def build():
        return build_sdfg(
            BAD_PACKED_RECV, tmp_path / "bad_packed_recv", name="bad_packed_recv", entry="bad_packed_recv"
        ).build()

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    buf = np.arange(1, 6, dtype=np.float64)
    ierr = np.full(1, -9, dtype=np.int32)
    previous = comm.Get_errhandler()
    comm.Set_errhandler(MPI.ERRORS_RETURN)
    try:
        func(buf=buf, ncount=-1, ierr=ierr)
    finally:
        comm.Set_errhandler(previous)
    assert ierr[0] == MPI.ERR_COUNT
    np.testing.assert_array_equal(buf, np.arange(1, 6, dtype=np.float64))


@pytest.mark.mpi
def test_failed_packed_send_returns_the_original_count_to_mpi(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2

    def build():
        return build_sdfg(
            BAD_PACKED_SEND, tmp_path / "bad_packed_send", name="bad_packed_send", entry="bad_packed_send"
        ).build()

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    buf = np.arange(1, 6, dtype=np.float64)
    ierr = np.full(1, -9, dtype=np.int32)
    previous = comm.Get_errhandler()
    comm.Set_errhandler(MPI.ERRORS_RETURN)
    try:
        func(buf=buf, ncount=-1, ierr=ierr)
    finally:
        comm.Set_errhandler(previous)
    assert ierr[0] == MPI.ERR_COUNT


@pytest.mark.mpi
def test_proc_null_packed_receive_preserves_original_buffer(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2

    def build():
        return build_sdfg(
            PROC_NULL_PACKED_RECV, tmp_path / "proc_null", name="proc_null_packed_recv", entry="proc_null_packed_recv"
        ).build()

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    buf = np.arange(1, 6, dtype=np.float64)
    ierr = np.full(1, -9, dtype=np.int32)
    func(buf=buf, ierr=ierr)
    assert ierr[0] == MPI.SUCCESS
    np.testing.assert_array_equal(buf, np.arange(1, 6, dtype=np.float64))


@pytest.mark.mpi
def test_short_packed_receive_preserves_unreceived_elements(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_sdfg(
            SHORT_PACKED_RECV, tmp_path / "short", name="short_packed_recv", entry="short_packed_recv"
        ).build()

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    sbuf = np.array([42.0])
    rbuf = np.full(5, -7.0)
    ierr = np.full(1, -9, dtype=np.int32)
    func(sbuf=sbuf, rbuf=rbuf, me=rank, ierr=ierr)
    want = np.full(5, -7.0)
    if rank == 1:
        want[0] = 42.0
    assert ierr[0] == MPI.SUCCESS
    np.testing.assert_array_equal(rbuf, want)


@pytest.mark.mpi
def test_truncated_packed_receive_copies_every_received_element(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_sdfg(
            TRUNCATED_PACKED_RECV,
            tmp_path / "truncated",
            name="truncated_packed_recv",
            entry="truncated_packed_recv",
        ).build()

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    sbuf = np.array([41.0, 42.0, 43.0, 44.0])
    rbuf = np.full(6, -7.0)
    ierr = np.full(1, -9, dtype=np.int32)
    previous = comm.Get_errhandler()
    comm.Set_errhandler(MPI.ERRORS_RETURN)
    try:
        func(sbuf=sbuf, rbuf=rbuf, me=rank, ierr=ierr)
    finally:
        comm.Set_errhandler(previous)
    want = np.full(6, -7.0)
    if rank == 1:
        want[::2] = [41.0, 42.0, 43.0]
        assert ierr[0] == MPI.ERR_TRUNCATE
    else:
        assert ierr[0] == MPI.SUCCESS
    np.testing.assert_array_equal(rbuf, want)


@pytest.mark.mpi
def test_reverse_sections_exchange_all_selected_elements(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_sdfg(REVERSE_RING, tmp_path / "reverse_ring", name="reverse_ring", entry="reverse_ring").build()

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    a = np.arange(1, 6, dtype=np.float64) + 100 * rank
    b = np.full(5, -9.0)
    func(a=a, b=b, me=rank, dst=1 - rank, src=1 - rank, tag=61)
    want = np.full(5, -9.0)
    want[[4, 2, 0]] = np.array([5, 3, 1], dtype=np.float64) + 100 * (1 - rank)
    np.testing.assert_array_equal(b, want)


@pytest.mark.mpi
def test_multidimensional_reverse_sections_exchange_all_selected_elements(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def build():
        return build_sdfg(
            REVERSE_MULTIDIM_RING,
            tmp_path / "reverse_multidim_ring",
            name="reverse_multidim_ring",
            entry="reverse_multidim_ring",
        ).build()

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    a = np.arange(1, 6, dtype=np.float64).reshape((5, 1), order="F") + 100 * rank
    b = np.full((5, 1), -9.0, order="F")
    func(a=a, b=b, me=rank, dst=1 - rank, src=1 - rank, tag=62)
    want = np.full((5, 1), -9.0, order="F")
    want[[4, 2, 0], 0] = np.array([5, 3, 1], dtype=np.float64) + 100 * (1 - rank)
    np.testing.assert_array_equal(b, want)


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


@pytest.mark.mpi
@pytest.mark.parametrize(
    ("source", "entry"),
    [
        (COUNTED_ROW_RING, "row_ring_mod::row_ring"),
        (COUNTED_CONTIGUOUS_NONBLOCK_RING, "counted_nonblock_mod::counted_nonblock"),
    ],
)
def test_counted_prefix_arrives_and_suffix_is_untouched(tmp_path: Path, source: str, entry: str):
    """The explicit count limits blocking and nonblocking sections, including count zero."""
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    assert size >= 2, "row exchange needs >= 2 ranks (mpirun --oversubscribe -n 2 ...)"

    nonblocking = source == COUNTED_CONTIGUOUS_NONBLOCK_RING

    def build():
        s = build_sdfg(source, tmp_path / "counted", entry=entry).build()
        s.name = "mpi_counted_nonblock" if nonblocking else "mpi_counted_row_ring"
        return s

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    m, n = 4, 6
    left, right = (rank - 1) % size, (rank + 1) % size
    values = 100 * rank + np.arange(1, n + 1)
    expected = 100 * left + np.arange(1, n + 1, dtype=np.float64)
    a = np.array(values, dtype=np.float64) if nonblocking else np.full((m, n), -9.0, dtype=np.float64, order="F")
    if not nonblocking:
        a[0, :] = values
    for k in (0, 3):
        b = np.full(a.shape, -1.0, dtype=np.float64, order="F")
        if nonblocking:
            func(a=a, b=b, n=n, k=k, dst=right, src=left, tag=7 + k)
            assert np.array_equal(b[:k], expected[:k])
            assert np.array_equal(b[k:], np.full(n - k, -1.0))
        else:
            func(a=a, b=b, m=m, n=n, k=k, me=rank, dst=right, src=left, tag=7 + k)
            assert np.array_equal(b[1, :k], expected[:k])
            assert np.array_equal(b[1, k:], np.full(n - k, -1.0))
            assert np.array_equal(np.delete(b, 1, axis=0), np.full((m - 1, n), -1.0))
