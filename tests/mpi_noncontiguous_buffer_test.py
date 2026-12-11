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
