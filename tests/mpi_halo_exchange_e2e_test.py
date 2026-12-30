# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An ICON-shaped halo exchange: element-actual buffers, integer request handles, a runtime Waitall count.

ICON's ``exchange_data`` receives each neighbour's slab into ``recv_buf(1, irs)`` with ``p_count=icount`` (sequence
association: ``icount`` elements from that element on), keeps the Isend request in a scalar ``out_request`` that it
copies into ``p_request(p_irequest)``, and completes all of them with ``mpi_waitall(p_irequest, p_request, ...)``.
The lowering used to pass every slab as the whole buffer from its base, keep requests in a one-element transient
(the request array was allocatable, so its extent was unknown), and wait on one request.  With one neighbour that
happens to work; with two or more, MPI_ERR_TRUNCATE or heap corruption followed (ICON solve_nh at 4 and 8 ranks,
ault 933676).

Run the numeric test under mpirun with >= 2 ranks::

    mpirun --oversubscribe -n 3 python -m pytest -m mpi -p no:cacheprovider tests/mpi_halo_exchange_e2e_test.py
"""

import re
from pathlib import Path

import numpy as np
import pytest

from dace_fortran.pipelines import optimize
from tests._util import build_on_root, build_sdfg

# Column k goes to neighbour nbr(k) with tag k; the slab from nbr(k) arrives into column k with tag 3 - k (that
# neighbour's column pointing back here), so two ranks are enough (left == right) without the tags colliding.
_HALO = """
module halo_mod
contains
subroutine halo(sbuf, rbuf, n, nbr, reqs, nreqmax)
  implicit none
  integer, intent(in) :: n, nreqmax, nbr(2)
  real(8), intent(inout) :: sbuf(n, 2)
  real(8), intent(out) :: rbuf(n, 2)
  integer, intent(inout) :: reqs(nreqmax)
  integer, parameter :: MPI_COMM_WORLD=0, MPI_DOUBLE_PRECISION=17, MPI_STATUS_SIZE=6
  integer :: k, nreq, icount, itag, out_request, ierr, stats(MPI_STATUS_SIZE*4)
  external :: MPI_Isend, MPI_Irecv, MPI_Waitall
  nreq = 0
  do k = 1, 2
    icount = n
    itag = 3 - k
    nreq = nreq + 1
    call mpi_irecv(rbuf(1, k), icount, MPI_DOUBLE_PRECISION, nbr(k), itag, MPI_COMM_WORLD, reqs(nreq), ierr)
  end do
  do k = 1, 2
    icount = n
    call mpi_isend(sbuf(1, k), icount, MPI_DOUBLE_PRECISION, nbr(k), k, MPI_COMM_WORLD, out_request, ierr)
    nreq = nreq + 1
    reqs(nreq) = out_request
  end do
  call mpi_waitall(nreq, reqs, stats, ierr)
end subroutine
end module
"""


def test_each_slab_travels_as_its_own_column_not_the_whole_buffer(tmp_path: Path):
    """Every Isend/Irecv buffer memlet covers fewer elements than the buffer: one column per neighbour."""
    from dace.libraries.comm.nodes.irecv import Irecv
    from dace.libraries.comm.nodes.isend import Isend

    sdfg = build_sdfg(_HALO, tmp_path / "halo", name="halo", entry="halo_mod::halo").build()
    slabs = [
        (e.data.subset.num_elements(), sdfg.arrays[e.data.data].total_size)
        for state in sdfg.states()
        for node in state.nodes()
        if isinstance(node, (Irecv, Isend))
        for e in state.all_edges(node)
        if "_buffer" in (e.src_conn, e.dst_conn)
    ]
    assert len(slabs) == 2, f"expected one Irecv and one Isend, got {len(slabs)} buffer edges"
    assert all(slab != whole for slab, whole in slabs), f"a slab spans the whole buffer: {slabs}"


@pytest.mark.mpi
def test_every_neighbour_slab_arrives_in_its_column(tmp_path: Path):
    """Both columns hold the neighbour's matching slab on every rank, and every request handle is MPI_REQUEST_NULL
    after the Waitall."""
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    assert size >= 2, "halo exchange needs >= 2 ranks (mpirun --oversubscribe -n 3 ...)"

    def build():
        s = build_sdfg(_HALO, tmp_path / "halo", name="halo", entry="halo_mod::halo").build()
        s.name = "mpi_halo"
        return s

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    n, left, right = 5, (rank - 1) % size, (rank + 1) % size
    sbuf = np.empty((n, 2), dtype=np.float64, order="F")
    sbuf[:, 0], sbuf[:, 1] = 100 * rank + 1, 100 * rank + 2
    rbuf = np.zeros((n, 2), dtype=np.float64, order="F")
    reqs = np.full(8, -7, dtype=np.int32)
    func(sbuf=sbuf, rbuf=rbuf, n=n, nbr=np.array([left, right], dtype=np.int32), reqs=reqs, nreqmax=8)

    np.testing.assert_array_equal(rbuf[:, 0], np.full(n, 100 * left + 2.0))
    np.testing.assert_array_equal(rbuf[:, 1], np.full(n, 100 * right + 1.0))
    np.testing.assert_array_equal(reqs[:4], np.full(4, MPI.REQUEST_NULL.py2f(), dtype=np.int32))


# ICON packs into a local ``send_buf`` and also exchanges an empty single-precision slab (``ndim2tot_sp = 0``).
# The lowering freed the local send buffer before the Waitall (MPI still owned it), and sized the empty slab with
# ``int_ceil(0, 0)``, which emitted ``MPI_Type_vector(NAN, ...)`` (ICON solve_nh "double free or corruption" at 4
# and 8 ranks, ault 933707).
_HALO_LOCAL = """
module halo_local_mod
contains
subroutine halo_local(rbuf, n, nbr, reqs, nreqmax, me)
  implicit none
  integer, intent(in) :: n, nreqmax, nbr(2), me
  real(8), intent(out) :: rbuf(n, 2)
  integer, intent(inout) :: reqs(nreqmax)
  integer, parameter :: MPI_COMM_WORLD=0, MPI_DOUBLE_PRECISION=17, MPI_REAL=13, MPI_STATUS_SIZE=6
  real(8) :: sbuf(n, 2)
  real(4) :: ssp(0, 2), rsp(0, 2)
  integer :: k, nreq, icount, ierr, stats(MPI_STATUS_SIZE*8)
  external :: MPI_Isend, MPI_Irecv, MPI_Waitall
  nreq = 0
  ssp = 0.0
  do k = 1, 2
    sbuf(:, k) = 100 * me + k
  end do
  do k = 1, 2
    icount = n
    nreq = nreq + 1
    call mpi_irecv(rbuf(1, k), icount, MPI_DOUBLE_PRECISION, nbr(k), 3 - k, MPI_COMM_WORLD, reqs(nreq), ierr)
    nreq = nreq + 1
    call mpi_irecv(rsp(1, k), 0, MPI_REAL, nbr(k), 13 - k, MPI_COMM_WORLD, reqs(nreq), ierr)
  end do
  do k = 1, 2
    icount = n
    nreq = nreq + 1
    call mpi_isend(sbuf(1, k), icount, MPI_DOUBLE_PRECISION, nbr(k), k, MPI_COMM_WORLD, reqs(nreq), ierr)
    nreq = nreq + 1
    call mpi_isend(ssp(1, k), 0, MPI_REAL, nbr(k), 10 + k, MPI_COMM_WORLD, reqs(nreq), ierr)
  end do
  call mpi_waitall(nreq, reqs, stats, ierr)
end subroutine
end module
"""


def test_waitall_holds_the_local_send_buffer_and_empty_slabs_stay_finite(tmp_path: Path):
    """The Waitall reads and writes the in-flight buffers (the local send buffer is freed after the wait), every
    MPI node reads the ``__mpi_order`` token, and no buffer subset of the empty single-precision slab is NaN."""
    import sympy
    from dace.libraries.comm.nodes.irecv import Irecv
    from dace.libraries.comm.nodes.isend import Isend
    from dace.libraries.comm.nodes.wait import Waitall

    sdfg = build_sdfg(_HALO_LOCAL, tmp_path / "halo_local", name="halo_local", entry="halo_local_mod::halo_local")
    sdfg = sdfg.build()
    sizes = [
        e.data.subset.num_elements()
        for state in sdfg.states()
        for node in state.nodes()
        if isinstance(node, (Irecv, Isend))
        for e in state.all_edges(node)
        if "_buffer" in (e.src_conn, e.dst_conn)
    ]
    assert len(sizes) == 4, f"expected two Irecv and two Isend, got {len(sizes)} buffer edges"
    assert not any(sympy.sympify(s).has(sympy.nan, sympy.zoo) for s in sizes), f"NaN slab size: {sizes}"
    ((wait_state, waitall),) = [(s, x) for s in sdfg.states() for x in s.nodes() if isinstance(x, Waitall)]
    held = {e.data.data for e in wait_state.in_edges(waitall)} & {e.data.data for e in wait_state.out_edges(waitall)}
    assert {"sbuf", "rbuf"} <= held, f"the Waitall does not read and write the in-flight buffers: {sorted(held)}"
    assert sdfg.arrays["sbuf"].transient
    posts = [(s, x) for s in sdfg.states() for x in s.nodes() if isinstance(x, (Irecv, Isend, Waitall))]
    untokened = [x.label for s, x in posts if "__mpi_order" not in {e.data.data for e in s.in_edges(x)}]
    assert not untokened, f"MPI nodes outside the __mpi_order chain: {untokened}"


def test_empty_slab_needs_no_derived_datatype(tmp_path: Path):
    """The empty single-precision slab travels as count 0 from its element: no ``MPI_Type_vector`` (which came out
    as ``MPI_Type_vector(NAN, 0, 0, ...)``) and no NaN anywhere in the generated code."""
    sdfg = build_sdfg(_HALO_LOCAL, tmp_path / "halo_local", name="halo_local", entry="halo_local_mod::halo_local")
    sdfg = sdfg.build()
    sdfg.expand_library_nodes()
    code = "\n".join(c.clean_code for c in sdfg.generate_code())
    assert "MPI_Type_vector" not in code
    assert "NAN" not in code


@pytest.mark.mpi
def test_local_send_buffer_reaches_both_neighbours(tmp_path: Path):
    """With the send buffer local to the routine and empty sp slabs alongside, both columns hold the neighbour's
    matching slab on every rank."""
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    assert size >= 2, "halo exchange needs >= 2 ranks (mpirun --oversubscribe -n 3 ...)"

    def build():
        s = build_sdfg(_HALO_LOCAL, tmp_path / "halo_local", name="halo_local", entry="halo_local_mod::halo_local")
        s = s.build()
        s.name = "mpi_halo_local"
        return s

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    n, left, right = 70000, (rank - 1) % size, (rank + 1) % size
    rbuf = np.zeros((n, 2), dtype=np.float64, order="F")
    reqs = np.full(8, -7, dtype=np.int32)
    func(rbuf=rbuf, n=n, nbr=np.array([left, right], dtype=np.int32), reqs=reqs, nreqmax=8, me=rank)

    np.testing.assert_array_equal(rbuf[:, 0], np.full(n, 100 * left + 2.0))
    np.testing.assert_array_equal(rbuf[:, 1], np.full(n, 100 * right + 1.0))
    np.testing.assert_array_equal(reqs, np.full(8, MPI.REQUEST_NULL.py2f(), dtype=np.int32))


# ICON's ``p_isend`` takes the buffer's first element (``send_buf_dp(1, irs)``) and returns the request through a
# scalar out-argument that the caller copies into ``p_request(p_irequest)``, so the wait never sees an Isend storing
# into its own request array.  Matching posts by that array held nothing, and ``send_buf_dp`` was freed before ``MPI_Waitall`` (ICON solve_nh "double free or
# corruption" at 4, 8, and 16 ranks, ault 933732).
_HALO_WRAPPED = """
module halo_wrapped_mod
contains
subroutine post_send(buf, n, dest, tag, req)
  implicit none
  integer, intent(in) :: n, dest, tag
  real(8), intent(in) :: buf
  integer, intent(out) :: req
  integer, parameter :: MPI_COMM_WORLD=0, MPI_DOUBLE_PRECISION=17
  integer :: ierr
  external :: MPI_Isend
  call mpi_isend(buf, n, MPI_DOUBLE_PRECISION, dest, tag, MPI_COMM_WORLD, req, ierr)
end subroutine
subroutine halo_wrapped(rbuf, n, nbr, reqs, me)
  implicit none
  integer, intent(in) :: n, nbr(2), me
  real(8), intent(out) :: rbuf(n, 2)
  integer, intent(inout) :: reqs(4)
  integer, parameter :: MPI_COMM_WORLD=0, MPI_DOUBLE_PRECISION=17, MPI_STATUS_SIZE=6
  real(8) :: sbuf(n, 2)
  integer :: k, r, nreq, ierr, stats(MPI_STATUS_SIZE*4)
  external :: MPI_Irecv, MPI_Waitall
  nreq = 0
  do k = 1, 2
    sbuf(:, k) = 100 * me + k
  end do
  do k = 1, 2
    nreq = nreq + 1
    call mpi_irecv(rbuf(1, k), n, MPI_DOUBLE_PRECISION, nbr(k), 3 - k, MPI_COMM_WORLD, reqs(nreq), ierr)
  end do
  if (me >= 0) then
    call post_send(sbuf(1, 1), n, nbr(1), 1, r)
    nreq = nreq + 1
    reqs(nreq) = r
    call post_send(sbuf(1, 2), n, nbr(2), 2, r)
    nreq = nreq + 1
    reqs(nreq) = r
  end if
  call mpi_waitall(nreq, reqs, stats, ierr)
end subroutine
end module
"""


def test_counted_call_moves_its_count_once_when_a_size_is_renamed(tmp_path: Path):
    """``optimize`` may give the size in a buffer memlet another name, so DaCe can no longer prove the slab contiguous
    and describes it as one vector.  Each call still moves ``_count`` plain elements: ``_count`` vectors sent the square
    of the count, and optimized ``solve_nh`` crashed in ICON."""
    from dace import symbolic
    from dace.libraries.comm.nodes.irecv import Irecv
    from dace.libraries.comm.nodes.isend import Isend

    from dace_fortran.libraries.mpi import FortranSend

    sdfg = build_sdfg(_ICON_XCHG, tmp_path / "icon_xchg", name="icon_xchg", entry="icon_xchg_mod::xchg").build()
    sdfg.add_symbol("nlev_copy", sdfg.symbols["nlev"])
    renamed = 0
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, (Irecv, Isend, FortranSend)):
                (edge,) = [e for e in state.all_edges(node) if "_buffer" in (e.src_conn, e.dst_conn)]
                edge.data.subset.replace({symbolic.symbol("nlev"): symbolic.symbol("nlev_copy")})
                assert not edge.data.subset.is_contiguous_subset(sdfg.arrays[edge.data.data])
                renamed += 1
    assert renamed == 2
    sdfg.expand_library_nodes()
    code = "\n".join(c.clean_code for c in sdfg.generate_code())
    assert "MPI_Type_vector" not in code
    assert len(re.findall(r"MPI_(?:Irecv|Send)\([^;]*, MPI_DOUBLE,", code)) == 2


def build_wrapped(tmp_path: Path):
    """The wrapped-request halo SDFG, built."""
    s = build_sdfg(
        _HALO_WRAPPED, tmp_path / "halo_wrapped", name="halo_wrapped", entry="halo_wrapped_mod::halo_wrapped"
    )
    return s.build()


def test_waitall_holds_a_send_buffer_whose_request_came_back_through_a_wrapper(tmp_path: Path):
    """The Waitall reads and writes ``sbuf`` although its Isend stored the request into a scalar out-argument."""
    from dace.libraries.comm.nodes.wait import Waitall

    sdfg = build_wrapped(tmp_path)
    ((wait_state, waitall),) = [(s, x) for s in sdfg.states() for x in s.nodes() if isinstance(x, Waitall)]
    held = {e.data.data for e in wait_state.in_edges(waitall)} & {e.data.data for e in wait_state.out_edges(waitall)}
    assert "sbuf" in held, f"the Waitall does not hold the wrapped Isend's buffer: {sorted(held)}"


@pytest.mark.parametrize("optimized", [False, True])
@pytest.mark.mpi
def test_wrapped_send_buffer_reaches_both_neighbours(tmp_path: Path, optimized: bool):
    """With the Isend behind a wrapper, both columns hold the neighbour's matching slab on every rank."""
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    assert size >= 2, "halo exchange needs >= 2 ranks (mpirun --oversubscribe -n 3 ...)"

    def build():
        s = build_wrapped(tmp_path)
        s.name = "mpi_halo_wrapped"
        if optimized:
            optimize(s)
        return s

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    n, left, right = 70000, (rank - 1) % size, (rank + 1) % size
    rbuf = np.zeros((n, 2), dtype=np.float64, order="F")
    reqs = np.full(4, -7, dtype=np.int32)
    func(rbuf=rbuf, n=n, nbr=np.array([left, right], dtype=np.int32), reqs=reqs, me=rank)

    np.testing.assert_array_equal(rbuf[:, 0], np.full(n, 100 * left + 2.0))
    np.testing.assert_array_equal(rbuf[:, 1], np.full(n, 100 * right + 1.0))


# ICON's ``exchange_data`` with more than one neighbour (``iorder_sendrecv = 1``): per-peer start and count arrays,
# slabs spanning several columns (``icount = recv_count(np) * nlev``), a gather pack, a blocking Send loop after the
# Irecv loop, and a scatter unpack.  ICON solve_nh is bit-exact at 2 ranks (one peer) and not at 4 (ault 933862).
_ICON_XCHG = """
module icon_xchg_mod
contains
subroutine xchg(fld, nproma, nlev, nblk, n_send, n_recv, np_send, np_recv, pelist_send, pelist_recv, &
                send_startidx, recv_startidx, send_count, recv_count, send_src_idx, send_src_blk, &
                recv_dst_idx, recv_dst_blk, recv_src, reqs, nreqmax)
  implicit none
  integer, intent(in) :: nproma, nlev, nblk, n_send, n_recv, np_send, np_recv, nreqmax
  real(8), intent(inout) :: fld(nproma, nlev, nblk)
  integer, intent(in) :: pelist_send(np_send), pelist_recv(np_recv), send_startidx(np_send), recv_startidx(np_recv)
  integer, intent(in) :: send_count(np_send), recv_count(np_recv)
  integer, intent(in) :: send_src_idx(n_send), send_src_blk(n_send)
  integer, intent(in) :: recv_dst_idx(n_recv), recv_dst_blk(n_recv), recv_src(n_recv)
  integer, intent(inout) :: reqs(nreqmax)
  integer, parameter :: MPI_COMM_WORLD=0, MPI_DOUBLE_PRECISION=17, MPI_STATUS_SIZE=6
  real(8) :: send_buf(nlev, n_send), recv_buf(nlev, n_recv)
  integer :: np, i, nreq, irs, iss, icount, ierr, stats(MPI_STATUS_SIZE*16)
  external :: MPI_Irecv, MPI_Send, MPI_Waitall
  nreq = 0
  do np = 1, np_recv
    irs = recv_startidx(np)
    icount = recv_count(np) * nlev
    nreq = nreq + 1
    call mpi_irecv(recv_buf(1, irs), icount, MPI_DOUBLE_PRECISION, pelist_recv(np), 1, MPI_COMM_WORLD, &
                   reqs(nreq), ierr)
  end do
  do i = 1, n_send
    send_buf(1:nlev, i) = fld(send_src_idx(i), 1:nlev, send_src_blk(i))
  end do
  do np = 1, np_send
    iss = send_startidx(np)
    icount = send_count(np) * nlev
    call mpi_send(send_buf(1, iss), icount, MPI_DOUBLE_PRECISION, pelist_send(np), 1, MPI_COMM_WORLD, ierr)
  end do
  call mpi_waitall(nreq, reqs, stats, ierr)
  do i = 1, n_recv
    fld(recv_dst_idx(i), 1:nlev, recv_dst_blk(i)) = recv_buf(1:nlev, recv_src(i))
  end do
end subroutine
end module
"""


def icon_pattern(me: int, size: int, npts: int) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """Every rank exchanges with every other: ``send[q]`` lists the 0-based points ``me`` sends to ``q``, ``recv[q]``
    the distinct points the slab from ``q`` lands on.  Counts differ per pair so start indices are uneven."""

    def count(src: int, dst: int) -> int:
        return 1 + (src + 2 * dst) % 3

    send = {q: [(5 * me + 3 * q + t) % npts for t in range(count(me, q))] for q in range(size) if q != me}
    halo = iter(range(npts - 1, -1, -1))
    recv = {q: [next(halo) for _ in range(count(q, me))] for q in range(size) if q != me}
    return send, recv


@pytest.mark.parametrize("optimized", [False, True])
@pytest.mark.mpi
def test_icon_exchange_with_every_peer_fills_each_halo_point(tmp_path: Path, optimized: bool):
    """Each halo point holds, at every level, the value its peer packed for it; points outside the halo keep
    their own values."""
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    assert size >= 3, "needs >= 3 ranks so a rank has several peers (mpirun --oversubscribe -n 4 ...)"

    def build():
        s = build_sdfg(_ICON_XCHG, tmp_path / "icon_xchg", name="icon_xchg", entry="icon_xchg_mod::xchg").build()
        s.name = "mpi_icon_xchg"
        if optimized:
            optimize(s)
        return s

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    nproma, nlev, nblk = 4, 3, 4
    npts = nproma * nblk

    def initial(r: int) -> np.ndarray:
        p = np.arange(npts)
        f = np.empty((nproma, nlev, nblk), order="F")
        for k in range(nlev):
            f[p % nproma, k, p // nproma] = 1000 * r + 100 * k + p
        return f

    send, recv = icon_pattern(rank, size, npts)
    peers = sorted(send)
    send_pts = [p for q in peers for p in send[q]]
    recv_pts = [p for q in peers for p in recv[q]]
    send_count = [len(send[q]) for q in peers]
    recv_count = [len(recv[q]) for q in peers]
    i32 = lambda xs: np.array(xs, dtype=np.int32)  # noqa: E731
    fld = initial(rank)
    reqs = np.full(16, -7, dtype=np.int32)
    func(
        fld=fld,
        nproma=nproma,
        nlev=nlev,
        nblk=nblk,
        n_send=len(send_pts),
        n_recv=len(recv_pts),
        np_send=len(peers),
        np_recv=len(peers),
        pelist_send=i32(peers),
        pelist_recv=i32(peers),
        send_startidx=i32(1 + np.cumsum([0, *send_count[:-1]])),
        recv_startidx=i32(1 + np.cumsum([0, *recv_count[:-1]])),
        send_count=i32(send_count),
        recv_count=i32(recv_count),
        send_src_idx=i32([p % nproma + 1 for p in send_pts]),
        send_src_blk=i32([p // nproma + 1 for p in send_pts]),
        recv_dst_idx=i32([p % nproma + 1 for p in recv_pts]),
        recv_dst_blk=i32([p // nproma + 1 for p in recv_pts]),
        recv_src=i32(range(1, len(recv_pts) + 1)),
        reqs=reqs,
        nreqmax=16,
    )

    want = initial(rank)
    for q in peers:
        src = initial(q)
        for dst, p in zip(recv[q], icon_pattern(q, size, npts)[0][rank], strict=True):
            want[dst % nproma, :, dst // nproma] = src[p % nproma, :, p // nproma]
    np.testing.assert_array_equal(fld, want)


#: ICON's own halo modules (mo_mpi, mo_communication_types, mo_communication and the stubs they use), cut from the
#: single-TU checkpoint ICON solve_nh is lowered from, so the exchange below is the code the e2e runs.
_SINGLE_TU = Path(__file__).parent / "icon" / "atmosphere" / "solve_nonhydro_inlined_velocity_single_tu.f90"

# The two exchanges solve_nh makes after its predictor: ``exchange_data_mult_mixprec`` over fields of different
# heights (rho and exner at nlev, w at nlev + 1, packed one after another per point) and ``exchange_data_r3d``.
_ICON_REAL_XCHG_DRIVER = """
module real_xchg_mod
contains
subroutine real_xchg(pat, a, b, c, d, nproma, nlev, nblk)
  use mo_communication, only: exchange_data_mult_mixprec, exchange_data_r3d
  use mo_communication_types, only: t_comm_pattern_orig
  use mo_mpi, only: p_request, p_irequest, p_mrequest
  use mo_parallel_config, only: nproma_cfg => nproma, iorder_sendrecv, itype_exch_barrier
  use mo_run_config, only: activate_sync_timers
  implicit none
  type(t_comm_pattern_orig), target, intent(inout) :: pat
  integer, intent(in) :: nproma, nlev, nblk
  real(8), intent(inout) :: a(nproma, nlev, nblk), b(nproma, nlev, nblk), c(nproma, nlev + 1, nblk)
  real(8), intent(inout) :: d(nproma, nlev, nblk)
  type(t_comm_pattern_orig), pointer :: ppat
  nproma_cfg = nproma
  iorder_sendrecv = 1
  itype_exch_barrier = 0
  activate_sync_timers = .false.
  p_irequest = 0
  call exchange_data_mult_mixprec(p_pat=pat, lacc=.true., nfields_dp=3, ndim2tot_dp=3 * nlev + 1, &
                                  nfields_sp=0, ndim2tot_sp=0, recv1_dp=a, recv2_dp=b, recv3_dp=c)
  ppat => pat
  call exchange_data_r3d(p_pat=ppat, lacc=.true., recv=d)
end subroutine
end module
"""


def icon_real_exchange_source() -> str:
    """The checkpoint's modules up to and including ``mo_communication``, then the driver."""
    text = _SINGLE_TU.read_text()
    return text[: text.index("MODULE mo_model_domain")] + _ICON_REAL_XCHG_DRIVER


@pytest.mark.parametrize("optimized", [False, True])
@pytest.mark.mpi
def test_icon_mult_exchange_of_fields_with_different_heights_fills_each_halo_point(tmp_path: Path, optimized: bool):
    """ICON's own ``exchange_data_mult_mixprec`` and ``exchange_data_r3d``: every halo point of every field holds
    its peer's value at every level, including the extra level of the nlev + 1 field."""
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    assert size >= 3, "needs >= 3 ranks so a rank has several peers (mpirun --oversubscribe -n 3 ...)"

    def build():
        s = build_sdfg(
            icon_real_exchange_source(), tmp_path / "real_xchg", name="real_xchg", entry="real_xchg_mod::real_xchg"
        ).build()
        s.name = "mpi_icon_real_xchg"
        if optimized:
            optimize(s)
        return s

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    nproma, nlev, nblk = 4, 3, 4
    npts = nproma * nblk

    def initial(r: int, field: int, height: int) -> np.ndarray:
        p = np.arange(npts)
        f = np.empty((nproma, height, nblk), order="F")
        for k in range(height):
            f[p % nproma, k, p // nproma] = 10000 * field + 1000 * r + 100 * k + p
        return f

    heights = (nlev, nlev, nlev + 1, nlev)
    send, recv = icon_pattern(rank, size, npts)
    peers = sorted(send)
    send_pts = [p for q in peers for p in send[q]]
    recv_pts = [p for q in peers for p in recv[q]]
    send_count = [len(send[q]) for q in peers]
    recv_count = [len(recv[q]) for q in peers]
    i32 = lambda xs: np.array(xs, dtype=np.int32)  # noqa: E731
    a, b, c, d = (initial(rank, f, h) for f, h in enumerate(heights))
    pattern = {
        "pelist_send": i32(peers),
        "pelist_recv": i32(peers),
        "send_startidx": i32(1 + np.cumsum([0, *send_count[:-1]])),
        "recv_startidx": i32(1 + np.cumsum([0, *recv_count[:-1]])),
        "send_count": i32(send_count),
        "recv_count": i32(recv_count),
        "send_src_idx": i32([p % nproma + 1 for p in send_pts]),
        "send_src_blk": i32([p // nproma + 1 for p in send_pts]),
        "recv_dst_idx": i32([p % nproma + 1 for p in recv_pts]),
        "recv_dst_blk": i32([p // nproma + 1 for p in recv_pts]),
        "recv_src": i32(range(1, len(recv_pts) + 1)),
        "send_limits": i32([0]),
        "recv_limits": i32([0]),
    }
    args: dict[str, object] = {f"pat_{k}": v for k, v in pattern.items()}
    args |= {f"pat_{k}_d0": len(v) for k, v in pattern.items()}
    args |= {f"offset_pat_{k}_d0": 1 for k in pattern}
    args |= {
        "pat_n_send": len(send_pts),
        "pat_n_recv": len(recv_pts),
        "pat_n_pnts": len(recv_pts),
        "pat_np_send": len(peers),
        "pat_np_recv": len(peers),
        "pat_comm": i32([comm.py2f()]),
    }
    # mo_mpi state that ICON's start_mpi sets: a parallel run of ``size`` ranks.
    args |= {
        "process_is_mpi_parallel": np.ones(1, dtype=np.uint32),
        "process_mpi_all_size": i32([size]),
        "my_process_mpi_all_id": i32([rank]),
        "p_real_dp": i32([MPI.DOUBLE_PRECISION.py2f()]),
        "p_real_sp": i32([MPI.REAL.py2f()]),
        "p_request": np.zeros(64, dtype=np.int32),
        "p_request_d0": 64,
        "p_mrequest": 64,
        "p_status": np.zeros(6, dtype=np.int32),
        "p_error": 0,
        "activate_sync_timers": np.zeros(1, dtype=np.uint32),
        **{t: i32([0]) for t in ("timer_barrier", "timer_exch_data", "timer_exch_data_wait")},
    }
    # Optional dummies the driver leaves absent still surface as arguments: one-element stand-ins.
    absent3 = [f"{io}{n}_{pr}" for io in ("recv", "send") for n in (1, 2, 3, 4, 5) for pr in ("dp", "sp")]
    absent3 = [n for n in absent3 if n not in ("recv1_dp", "recv2_dp", "recv3_dp")] + ["send", "add"]
    absent4 = [f"{io}4d_{pr}" for io in ("recv", "send") for pr in ("dp", "sp")]
    for name, rank_ in [(n, 3) for n in absent3] + [(n, 4) for n in absent4]:
        dt = np.float32 if name.endswith("_sp") else np.float64
        args[name] = np.zeros((1,) * rank_, dtype=dt)
        args |= {f"{name}_d{i}": 1 for i in range(rank_)}
    func(a=a, b=b, c=c, d=d, nproma=nproma, nlev=nlev, nblk=nblk, **args)

    for field, (got, height) in enumerate(zip((a, b, c, d), heights, strict=True)):
        want = initial(rank, field, height)
        for q in peers:
            src = initial(q, field, height)
            for dst, p in zip(recv[q], icon_pattern(q, size, npts)[0][rank], strict=True):
                want[dst % nproma, :, dst // nproma] = src[p % nproma, :, p // nproma]
        np.testing.assert_array_equal(got, want, err_msg=f"field {field}")
