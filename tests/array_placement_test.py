# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An array whose size a branch computes is allocated after the computation, or the build refuses it."""

import os
import signal
import subprocess
import sys
from pathlib import Path

import dace
import numpy as np
import pytest
from dace import InterstateEdge, Memlet
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion

from dace_fortran.array_placement import (
    MpiPost,
    MpiWait,
    _handle_copies,
    check_array_placement,
    completes,
    size_arrays_where_allocated,
)
from tests._util import build_on_root, build_sdfg


def _sized_in_a_branch(read_behind: bool) -> dace.SDFG:
    """``a(n)`` with ``n`` computed two branches deep and filled there, optionally also read behind the branches."""
    sdfg = dace.SDFG("sized_in_a_branch")
    for symbol in ("k", "go", "n"):
        sdfg.add_symbol(symbol, dace.int64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_array("a", ["n"], dace.float64, transient=True)
    start = sdfg.add_state("start", is_start_block=True)

    def branch(parent: ControlFlowRegion, label: str) -> tuple[ConditionalBlock, ControlFlowRegion]:
        block = ConditionalBlock(label, sdfg=sdfg, parent=parent)
        parent.add_node(block)
        arm = ControlFlowRegion(f"{label}_arm", sdfg=sdfg, parent=block)
        block.add_branch(CodeBlock("go > 0"), arm)
        return block, arm

    outer, outer_arm = branch(sdfg, "outer")
    sdfg.add_edge(start, outer, InterstateEdge(assignments={"n": "0"}))
    first = outer_arm.add_state("first", is_start_block=True)
    inner, inner_arm = branch(outer_arm, "inner")
    outer_arm.add_edge(first, inner, InterstateEdge())
    size = inner_arm.add_state("size", is_start_block=True)
    fill = inner_arm.add_state("fill")
    inner_arm.add_edge(size, fill, InterstateEdge(assignments={"n": "n + k"}))
    fill.add_mapped_tasklet("f", {"i": "0:n"}, {}, "o = 1.0", {"o": Memlet("a[i]")}, external_edges=True)
    if read_behind:
        behind = sdfg.add_state_after(outer, "behind")
        behind.add_nedge(behind.add_read("a"), behind.add_write("out"), Memlet("a[0]", other_subset="0"))
    sdfg.validate()
    return sdfg


def test_an_array_used_inside_its_sizing_branch_is_accepted():
    check_array_placement(_sized_in_a_branch(read_behind=False))


def test_an_array_allocated_before_its_size_is_refused():
    with pytest.raises(NotImplementedError, match="stale size"):
        check_array_placement(_sized_in_a_branch(read_behind=True))


def _regrown() -> dace.SDFG:
    """``a(n)`` allocated on entry, ``n`` grown while it is alive, then used with the new ``n``."""
    sdfg = dace.SDFG("regrown")
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_array("a", ["n"], dace.float64, transient=True)
    first = sdfg.add_state("first", is_start_block=True)
    first.add_mapped_tasklet("f", {"i": "0:n"}, {}, "o = 1.0", {"o": Memlet("a[i]")}, external_edges=True)
    grown = sdfg.add_state("grown")
    sdfg.add_edge(first, grown, InterstateEdge(assignments={"n": "n + 4096"}))
    grown.add_nedge(grown.add_read("a"), grown.add_write("out"), Memlet("a[n - 1]", other_subset="0"))
    sdfg.validate()
    return sdfg


def test_an_array_whose_size_grows_while_it_is_alive_is_refused():
    with pytest.raises(NotImplementedError, match="stale size"):
        check_array_placement(_regrown())


@pytest.mark.parametrize(("copied_to", "known"), [("pool", True), ("other", False)])
def test_a_wait_completes_a_post_through_a_copy_of_its_request(copied_to: str, known: bool):
    sdfg = dace.SDFG("copied_request")
    sdfg.add_symbol("used", dace.int64)
    sdfg.add_scalar("sent", dace.int32, transient=True)
    for name in ("pool", "other"):
        sdfg.add_array(name, [4], dace.int32)
    state = sdfg.add_state()
    copy = state.add_tasklet("copy", {"_in"}, {"_out"}, "_out = _in")
    state.add_edge(state.add_read("sent"), None, copy, "_in", dace.Memlet("sent[0]"))
    state.add_edge(copy, "_out", state.add_write(copied_to), None, dace.Memlet(f"{copied_to}[used - 1]"))
    post = MpiPost("sbuf", "sent", "0")

    wait = MpiWait("pool", "0", "used", waitall=True, earlier=(post,))

    assert completes(post, wait, _handle_copies(sdfg)) is known
    assert not completes(post, wait._replace(earlier=()), _handle_copies(sdfg))


# ICON's halo exchange: the buffers are sized and posted two branches deep, and a later exchange waits outside.
_EXCHANGE = """
subroutine sized_exchange(x, y, nf, parallel, me, reqs)
  implicit none
  real(8), intent(in) :: x(12)
  real(8), intent(inout) :: y(12)
  integer, intent(in) :: nf(2), parallel, me
  integer, intent(inout) :: reqs(2)
  real(8), allocatable :: sbuf(:), rbuf(:)
  integer :: n, i, ierr
  integer, parameter :: MPI_COMM_WORLD = 0, MPI_DOUBLE_PRECISION = 17, MPI_STATUSES_IGNORE = -1
  external :: MPI_Isend, MPI_Irecv, MPI_Waitall
  if (parallel > 0) then
    if (me >= 0) then
      n = 0
      n = n + nf(1)
      n = n + nf(2)
      allocate(sbuf(n), rbuf(n))
      call MPI_Irecv(rbuf, n, MPI_DOUBLE_PRECISION, me, 1, MPI_COMM_WORLD, reqs(1), ierr)
      do i = 1, n
        sbuf(i) = x(i)
      end do
      call MPI_Isend(sbuf, n, MPI_DOUBLE_PRECISION, me, 1, MPI_COMM_WORLD, reqs(2), ierr)
      call MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE, ierr)
      do i = 1, n
        y(i) = rbuf(i)
      end do
    end if
  end if
  call MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE, ierr)
end subroutine
"""


@pytest.mark.mpi
def test_buffers_sized_in_a_branch_survive_a_later_wait(tmp_path: Path):
    from dace.sdfg import utils
    from mpi4py import MPI

    comm = MPI.COMM_WORLD

    def build():
        return build_sdfg(_EXCHANGE, tmp_path / "sdfg", name="sized_exchange", entry="sized_exchange").build()

    func = utils.distributed_compile(build_on_root(comm, build, broadcast=False), comm)
    x = np.arange(1.0, 13.0)
    y = np.zeros(12)
    nf = np.array([5, 7], dtype=np.int32)
    func(x=x, y=y, nf=nf, parallel=1, me=comm.Get_rank(), reqs=np.zeros(2, dtype=np.int32))
    np.testing.assert_array_equal(y, x)


# Reproducer (never remove): the check failed on the block an EXIT makes (QE vexx_bp_k_gpu), array_placement.py
def test_a_loop_with_an_exit_is_checked():
    sdfg = dace.SDFG("placement_break_block")
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_transient("w", ["n"], dace.float64)
    loop = LoopRegion("loop", "i < n", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state(is_start_block=True)
    tasklet = state.add_tasklet("set", {}, {"o"}, "o = 1.0")
    state.add_edge(tasklet, "o", state.add_write("w"), None, dace.Memlet("w[i]"))
    leave = loop.add_break("leave")
    loop.add_edge(state, leave, dace.InterstateEdge("i == 3"))
    check_array_placement(sdfg)


def _allocated_in_two_branches() -> dace.SDFG:
    """``if (c > 0)`` / ``if (c > 1)``, each allocating ``t`` with its own size and reading its last element."""
    sdfg = dace.SDFG("two_branches")
    for symbol in ("n", "c", "t_d0"):
        sdfg.add_symbol(symbol, dace.int64)
    sdfg.add_array("out", [2], dace.int64)
    sdfg.add_transient("t", ["t_d0"], dace.int64)
    before = sdfg.add_state("start", is_start_block=True)
    for slot, size in enumerate(("n", "n * n")):
        branch = ConditionalBlock(f"if_{slot}")
        sdfg.add_node(branch)
        sdfg.add_edge(before, branch, dace.InterstateEdge())
        arm = ControlFlowRegion(f"arm_{slot}", sdfg)
        branch.add_branch(CodeBlock(f"c > {slot}"), arm)
        allocate, fill, read = arm.add_state(is_start_block=True), arm.add_state(), arm.add_state()
        arm.add_edge(allocate, fill, dace.InterstateEdge(assignments={"t_d0": size}))
        arm.add_edge(fill, read, dace.InterstateEdge())
        fill.add_mapped_tasklet("f", {"i": "0:t_d0"}, {}, "o = i", {"o": dace.Memlet("t[i]")}, external_edges=True)
        last = read.add_tasklet("last", {"a"}, {"o"}, "o = a")
        read.add_edge(read.add_read("t"), None, last, "a", dace.Memlet("t[t_d0 - 1]"))
        read.add_edge(last, "o", read.add_write("out"), None, dace.Memlet(f"out[{slot}]"))
        before = sdfg.add_state()
        sdfg.add_edge(branch, before, dace.InterstateEdge())
    return sdfg


# Reproducer (never remove): DaCe refuses an array sized at several places (QE h_psi's qgm, 20 inlined ALLOCATEs)
def test_an_array_allocated_in_two_branches_becomes_two_arrays():
    sdfg = _allocated_in_two_branches()

    assert size_arrays_where_allocated(sdfg)

    sdfg.validate()
    check_array_placement(sdfg)
    out = np.zeros(2, dtype=np.int64)
    sdfg(n=50, c=2, out=out)
    np.testing.assert_array_equal(out, [49, 2499])


# Reproducer (never remove): the copied size hid the growth from the check, and the array was too small
def test_sizing_an_array_does_not_hide_that_it_grows_in_use():
    sdfg = _regrown()
    size_arrays_where_allocated(sdfg)

    with pytest.raises(NotImplementedError, match="stale size"):
        check_array_placement(sdfg)


def _allocated_in_a_loop_used_behind_it() -> dace.SDFG:
    """``do it = 1, 2; if (c > 0) allocate and fill t(n); end do; if (c > 0) out = t(n)``."""
    sdfg = dace.SDFG("late_allocate")
    for symbol in ("n", "c", "t_d0"):
        sdfg.add_symbol(symbol, dace.int64)
    sdfg.add_array("out", [1], dace.int64)
    sdfg.add_transient("t", ["t_d0"], dace.int64)
    unallocated = sdfg.add_state("allocated_extents_at_entry", is_start_block=True)
    loop = LoopRegion("loop", "it < 2", "it", "it = 0", "it = it + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(unallocated, loop, InterstateEdge(assignments={"t_d0": "0"}))
    arms = []
    for region, name in ((loop, "fill"), (sdfg, "read")):
        branch = ConditionalBlock(f"if_{name}")
        region.add_node(branch, is_start_block=region is loop)
        arms.append(ControlFlowRegion(name, sdfg))
        branch.add_branch(CodeBlock("c > 0"), arms[-1])
    sdfg.add_edge(loop, branch, InterstateEdge())
    allocate, fill = arms[0].add_state(is_start_block=True), arms[0].add_state()
    arms[0].add_edge(allocate, fill, InterstateEdge(assignments={"t_d0": "n"}))
    fill.add_mapped_tasklet("f", {"i": "0:t_d0"}, {}, "o = i", {"o": Memlet("t[i]")}, external_edges=True)
    read = arms[1].add_state(is_start_block=True)
    read.add_nedge(read.add_read("t"), read.add_write("out"), Memlet("t[t_d0 - 1]", other_subset="0"))
    return sdfg


def _run_late_allocate(c: int) -> None:
    sdfg = _allocated_in_a_loop_used_behind_it()
    assert size_arrays_where_allocated(sdfg)
    sdfg.validate()
    check_array_placement(sdfg)
    out = np.full(1, 7, dtype=np.int64)
    sdfg(n=5000, c=c, out=out)
    assert out[0] == 7


# Reproducer (never remove): the array was allocated before the ALLOCATE with size 0 and written (QE h_psi's qgm)
def test_an_allocate_dace_cannot_place_stops_the_program_only_where_it_runs(tmp_path: Path):
    _run_late_allocate(c=0)

    code = "from tests.array_placement_test import _run_late_allocate as run; run(c=1)"
    root = Path(__file__).resolve().parents[1]
    environment = {**os.environ, "PYTHONPATH": str(root), "DACE_default_build_folder": str(tmp_path / "build")}
    stopped = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, env=environment, capture_output=True, text=True, check=False
    )

    assert stopped.returncode == -signal.SIGABRT, stopped.stdout + stopped.stderr
    assert "ALLOCATE of 't' gives another size than the array has" in stopped.stdout
