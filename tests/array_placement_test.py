# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The build refuses an array whose size is assigned while it is allocated."""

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

from dace_fortran.array_placement import check_array_placement, size_arrays_where_allocated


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


# Reproducer (never remove): one buffer served ALLOCATEs of different sizes (QE h_psi's qgm, 20 inlined ALLOCATEs)
def test_an_array_allocated_in_two_branches_has_the_size_of_each():
    sdfg = _allocated_in_two_branches()
    size_arrays_where_allocated(sdfg)
    sdfg.validate()
    check_array_placement(sdfg)
    out = np.zeros(2, dtype=np.int64)
    sdfg(n=50, c=2, out=out)
    np.testing.assert_array_equal(out, [49, 2499])


# Reproducer (never remove): the copied size hid the growth from the check, and the array was too small
def test_sizing_an_array_does_not_hide_that_it_grows_in_use():
    with pytest.raises(NotImplementedError, match="stale size"):
        size_arrays_where_allocated(_regrown())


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
