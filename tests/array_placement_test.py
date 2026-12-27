# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The build refuses an array whose size is assigned while it is allocated."""

import dace
import pytest
from dace import InterstateEdge, Memlet
from dace.sdfg.state import LoopRegion

from dace_fortran.array_placement import check_array_placement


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
