# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: only ``build()`` checked where the arrays are allocated, not the SDFG ``optimize`` returns."""

import dace
import pytest
from dace.sdfg.state import LoopRegion

from dace_fortran.pipelines import optimize


# Reproducer (never remove): an array sized before its size changes left ``optimize`` unnoticed, pipelines.py
def test_optimize_refuses_an_array_whose_size_grows_while_it_is_alive():
    sdfg = dace.SDFG("regrown_in_optimize")
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_array("a", ["n"], dace.float64, transient=True)
    first = sdfg.add_state("first", is_start_block=True)
    first.add_mapped_tasklet("f", {"i": "0:n"}, {}, "o = 1.0", {"o": dace.Memlet("a[i]")}, external_edges=True)
    grown = sdfg.add_state("grown")
    sdfg.add_edge(first, grown, dace.InterstateEdge(assignments={"n": "n + 4096"}))
    grown.add_nedge(grown.add_read("a"), grown.add_write("out"), dace.Memlet("a[n - 1]", other_subset="0"))
    with pytest.raises(NotImplementedError, match="stale size"):
        optimize(sdfg)


# Reproducer (never remove): unrolling made one allocation of an array each iteration sized larger, pipelines.py
def test_optimize_refuses_an_unrolled_loop_that_grows_its_array():
    sdfg = dace.SDFG("grown_by_unrolling")
    sdfg.add_symbol("m", dace.int64)
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_array("out", ["2 * m + 4"], dace.float64)
    sdfg.add_array("a", ["n"], dace.float64, transient=True)
    loop = LoopRegion("loop", "k < 3", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    size = loop.add_state("size", is_start_block=True)
    fill = loop.add_state("fill")
    use = loop.add_state("use")
    loop.add_edge(size, fill, dace.InterstateEdge(assignments={"n": "m + k"}))
    fill.add_mapped_tasklet("f", {"i": "0:n"}, {}, "o = i", {"o": dace.Memlet("a[i]")}, external_edges=True)
    loop.add_edge(fill, use, dace.InterstateEdge())
    reversed_read = {"x": dace.Memlet("a[n - 1 - i]")}
    use.add_mapped_tasklet("c", {"i": "0:n"}, reversed_read, "o = x", {"o": dace.Memlet("out[i]")}, external_edges=True)
    with pytest.raises(NotImplementedError, match="stale size"):
        optimize(sdfg)
