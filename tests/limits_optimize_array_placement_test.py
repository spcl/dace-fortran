# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: only ``build()`` checked where the arrays are allocated, not the SDFG ``optimize`` returns."""

import dace
import pytest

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
