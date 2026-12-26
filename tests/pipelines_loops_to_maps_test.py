# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Loops become maps in rounds: a refused loop is asked once per round, not after every loop that is lifted."""

import dace
import pytest
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate.loop_to_map import LoopToMap

from dace_fortran import extended
from dace_fortran.pipelines import num_loops, num_maps

INNER = 5

pytestmark = pytest.mark.skipif(not extended.available(), reason="works around the cost of DaCe extended 1.2.0")


def recurrence_around_parallel_loops() -> dace.SDFG:
    """``do k: a(:, k+1) = a(:, k) + 1``, each column of ``INNER`` arrays in its own loop: only the inner loops map."""
    sdfg = dace.SDFG("recurrence_around_parallel_loops")
    sdfg.add_symbol("n", dace.int64)
    outer = LoopRegion("outer", "k < n - 1", "k", "k = 0", "k = k + 1")
    sdfg.add_node(outer, is_start_block=True)
    previous = None
    for index in range(INNER):
        name = f"a{index}"
        sdfg.add_array(name, ["n", "n"], dace.float64)
        inner = LoopRegion(f"inner_{index}", f"i{index} < n", f"i{index}", f"i{index} = 0", f"i{index} = i{index} + 1")
        outer.add_node(inner, is_start_block=previous is None)
        if previous is not None:
            outer.add_edge(previous, inner, dace.InterstateEdge())
        previous = inner
        body = inner.add_state("body", is_start_block=True)
        add = body.add_tasklet("add", {"x"}, {"y"}, "y = x + 1.0")
        body.add_edge(body.add_read(name), None, add, "x", dace.Memlet(f"{name}[i{index}, k]"))
        body.add_edge(add, "y", body.add_write(name), None, dace.Memlet(f"{name}[i{index}, k + 1]"))
    return sdfg


# Reproducer: with dace-extended 1.2.0, apply_transformations_repeated asked CloudSC's block loop again after each of
# the loops it lifted, over a minute each time, and the CloudSC pipeline test did not finish in 74 minutes
def test_a_refused_loop_is_asked_once_per_round(monkeypatch):
    sdfg = recurrence_around_parallel_loops()
    asked = []
    accepts = LoopToMap.can_be_applied

    def counting(self, graph, expr_index, sdfg, permissive=False):
        asked.append(self.loop.label)
        return accepts(self, graph, expr_index, sdfg, permissive)

    monkeypatch.setattr(LoopToMap, "can_be_applied", counting)
    assert extended.loops_to_maps(sdfg) == INNER
    sdfg.validate()
    assert (num_maps(sdfg), num_loops(sdfg)) == (INNER, 1)
    assert asked.count("outer") == 2  # the round that lifts the inner loops, and the last one, which lifts nothing
