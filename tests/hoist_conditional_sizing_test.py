# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A transient sized inside an IF gets its size before the IF that allocates it is entered."""

import dace
import numpy as np
import pytest
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion

from dace_fortran.builder.hoist_conditional_sizing import hoist_conditional_sizing


def sized_in_each_arm() -> dace.SDFG:
    """``if (c > 0) m = n; buf(:m) = 1 else m = 2 * n; buf(:m) = 2``, then ``out = buf(m)``."""
    sdfg = dace.SDFG("sized_in_each_arm")
    for name in ("c", "n", "m"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_transient("buf", ["m"], dace.float64, storage=dace.StorageType.CPU_Heap)
    sdfg.add_array("out", [1], dace.float64)
    init = sdfg.add_state("init", is_start_block=True)
    branch = ConditionalBlock("branch")
    sdfg.add_node(branch)
    sdfg.add_edge(init, branch, dace.InterstateEdge(assignments={"m": "0"}))
    for condition, size, value in (("c > 0", "n", 1.0), (None, "2 * n", 2.0)):
        arm = ControlFlowRegion(f"arm_{int(value)}", sdfg)
        branch.add_branch(dace.properties.CodeBlock(condition) if condition else None, arm)
        start, fill = arm.add_state("size", is_start_block=True), arm.add_state("fill")
        arm.add_edge(start, fill, dace.InterstateEdge(assignments={"m": size}))
        fill.add_mapped_tasklet(
            "set", {"i": "0:m"}, {}, f"o = {value}", {"o": dace.Memlet("buf[i]")}, external_edges=True
        )
    after = sdfg.add_state_after(branch, "after")
    after.add_nedge(after.add_read("buf"), after.add_write("out"), dace.Memlet("buf[m - 1] -> [0]"))
    return sdfg


# Reproducer: DaCe 1.2.0 made Automatic the default lifetime, so a comparison with Scope matched no array and the pass
# did nothing. DaCe then allocated the array with the size it had before the IF
@pytest.mark.parametrize(("c", "value"), [(1, 1.0), (0, 2.0)])
def test_the_size_is_assigned_before_the_allocating_conditional(c, value):
    sdfg = sized_in_each_arm()
    hoist_conditional_sizing(sdfg)
    first, second = (b for b in sdfg.bfs_nodes(sdfg.start_block) if isinstance(b, ConditionalBlock))
    assert all(any("m" in e.data.assignments for e in arm.edges()) for _, arm in first.branches)
    assert not any("m" in e.data.assignments for _, arm in second.branches for e in arm.edges())
    out = np.zeros(1)
    sdfg(out=out, c=c, n=5)
    assert out[0] == value
