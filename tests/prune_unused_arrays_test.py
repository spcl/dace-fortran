# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pruning an array nothing reads."""

import dace

from dace_fortran.builder.prune_unused_arrays import prune_unused_arrays


# Reproducer: the extents of ICON's absent optional ``add`` stayed free after the array was pruned, and the solve_nh
# binding had no source for them
def test_symbols_only_a_pruned_array_named_go_with_it():
    sdfg = dace.SDFG("prune_extents")
    for symbol in ("n", "add_d0"):
        sdfg.add_symbol(symbol, dace.int64)
    sdfg.add_array("out", ["n"], dace.float64)
    sdfg.add_array("add", ["add_d0", "n"], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("one", {}, {"_out"}, "_out = 1.0")
    state.add_edge(tasklet, "_out", state.add_write("out"), None, dace.Memlet("out[0]"))

    assert prune_unused_arrays(sdfg) == {"add"}

    assert {str(symbol) for symbol in sdfg.free_symbols} == {"n"}


if __name__ == "__main__":
    test_symbols_only_a_pruned_array_named_go_with_it()
