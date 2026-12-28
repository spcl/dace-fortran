# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Demoting a symbol keeps the value the program gives it on entry."""

import dace
import numpy as np
import pytest

from dace_fortran.demote_symbols import PROMOTED_INIT_STATE, DemoteNonStructuralSymbols


def _entry_value_sdfg(name: str, value: str) -> dace.SDFG:
    """``n = value`` on the edge that simplify fused with the entry values, then ``n = n + 1`` if ``step``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("flag", (1,), dace.int32)
    sdfg.add_array("out", (1,), dace.int32)
    sdfg.add_symbol("n", dace.int32)
    sdfg.add_symbol("step", dace.int32)
    start = sdfg.add_state(PROMOTED_INIT_STATE, is_start_block=True)
    counted, stored = sdfg.add_state("counted"), sdfg.add_state("stored")
    sdfg.add_edge(start, counted, dace.InterstateEdge(assignments={"n": value}))
    sdfg.add_edge(counted, stored, dace.InterstateEdge(assignments={"n": "n + step"}))
    tasklet = stored.add_tasklet("store", {}, {"o"}, "o = n")
    stored.add_edge(tasklet, "o", stored.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


# Reproducer (never remove): the assignment of the program was dropped with the entry value of ScalarToSymbolPromotion
# (ICON solve_nh: l_limited_area had no value in the optimized SDFG), demote_symbols.py drop_undefined_init
@pytest.mark.parametrize(("name", "value", "expected"), [("entry_flag", "flag[0]", 8), ("entry_zero", "0", 1)])
def test_a_demoted_symbol_keeps_the_value_the_program_assigns(name, value, expected):
    sdfg = _entry_value_sdfg(name, value)
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) == 1
    writes = [
        node for state in sdfg.states() for node in state.data_nodes() if node.data == "n" and state.in_degree(node)
    ]
    assert len(writes) == 2
    out = np.zeros(1, dtype=np.int32)
    sdfg(flag=np.array([7], dtype=np.int32), out=out, step=1)
    assert out[0] == expected


def test_an_entry_value_for_an_undefined_variable_is_dropped():
    sdfg = _entry_value_sdfg("entry_undefined", "0")
    DemoteNonStructuralSymbols({"n"}).apply_pass(sdfg, {})
    writes = [
        node for state in sdfg.states() for node in state.data_nodes() if node.data == "n" and state.in_degree(node)
    ]
    assert len(writes) == 1
