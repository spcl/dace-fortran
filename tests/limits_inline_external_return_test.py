# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: a value the callee returns was not connected to the caller by ``inline_external``."""

import dace
import numpy as np
import pytest

from dace_fortran.bindings.flatten_plan import FlattenEntry, FlattenPlan, FlattenRecipe
from dace_fortran.bindings.frozen_signature import FrozenSignature, attach_to_sdfg
from dace_fortran.external import (
    ExternalCall,
    ExternalSignature,
    clear_external_registry,
    inline_external,
    register_external,
)
from dace_fortran.symbol_writeback import store_entry_values, write_back_assigned_symbols


def _callee(outputs: dict[str, str], symbol: str = "n", member: bool = False) -> dace.SDFG:
    """``n = n + 1`` on a symbol dummy, or ``s%n = s%n + 1`` on its flat leaf, as ``SDFGBuilder`` emits it."""
    sdfg = dace.SDFG("bump")
    sdfg.add_symbol(symbol, dace.int32)
    sdfg.add_array("__return_0", (1,), dace.int32)
    before = sdfg.add_state("before", is_start_block=True)
    sdfg.add_edge(before, sdfg.add_state("after"), dace.InterstateEdge(assignments={symbol: f"{symbol} + 1"}))
    write_back_assigned_symbols(sdfg, {symbol: "__return_0"})
    store_entry_values(sdfg, {"__return_0": symbol})
    entries = (FlattenEntry("s", "type(t)", "inout", FlattenRecipe((symbol,), ("s%n",))),) if member else ()
    sdfg._flatten_plan_raw = FlattenPlan(entries=entries).to_dict()
    sdfg._fortran_interface_raw = {"args": [{"name": "s" if member else symbol}]}
    attach_to_sdfg(
        sdfg, FrozenSignature(entry="bump", mangled="bump", args=(), free_symbols=(), symbol_outputs=outputs)
    )
    return sdfg


def _caller() -> dace.SDFG:
    """``call bump(k)`` with ``k`` read and written."""
    sdfg = dace.SDFG("caller_of_bump")
    sdfg.add_array("k", (1,), dace.int32)
    state = sdfg.add_state()
    call = ExternalCall("bump", c_name="bump", body="bump(_a0);", arguments=["k"], inputs={"_a0"}, outputs={"_a0_o"})
    state.add_node(call)
    state.add_edge(state.add_read("k"), None, call, "_a0", dace.Memlet("k[0]"))
    state.add_edge(call, "_a0_o", state.add_write("k"), None, dace.Memlet("k[0]"))
    return sdfg


@pytest.fixture
def registered():
    clear_external_registry()
    register_external("bump", ExternalSignature(c_name="bump"))
    yield
    clear_external_registry()


# Reproducer (never remove): the returned value of a nested callee reaches the caller's variable, external.py
def test_a_returned_value_reaches_the_actual_argument(registered):
    caller = _caller()
    assert inline_external(caller, "bump", callee_sdfg=_callee({"__return_0": "n"})) == 1
    caller.validate()
    k = np.array([2], dtype=np.int32)
    caller(k=k)
    assert k[0] == 3


# Reproducer (never remove): a written record member that is a symbol failed with a bare list.index error, external.py
def test_a_returned_record_member_reaches_the_actual_argument(registered):
    caller = _caller()
    callee = _callee({"__return_0": "s%n"}, symbol="s_n", member=True)
    assert inline_external(caller, "bump", callee_sdfg=callee) == 1
    caller.validate()
    k = np.array([2], dtype=np.int32)
    caller(k=k)
    assert k[0] == 3


# Reproducer (never remove): a returned module variable was dropped without a word, external.py
def test_a_returned_value_no_argument_receives_is_refused(registered):
    with pytest.raises(ValueError, match="no argument of the call receives"):
        inline_external(_caller(), "bump", callee_sdfg=_callee({}))
