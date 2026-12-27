# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: a written module integer that shapes an access never reached the caller."""

from pathlib import Path

import dace
import numpy as np
import pytest

from dace_fortran.bindings import OriginalArg, OriginalInterface, emit_bindings
from dace_fortran.bindings.block_builders import build_wrapper_body, build_wrapper_tail
from dace_fortran.bindings.flatten_plan import FlattenPlan
from dace_fortran.bindings.frozen_signature import FrozenArg, FrozenArgKind, FrozenSignature
from dace_fortran.symbol_writeback import output_name, store_entry_values, write_back_assigned_symbols


# Reproducer (never remove): `n = 4` stayed inside the kernel, symbol_writeback.py
@pytest.mark.parametrize(("flag", "expected"), [(1, 4), (0, 2)], ids=["assigned", "not_assigned"])
def test_the_container_holds_the_symbol_after_the_kernel(flag, expected):
    sdfg = dace.SDFG(f"write_back_{flag}")
    sdfg.add_symbol("n", dace.int32)
    sdfg.add_symbol("flag", dace.int32)
    sdfg.add_array("n_out", (1,), dace.int32)
    before = sdfg.add_state("before", is_start_block=True)
    after = sdfg.add_state("after")
    assigned = sdfg.add_state("assigned")
    sdfg.add_edge(before, assigned, dace.InterstateEdge("flag == 1", {"n": "4"}))
    sdfg.add_edge(before, after, dace.InterstateEdge("flag != 1"))
    sdfg.add_edge(assigned, after, dace.InterstateEdge())
    write_back_assigned_symbols(sdfg, {"n": "n_out"})
    n_out = np.array([2], dtype=np.int32)
    sdfg(flag=flag, n=2, n_out=n_out)
    assert n_out[0] == expected


def test_a_taken_output_name_is_numbered():
    assert output_name("n", {"n"}) == "n_out"
    assert output_name("n", {"n", "n_out", "n_out2"}) == "n_out3"


# Reproducer (never remove): the new value of a symbol dummy was not stored, bindings/block_builders.py
@pytest.mark.parametrize("intent", ["", "inout", "out"])
def test_the_wrapper_passes_the_current_value_and_stores_a_changed_one(intent):
    arg = FrozenArg(fortran_name="n_out", sdfg_name="n_out", kind=FrozenArgKind.ARRAY, dtype="int32", rank=1)
    frozen = FrozenSignature(
        entry="kern", mangled="_QPkern", args=(arg,), free_symbols=(), symbol_outputs={"n_out": "n"}
    )
    dummy = OriginalArg(name="n", fortran_type="integer(c_int)", rank=0, intent=intent, optional=True)
    iface = OriginalInterface(entry="kern", args=(dummy,))
    body = build_wrapper_body(frozen, iface, FlattenPlan(entries=()))
    assert ("    n = 0\n" in body) == (intent == "out")
    assert "n_out = n\n" in body
    tail = build_wrapper_tail(frozen, iface, FlattenPlan(entries=()))
    assert "c_loc(n_out)" in tail
    assert "if (present(n)) then\n      if (n_out /= n) n = n_out\n    end if" in tail
    assert FrozenSignature.from_dict(frozen.to_dict()).symbol_outputs == {"n_out": "n"}


# Reproducer (never remove): a new required argument broke every existing caller, builder/__init__.py
def test_a_loaded_sdfg_returns_the_symbol_without_an_argument(tmp_path: Path):
    sdfg = dace.SDFG("write_back_return")
    sdfg.add_symbol("n", dace.int32)
    sdfg.add_array("__return_0", (1,), dace.int32)
    before = sdfg.add_state("before", is_start_block=True)
    sdfg.add_edge(before, sdfg.add_state("after"), dace.InterstateEdge(assignments={"n": "n - 1"}))
    write_back_assigned_symbols(sdfg, {"n": "__return_0"})
    sdfg.save(str(tmp_path / "saved.sdfg"))
    (returned,) = dace.SDFG.from_file(str(tmp_path / "saved.sdfg"))(n=4)
    assert returned[0] == 3


# Reproducer (never remove): `__return_0` is no Fortran name, bindings/emit_bindings.py
def test_the_wrapper_names_a_returned_array_after_its_variable(tmp_path: Path):
    arg = FrozenArg(fortran_name="n_out", sdfg_name="__return_0", kind=FrozenArgKind.ARRAY, dtype="int32", rank=1)
    frozen = FrozenSignature(
        entry="kern", mangled="_QPkern", args=(arg,), free_symbols=(), symbol_outputs={"__return_0": "n"}
    )
    iface = OriginalInterface(entry="kern", args=(OriginalArg(name="n", fortran_type="integer(c_int)", rank=0),))
    plan = FlattenPlan(entries=())
    text = emit_bindings(frozen, iface, plan, tmp_path / "kern.f90", ("__return_0",)).read_text()
    assert "__return" not in text
    assert "c_loc(n_out)" in text


# Reproducer (never remove): a path without assignment returned an uninitialised value, symbol_writeback.py
@pytest.mark.parametrize(("value", "expected"), [("n", 2), ("0", 0)], ids=["inout", "out"])
def test_a_path_without_assignment_returns_the_entry_value(value, expected):
    sdfg = dace.SDFG(f"write_back_entry_{expected}")
    sdfg.add_symbol("n", dace.int32)
    sdfg.add_symbol("flag", dace.int32)
    sdfg.add_array("__return_0", (1,), dace.int32)
    before = sdfg.add_state("before", is_start_block=True)
    after = sdfg.add_state("after")
    assigned = sdfg.add_state("assigned")
    sdfg.add_edge(before, assigned, dace.InterstateEdge("flag == 1", {"n": "4"}))
    sdfg.add_edge(assigned, after, dace.InterstateEdge())
    sdfg.add_edge(before, after, dace.InterstateEdge("flag != 1"))
    write_back_assigned_symbols(sdfg, {"n": "__return_0"})
    store_entry_values(sdfg, {"__return_0": value})
    (returned,) = sdfg(flag=0, n=2)
    assert returned[0] == expected
