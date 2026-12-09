# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit probes for the builder helpers extracted out of ``SDFGBuilder``.

Each case is one that occurs in bridge output: a producer-less transient read, a
``dimension(0)`` empty array, and an access node naming an unregistered array.
"""

import dace
import pytest

from dace_fortran.builder.diagnostics import diagnose_unresolved_access_nodes, diagnose_unresolved_free_symbols
from dace_fortran.builder.zero_init import static_zero_size, zero_init_unwritten_transients


def _read_only_transient(sdfg: dace.SDFG, name: str, shape: list, dtype=dace.float64) -> None:
    """A transient that is only ever read -- the producer-less shape zero_init targets."""
    sdfg.add_array(name, shape, dtype, transient=True)
    state = sdfg.add_state()
    access = state.add_access(name)
    tasklet = state.add_tasklet("reads", {name}, {"_out": None}, f"_out = {name}[0]")
    state.add_edge(access, None, tasklet, name, dace.Memlet(f"{name}[0]"))


def test_zero_init_writes_an_unwritten_transient() -> None:
    sdfg = dace.SDFG("unwritten")
    _read_only_transient(sdfg, "tmp", [4])
    zero_init_unwritten_transients(sdfg, {})
    init = [s for s in sdfg.states() if any(getattr(n, "label", "").startswith("zinit_tmp") for n in s.nodes())]
    assert init, "expected a zinit tasklet for the producer-less transient"


def test_zero_init_leaves_a_written_transient_alone() -> None:
    sdfg = dace.SDFG("written")
    sdfg.add_array("tmp", [4], dace.float64, transient=True)
    state = sdfg.add_state()
    writer = state.add_tasklet("writes", {}, {"_out": None}, "_out = 1.0")
    access = state.add_access("tmp")
    state.add_edge(writer, "_out", access, None, dace.Memlet("tmp[0]"))
    zero_init_unwritten_transients(sdfg, {})
    assert not [s for s in sdfg.states() if any(getattr(n, "label", "").startswith("zinit_tmp") for n in s.nodes())]


def test_zero_init_skips_a_static_zero_extent() -> None:
    assert static_zero_size(dace.data.Array(dtype=dace.float64, shape=[0, 3]))
    assert not static_zero_size(dace.data.Array(dtype=dace.float64, shape=[dace.symbol("n")]))


def test_zero_init_marks_an_empty_array_with_setzero() -> None:
    sdfg = dace.SDFG("empty")
    _read_only_transient(sdfg, "tmp", [0])
    zero_init_unwritten_transients(sdfg, {})
    reads = [n for s in sdfg.states() for n in s.nodes() if getattr(n, "data", None) == "tmp"]
    assert reads and all(n.setzero for n in reads)


def test_diagnose_unresolved_access_node_names_the_array() -> None:
    sdfg = dace.SDFG("bad_access")
    state = sdfg.add_state()
    state.add_access("nowhere")
    with pytest.raises(RuntimeError, match="nowhere"):
        diagnose_unresolved_access_nodes(sdfg)


def test_diagnose_unresolved_free_symbol_names_the_use_site() -> None:
    sdfg = dace.SDFG("bad_symbol")
    state = sdfg.add_state()
    state.add_tasklet("uses", {}, {}, "x = orphan_sym + 1")
    with pytest.raises(RuntimeError, match="orphan_sym") as err:
        diagnose_unresolved_free_symbols(sdfg, {"orphan_sym"})
    assert "tasklet" in str(err.value)
