# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit probes for the builder helpers extracted out of ``SDFGBuilder``.

Each case is one that occurs in bridge output: a producer-less transient read, a
``dimension(0)`` empty array, and an access node naming an unregistered array.
"""

import dace
import numpy as np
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


def _zinit_tasklets(sdfg: dace.SDFG, name: str) -> list:
    """The zero-init tasklets ``zero_init_unwritten_transients`` added for ``name``."""
    return [
        n
        for s in sdfg.states()
        for n in s.nodes()
        if isinstance(n, dace.nodes.Tasklet) and n.label.startswith(f"zinit_{name}")
    ]


def test_zero_init_writes_an_unwritten_transient() -> None:
    sdfg = dace.SDFG("unwritten")
    _read_only_transient(sdfg, "tmp", [4])
    zero_init_unwritten_transients(sdfg, {})
    assert _zinit_tasklets(sdfg, "tmp"), "expected a zinit tasklet for the producer-less transient"


def test_zero_init_leaves_a_written_transient_alone() -> None:
    sdfg = dace.SDFG("written")
    sdfg.add_array("tmp", [4], dace.float64, transient=True)
    state = sdfg.add_state()
    writer = state.add_tasklet("writes", {}, {"_out": None}, "_out = 1.0")
    access = state.add_access("tmp")
    state.add_edge(writer, "_out", access, None, dace.Memlet("tmp[0]"))
    zero_init_unwritten_transients(sdfg, {})
    assert not _zinit_tasklets(sdfg, "tmp")


def test_zero_init_skips_a_static_zero_extent() -> None:
    assert static_zero_size(dace.data.Array(dtype=dace.float64, shape=[0, 3]))
    assert not static_zero_size(dace.data.Array(dtype=dace.float64, shape=[dace.symbol("n")]))


def test_zero_init_marks_an_empty_array_with_setzero() -> None:
    sdfg = dace.SDFG("empty")
    _read_only_transient(sdfg, "tmp", [0])
    zero_init_unwritten_transients(sdfg, {})
    reads = [n for s in sdfg.states() for n in s.nodes() if isinstance(n, dace.nodes.AccessNode) and n.data == "tmp"]
    assert reads and all(n.setzero for n in reads)


# Reproducer: ICON's dycore stopped building: its unused single-precision receive buffer is a loop-local array of size
# 0, which was placed on the stack as ``float x[0] = {0}``
def test_an_empty_array_on_the_stack_compiles(tmp_path) -> None:
    sdfg = dace.SDFG("empty_on_the_stack")
    sdfg.build_folder = str(tmp_path)
    sdfg.add_transient("tmp", [0], dace.float32, storage=dace.StorageType.Register(force=True))
    sdfg.add_array("out", [1], dace.float32)
    sdfg.add_state().add_mapped_tasklet(
        "reads",
        {"i": "0:0"},
        {"_in": dace.Memlet("tmp[i]")},
        "_out = _in",
        {"_out": dace.Memlet("out[0]")},
        external_edges=True,
    )
    zero_init_unwritten_transients(sdfg, {})
    out = np.full(1, 3.0, dtype=np.float32)
    sdfg(out=out)
    assert out[0] == 3.0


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
