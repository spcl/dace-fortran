# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Explicit zero initialisation of unwritten transients before the body runs."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, cast

import dace
from dace import Memlet, data, dtypes, nodes
from dace.sdfg.state import SDFGState

from dace_fortran.builder.emit_tasklet import add_whole_array_fill
from dace_fortran.dace_types import connectors

if TYPE_CHECKING:
    from dace import SDFG
    from dace.data import Data


def static_zero_size(desc: Data) -> bool:
    """True iff ``desc`` has a statically zero extent in some dimension
    (a ``dimension(0)`` empty array), so it holds no elements to init."""
    for ext in desc.shape:  # symbolic extents -> not static-zero
        try:
            if dace.symbolic.pystr_to_symbolic(ext) == 0:
                return True
        except (TypeError, ValueError):
            continue
    return False


def zero_init_transient(state: SDFGState, name: str, desc: Data) -> None:
    """Emit an explicit zero store into transient ``name`` in ``state``.

    A scalar gets a single ``_out = 0`` tasklet; an array gets a mapped
    tasklet writing zero over its full (possibly symbolic) shape.
    """
    if isinstance(desc, data.Scalar):
        wnode = state.add_access(name)
        tasklet = state.add_tasklet(f"zinit_{name}", {}, connectors(["_out"]), "_out = 0")
        state.add_edge(tasklet, "_out", wnode, None, Memlet(data=name, subset="0"))
        return
    add_whole_array_fill(state, name, desc.shape, "0", label=f"zinit_{name}")


def written_data(states: Iterable[SDFGState]) -> set[str]:
    """Names of the containers some access node of ``states`` has an incoming edge for."""
    return {node.data for state in states for node in state.data_nodes() if state.in_degree(node) > 0}


def zero_init_unwritten_transients(sdfg: SDFG, value_symbol_provenance: dict[str, tuple[str, str]]) -> None:
    """Zero-initialise every transient that is read but never written, in a new entry state.

    Such transients model default-initialised module globals and unbindable section aliases, so zero is the right
    value. ``AccessNode.setzero`` is not used: it only zeroes if that node happens to be the allocation site.
    """
    # Collect writes over all states first: the write may sit in a later state than the first read.
    written = written_data(sdfg.states())
    # An array frozen into a value symbol must keep its seeded value.
    value_symbol_arrays = {arr for arr, _ in value_symbol_provenance.values()}
    targets: dict[str, Any] = {}  # name -> descriptor, deduplicated across states
    read_nodes: dict[str, list[Any]] = {}  # name -> list of producer-less read AccessNodes
    for state in sdfg.states():
        for node in state.nodes():
            if not isinstance(node, nodes.AccessNode):
                continue
            name = node.data
            desc = sdfg.arrays.get(name)
            if desc is None or not desc.transient:
                continue
            # Views / References / Streams carry their own init
            # semantics in the validator -- leave them.
            if isinstance(desc, (data.View, data.Reference, data.Stream)):
                continue
            # Baked constants already hold their data (and are exempt from
            # the warning); writing zero would clobber them.
            if name in sdfg.constants_prop or name in value_symbol_arrays:
                continue
            # Only producer-less reads (never written anywhere, read here).
            if name in written or state.out_degree(node) == 0:
                continue
            targets[name] = desc
            read_nodes.setdefault(name, []).append(node)
    if not targets:
        return
    init_state = None
    for name, desc in targets.items():
        # A zero-sized transient has nothing to store and an empty map would warn, so ``setzero`` silences the
        # validator.
        if static_zero_size(desc):
            for node in read_nodes[name]:
                node.setzero = True
            # On the stack it would become ``float x[0] = {0}``, which GCC rejects.
            desc.storage = dtypes.StorageType.CPU_Heap
            continue
        if init_state is None:
            # dace annotates ``add_state_before``'s anchor as an SDFGState; any control-flow block works.
            init_state = sdfg.add_state_before(
                cast(SDFGState, sdfg.start_block), "init_unwritten_globals", is_start_block=True
            )
        zero_init_transient(init_state, name, desc)
