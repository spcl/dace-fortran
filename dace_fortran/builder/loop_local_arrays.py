# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Place the arrays a loop owns on the stack.

A Fortran ``ALLOCATE`` / automatic array inside a ``DO`` body becomes a transient whose
size is often a runtime value; on the heap it costs an allocation per iteration.  An array that is
only ever touched inside one outermost loop is private to that loop, so it is marked
``StorageType.Register(force=True)``, which places it on the stack whatever its size; a symbolic size
becomes a variable-length array.
"""

from __future__ import annotations

from dace import data, dtypes
from dace.sdfg import SDFG
from dace.sdfg.state import ControlFlowBlock, LoopRegion, SDFGState

from dace_fortran import extended
from dace_fortran.demote_symbols import enclosing_loops


def _outermost_loop(block: ControlFlowBlock) -> LoopRegion | None:
    """The outermost ``LoopRegion`` of ``block``'s own SDFG that contains it (the block itself included)."""
    loops = enclosing_loops(block)
    return loops[-1] if loops else None


def place_loop_local_arrays_on_stack(sdfg: SDFG) -> None:
    """Mark every transient array without a requested lifetime accessed within a single outermost loop (and nowhere
    else) of its SDFG as ``StorageType.Register(force=True)``."""
    for sd in sdfg.all_sdfgs_recursive():
        owners: dict[str, set[LoopRegion | None]] = {}
        array_names = sd.arrays.keys()  # walks every descriptor: once per SDFG, not per block

        def own(names: set[str], loop: LoopRegion | None) -> None:
            for name in names & array_names:
                owners.setdefault(name, set()).add(loop)

        for block in sd.all_control_flow_blocks():
            if isinstance(block, SDFGState):
                own({node.data for node in block.data_nodes()}, _outermost_loop(block))
            else:
                own(block.used_symbols(all_symbols=True, with_contents=False), _outermost_loop(block))
        for edge in sd.all_interstate_edges():
            own(edge.data.read_symbols(), _outermost_loop(edge.src))

        for name, loops in owners.items():
            desc = sd.arrays[name]
            if (
                type(desc) is data.Array
                and desc.transient
                and extended.allocated_automatically(desc)
                and desc.storage in (dtypes.StorageType.Default, dtypes.StorageType.Register)
                and len(loops) == 1
                and None not in loops
            ):
                desc.storage = dtypes.StorageType.Register(force=True)
