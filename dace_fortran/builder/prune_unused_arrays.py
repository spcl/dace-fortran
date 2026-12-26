# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Prune array descriptors that are registered but never referenced.

Struct flattening mints companions for every member, and an absent OPTIONAL dummy folds its reads away. Either
would bloat the kernel signature. ``binding_names`` keeps what the caller ABI or the bindings still need.
"""

from __future__ import annotations

import re
from collections.abc import Set as AbstractSet

import dace
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.sdfg import SDFG
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.sdfg.utils import get_used_data
from dace.transformation.passes.prune_symbols import RemoveUnusedSymbols

_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z_0-9]*\b")


def _code_text(code: CodeBlock | str | None) -> str:
    """Source text of a code property (``CodeBlock``, plain string, or unset)."""
    if code is None:
        return ""
    if isinstance(code, CodeBlock):
        return code.as_string or ""
    return str(code)


def _collect_live_names(sdfg: SDFG) -> set[str]:
    """Every array name referenced on this SDFG: ``get_used_data`` per state, plus an identifier grep over code blocks
    (a length-1 scalar used as a symbol appears only as text). The grep may keep a dead array, never over-prunes.
    """
    live: set[str] = set()
    for state in sdfg.states():
        live |= get_used_data(state)
    array_names = set(sdfg.arrays.keys())

    def _grep(text: str) -> None:
        if text:
            live.update(set(_IDENT_RE.findall(text)) & array_names)

    for state in sdfg.states():
        for n in state.nodes():
            if isinstance(n, nodes.Tasklet):
                for cb in (n.code, n.code_global, n.code_init, n.code_exit):
                    _grep(_code_text(cb))
    for isedge in sdfg.all_interstate_edges():
        # assignments map target -> CodeBlock-or-string RHS; condition is its own CodeBlock.
        for v in isedge.data.assignments.values():
            _grep(str(v) if v is not None else "")
        cond = isedge.data.condition
        _grep(_code_text(cond))
    # Control-flow regions (LoopRegion/ConditionalBlock) carry their own
    # conditions naming SDFG arrays directly -- interstate edges don't have them.
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion):
            for cb in (region.loop_condition, region.init_statement, region.update_statement):
                _grep(_code_text(cb))
        elif isinstance(region, ConditionalBlock):
            for cond, _branch in region.branches:
                _grep(_code_text(cond))
    for cb in (sdfg.init_code.get("frame"), sdfg.exit_code.get("frame")):
        _grep(_code_text(cb))
    return live


def _prune_one(sdfg: SDFG, binding_names: AbstractSet[str]) -> set[str]:
    """Drop every non-persistent, non-global descriptor with no live or bindings reference. Returns the pruned names.

    On the top-level SDFG, symbols only the pruned shapes named go too: DaCe counts a declared symbol as free, so the
    extent of an absent optional would stay an argument without a source.
    """
    live = _collect_live_names(sdfg)
    live |= set(sdfg.symbols.keys())  # symbol-promoted scalars
    live |= {str(s) for s in sdfg.free_symbols}  # free symbol references
    live |= binding_names  # FlattenPlan, caller ABI + module-import keepers
    dropped: set[str] = set()
    extents: set[str] = set()
    for name in list(sdfg.arrays.keys()):
        if name in live:
            continue
        desc = sdfg.arrays[name]
        # Persistent/Global lifetime descriptors are kept regardless of dataflow
        # visibility -- the runtime allocator manages them; dropping breaks codegen.
        if desc.lifetime in (dace.AllocationLifetime.Persistent, dace.AllocationLifetime.Global):
            continue
        extents |= {str(s) for s in desc.free_symbols}
        del sdfg.arrays[name]
        dropped.add(name)
    if extents and sdfg.parent_nsdfg_node is None:
        unused = RemoveUnusedSymbols()
        unused.symbols = extents
        unused.recursive = False
        unused.apply_pass(sdfg, {})
    return dropped


def prune_unused_arrays(sdfg: SDFG, binding_names: AbstractSet[str] = frozenset()) -> set[str]:
    """Prune ``sdfg`` and every nested SDFG in place. ``binding_names`` are kept whatever the dataflow shows: entry
    dummies, imported module globals and FlattenPlan's ``flat_names`` / writeback companions.
    """
    dropped = _prune_one(sdfg, binding_names)
    for state in sdfg.states():
        for n in state.nodes():
            if isinstance(n, nodes.NestedSDFG):
                # Nested SDFG descriptors live in their own table; parent's binding-name set doesn't apply.
                dropped |= prune_unused_arrays(n.sdfg)
    return dropped
