# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Prune unused-but-still-registered array descriptors from a built SDFG.

Struct-flatten + marshal-expansion mints SoA companions for every derived-type
member, including ones only used inside an external callee whose expansion
refused (box/pointer/allocatable/dynamic-shape) -- these stay in
``sdfg.arrays`` with zero references, bloating the kernel signature.  Uses
``get_used_data`` to find genuinely dead names; ``binding_names`` keeps ones
the bindings layer still needs.

The same rule covers a non-transient descriptor (an SDFG argument) nothing
references: an inlined callee's OPTIONAL dummy that every call site leaves
absent has its reads under a PRESENT guard folded to 0, so it is no data the
kernel can touch -- it must not survive as a caller argument.  Entry dummies
(the caller ABI) and module globals the binding imports are kept through
``binding_names``.
"""

from __future__ import annotations

from collections.abc import Set as AbstractSet

import dace
from dace.properties import CodeBlock
from dace.sdfg import nodes as _nodes
from dace.sdfg.sdfg import SDFG
from dace.transformation.passes.prune_symbols import RemoveUnusedSymbols


def _code_text(code: CodeBlock | str | None) -> str:
    """Source text of a code property (``CodeBlock``, plain string, or unset)."""
    if code is None:
        return ""
    if isinstance(code, CodeBlock):
        return code.as_string or ""
    return str(code)


def _collect_live_names(sdfg: SDFG) -> set[str]:
    """Every array name referenced anywhere on this SDFG.  Two surfaces:
    DaCe's ``get_used_data`` per state (AccessNodes/memlets/read-write sets),
    and an identifier-grep over tasklet code / interstate assignments+conditions
    / frame init-exit code (needed because a length-1 scalar promoted to a free
    symbol is only referenced textually).  The grep is over-broad in the safe
    direction -- may keep a dead array, never over-prunes."""
    import re

    _IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z_0-9]*\b")
    from dace.sdfg.utils import get_used_data

    live: set[str] = set()
    for state in sdfg.states():
        live |= get_used_data(state)
    array_names = set(sdfg.arrays.keys())

    def _grep(text: str) -> None:
        if text:
            live.update(set(_IDENT_RE.findall(text)) & array_names)

    for state in sdfg.states():
        for n in state.nodes():
            if isinstance(n, _nodes.Tasklet):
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
    from dace.sdfg.state import ConditionalBlock, LoopRegion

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
    """Drop every non-persistent, non-globally-scoped descriptor with no live
    reference and no bindings-layer reference.  Returns the set of pruned names.

    On the top-level SDFG the symbols only the pruned shapes named go too: DaCe counts a declared symbol as free, so
    the extent of an absent optional (ICON's ``add`` in ``exchange_data_r3d``) would stay an argument without a
    source."""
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
    """Recursively prune dead-descriptor arrays from ``sdfg`` and every
    NestedSDFG body reachable from it (mutated in place).  ``binding_names``
    keeps names the caller or the bindings layer needs regardless of dataflow
    visibility -- the entry's own dummies (the caller ABI), module globals the
    binding imports, and FlattenPlan's ``flat_names`` / writeback companions;
    empty set when no binding-emission concern (e.g. direct-call SDFGs)."""
    dropped = _prune_one(sdfg, binding_names)
    for state in sdfg.states():
        for n in state.nodes():
            if isinstance(n, _nodes.NestedSDFG):
                # Nested SDFG descriptors live in their own table; parent's binding-name set doesn't apply.
                dropped |= prune_unused_arrays(n.sdfg)
    return dropped
