# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Hoist branch-computed transient sizing out of the conditional that allocates the array.

DaCe allocates a scope-lifetime transient at the block that dominates all of its accesses.  When a Fortran
``IF`` computes a transient's extent (for example, QE ``qvan_init`` summing ``nij`` inside ``IF (okvan)`` before
``ALLOCATE(qgm(ngms, nij))``, or an ``IF/ELSE`` assigning ``a_d0`` and filling ``a`` in each arm before post-``IF``
reads), that dominating ``ConditionalBlock`` runs BEFORE the extent assignment, so DaCe would allocate with the
initial ``0`` extent.

Splitting the sizing prefix of each arm into a preceding ``ConditionalBlock`` with the same branch conditions ensures
every shape symbol is assigned before the allocating ``ConditionalBlock`` is entered.
"""

from __future__ import annotations

import copy
from typing import cast

from dace import InterstateEdge, data, dtypes
from dace.sdfg import SDFG
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    SDFGState,
)


def _block_accesses_array(block: ControlFlowBlock, name: str) -> bool:
    """True iff ``block`` (or any nested state inside it) reads or writes ``name``."""
    if isinstance(block, SDFGState):
        states = [block]
    elif isinstance(block, AbstractControlFlowRegion):
        states = list(block.states())
    else:
        return False
    for st in states:
        if any(node.data == name for node in st.data_nodes()):
            return True
        if any(name in node.free_symbols for node in st.nodes() if not hasattr(node, "data")):
            return True
        parent = st.parent_graph
        if parent is not None:
            arrays = st.sdfg.arrays
            if any(name in e.data.used_arrays(arrays) for e in parent.out_edges(st)):
                return True
    return False


def _block_writes_symbols_or_data(block: ControlFlowBlock) -> set[str]:
    """Names of symbols and data containers written anywhere inside ``block``."""
    written: set[str] = set()
    if isinstance(block, SDFGState):
        for node in block.data_nodes():
            if block.in_degree(node) > 0:
                written.add(node.data)
    elif isinstance(block, AbstractControlFlowRegion):
        for st in block.states():
            for node in st.data_nodes():
                if st.in_degree(node) > 0:
                    written.add(node.data)
        for edge in block.all_interstate_edges():
            written.update(str(k) for k in edge.data.assignments)
    return written


def _cond_reads(cond_block: ConditionalBlock) -> set[str]:
    """Symbols and data names referenced by any branch condition of ``cond_block``."""
    reads: set[str] = set()
    for cond, _ in cond_block.branches:
        if cond is not None:
            reads.update(cond_block.used_symbols(all_symbols=True, with_contents=False))
            break
    return reads


def _arm_sizing_prefix(
    arm: ControlFlowRegion, name: str, sizes: set[str]
) -> tuple[set[ControlFlowBlock], ControlFlowBlock | None] | None:
    """Compute ``(prefix_nodes, split_entry)`` for one arm, or ``None`` if the arm cannot be cleanly split.

    An empty ``prefix_nodes`` means this arm does not assign any symbol in ``sizes``.
    ``split_entry is None`` with non-empty ``prefix_nodes`` means the entire arm is a sizing prefix with no access.
    """
    nodes = list(arm.nodes())
    if not nodes:
        return set(), None

    sizing_seeds: set[ControlFlowBlock] = set()
    for blk in nodes:
        if isinstance(blk, AbstractControlFlowRegion) and any(
            e.data.assignments.keys() & sizes for e in blk.all_interstate_edges()
        ):
            sizing_seeds.add(blk)
    for edge in arm.edges():
        if edge.data.assignments.keys() & sizes:
            sizing_seeds.add(edge.src)

    if not sizing_seeds:
        return set(), None

    # Backward closure from sizing_seeds to capture every block needed to compute the size.
    prefix: set[ControlFlowBlock] = set(sizing_seeds)
    stack = list(sizing_seeds)
    while stack:
        cur = stack.pop()
        for pred in arm.predecessors(cur):
            if pred not in prefix:
                prefix.add(pred)
                stack.append(pred)

    # Cannot hoist past an access to the array itself.
    if any(_block_accesses_array(b, name) for b in prefix):
        return None

    remainder = set(nodes) - prefix
    if not remainder:
        return prefix, None

    # No edge may re-enter the prefix from the remainder.
    if any(e.dst in prefix for e in arm.edges() if e.src in remainder):
        return None

    # Every edge leaving prefix into remainder must enter a single block (the new start_block of arm).
    cut_targets = {e.dst for e in arm.edges() if e.src in prefix and e.dst in remainder}
    if len(cut_targets) != 1:
        return None
    split_entry = next(iter(cut_targets))
    # Every block in remainder must be reachable from split_entry (and no other start block).
    if arm.start_block not in prefix:
        return None
    return prefix, split_entry


def _split_conditional_for_array(sd: SDFG, cond_block: ConditionalBlock, name: str, sizes: set[str]) -> bool:
    """Hoist the sizing prefixes of ``cond_block``'s arms into a preceding ``ConditionalBlock``."""
    parent = cond_block.parent_graph
    if not isinstance(parent, ControlFlowRegion):
        return False

    cond_reads = _cond_reads(cond_block)
    arm_plans: list[tuple[set[ControlFlowBlock], ControlFlowBlock | None]] = []
    any_prefix = False
    for _, arm in cond_block.branches:
        plan = _arm_sizing_prefix(arm, name, sizes)
        if plan is None:
            return False
        prefix, _ = plan
        if prefix:
            any_prefix = True
            # Prefix must not mutate any symbol/scalar tested by the conditional's own branch guards.
            if cond_reads:
                written: set[str] = set()
                for b in prefix:
                    written.update(_block_writes_symbols_or_data(b))
                for e in arm.edges():
                    if e.src in prefix:
                        written.update(str(k) for k in e.data.assignments)
                if written & cond_reads:
                    return False
        arm_plans.append(plan)

    if not any_prefix:
        return False

    size_cond = ConditionalBlock(f"{cond_block.label}_size", sdfg=sd, parent=parent)
    parent.add_node(size_cond, ensure_unique_name=True)

    for idx, ((cond, arm), (prefix, split_entry)) in enumerate(zip(cond_block.branches, arm_plans, strict=True)):
        size_arm = ControlFlowRegion(f"{arm.label}_size_{idx}", sdfg=sd, parent=size_cond)
        if not prefix:
            size_arm.add_state(f"{arm.label}_size_noop_{idx}", is_start_block=True)
        else:
            orig_start = arm.start_block
            internal_edges = [(e.src, e.dst, e.data) for e in arm.edges() if e.src in prefix and e.dst in prefix]
            cut_edges = [(e.src, e.data) for e in arm.edges() if e.src in prefix and e.dst not in prefix]
            prefix_ordered = [b for b in arm.nodes() if b in prefix]

            for b in prefix_ordered:
                arm.remove_node(b)
            for b in prefix_ordered:
                size_arm.add_node(b, is_start_block=(b is orig_start))
            for src, dst, edata in internal_edges:
                size_arm.add_edge(src, dst, edata)

            if cut_edges:
                done = size_arm.add_state(f"{arm.label}_size_done_{idx}")
                for src, edata in cut_edges:
                    size_arm.add_edge(src, done, edata)

            if split_entry is not None:
                arm.start_block = arm.node_id(split_entry)
            else:
                arm.add_state(f"{arm.label}_after_size_{idx}", is_start_block=True)

        size_cond.add_branch(copy.deepcopy(cond) if cond is not None else None, size_arm)

    # Splice size_cond immediately before cond_block in parent.
    was_start = parent.start_block is cond_block
    in_edges = list(parent.in_edges(cond_block))
    for e in in_edges:
        parent.remove_edge(e)
        parent.add_edge(e.src, size_cond, e.data)
    parent.add_edge(size_cond, cond_block, InterstateEdge())
    if was_start:
        parent.start_block = parent.node_id(size_cond)
    sd.reset_cfg_list()
    return True


def hoist_conditional_sizing(sdfg: SDFG) -> None:
    """Split branch-computed sizing prefixes ahead of conditionals that dominate a transient's accesses."""
    for sd in sdfg.all_sdfgs_recursive():
        # Guard against unbounded iteration in malformed graphs.
        max_splits = sum(1 for b in sd.all_control_flow_blocks() if isinstance(b, ConditionalBlock)) * 4 + 1
        for _ in range(max_splits):
            changed = False
            for name, desc in sd.arrays.items():
                if (
                    type(desc) is not data.Array
                    or not desc.transient
                    or desc.lifetime != dtypes.AllocationLifetime.Scope
                    or not desc.free_symbols
                ):
                    continue
                sizes = {str(s) for s in desc.free_symbols}
                access_states = {st for st in sd.states() if _block_accesses_array(st, name)}
                if not access_states:
                    continue
                for blk in list(sd.all_control_flow_blocks()):
                    if not isinstance(blk, ConditionalBlock):
                        continue
                    if not any(e.data.assignments.keys() & sizes for e in blk.all_interstate_edges()):
                        continue
                    arm_hits = [arm for _, arm in blk.branches if set(arm.states()) & access_states]
                    if not arm_hits:
                        continue
                    # Only needed when the conditional itself dominates accesses across >=2 arms or outside it.
                    outside = bool(access_states - set(blk.states()))
                    if len(arm_hits) < 2 and not outside:
                        continue
                    if _split_conditional_for_array(sd, cast(ConditionalBlock, blk), name, sizes):
                        changed = True
                        break
                if changed:
                    break
            if not changed:
                break
