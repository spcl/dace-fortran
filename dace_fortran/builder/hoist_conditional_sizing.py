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

from dace import InterstateEdge, data, dtypes
from dace.sdfg import SDFG
from dace.sdfg import nodes as nd
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
)
from dace.symbolic import free_symbols_and_functions


def _block_accesses_array(block: ControlFlowBlock, access_states: set[SDFGState]) -> bool:
    """True iff ``block`` is or contains any state in ``access_states``."""
    if isinstance(block, SDFGState):
        return block in access_states
    if isinstance(block, AbstractControlFlowRegion):
        return any(st in access_states for st in block.states())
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


def _prefix_defined_symbols(prefix: set[ControlFlowBlock], arm: ControlFlowRegion) -> set[str]:
    """Symbols assigned or loop-bound inside ``prefix`` or on edges leaving ``prefix``."""
    defined: set[str] = set()
    for blk in prefix:
        if isinstance(blk, AbstractControlFlowRegion):
            for edge in blk.all_interstate_edges():
                defined.update(str(k) for k in edge.data.assignments)
            for sub in blk.all_control_flow_regions():
                if isinstance(sub, LoopRegion) and sub.loop_variable:
                    defined.add(sub.loop_variable)
    for edge in arm.edges():
        if edge.src in prefix:
            defined.update(str(k) for k in edge.data.assignments)
    return defined


def _remainder_free_symbols(remainder: set[ControlFlowBlock], arm: ControlFlowRegion) -> set[str]:
    """Symbols read by ``remainder`` blocks or interstate edges originating in ``remainder``."""
    free: set[str] = set()
    for blk in remainder:
        free.update(str(s) for s in blk.free_symbols)
    for edge in arm.edges():
        if edge.src in remainder:
            free.update(str(s) for s in edge.data.free_symbols)
    return free


def _cond_reads(cond_block: ConditionalBlock) -> set[str]:
    """Symbols and data names referenced by any branch condition of ``cond_block``."""
    for cond, _ in cond_block.branches:
        if cond is not None:
            return {str(s) for s in cond_block.used_symbols(all_symbols=True, with_contents=False)}
    return set()


def _block_dominates_accesses(
    parent: ControlFlowRegion, cond_block: ConditionalBlock, access_states: set[SDFGState]
) -> bool:
    """True iff every access state lives inside ``parent`` and ``cond_block`` dominates all of them."""
    parent_states = set(parent.states())
    if not access_states.issubset(parent_states):
        return False
    access_children = {child for child in parent.nodes() if _block_accesses_array(child, access_states)}
    if cond_block not in access_children:
        return False
    start = parent.start_block
    if start is None or start is cond_block:
        return True
    visited: set[ControlFlowBlock] = {start}
    stack: list[ControlFlowBlock] = [start]
    while stack:
        cur = stack.pop()
        if cur in access_children:
            return False
        for succ in parent.successors(cur):
            if succ is not cond_block and succ not in visited:
                visited.add(succ)
                stack.append(succ)
    return True


def _arm_sizing_prefix(
    arm: ControlFlowRegion, access_states: set[SDFGState], sizes: set[str]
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
    if any(_block_accesses_array(b, access_states) for b in prefix):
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
    if arm.start_block not in prefix:
        return None

    # Splitting prefix into a separate ConditionalBlock breaks dominance for any non-size symbol defined in
    # prefix and consumed in remainder (e.g. a nested branch condition ``if_cond_*`` or loop variable), which
    # would leak that symbol into ``sdfg.free_symbols``.
    prefix_defs = _prefix_defined_symbols(prefix, arm)
    # A symbol an extent is computed from (``qgm_d0 = nij``) is part of the sizing: the prefix always runs first under
    # the same condition, and it is defined at entry afterwards.
    feeds = {
        name
        for edge in arm.all_interstate_edges()
        for key, value in edge.data.assignments.items()
        if key in sizes
        for name in free_symbols_and_functions(value)
    }
    non_size_defs = prefix_defs - sizes - feeds
    if non_size_defs and (non_size_defs & _remainder_free_symbols(remainder, arm)):
        return None

    return prefix, split_entry


def _split_conditional_for_array(
    sd: SDFG, cond_block: ConditionalBlock, access_states: set[SDFGState], sizes: set[str]
) -> bool:
    """Hoist the sizing prefixes of ``cond_block``'s arms into a preceding ``ConditionalBlock``."""
    parent = cond_block.parent_graph
    if not isinstance(parent, ControlFlowRegion):
        return False

    cond_reads = _cond_reads(cond_block)
    arm_plans: list[tuple[set[ControlFlowBlock], ControlFlowBlock | None]] = []
    any_prefix = False
    for _, arm in cond_block.branches:
        plan = _arm_sizing_prefix(arm, access_states, sizes)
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
        sym_transients = {
            name: {str(s) for s in desc.free_symbols}
            for name, desc in sd.arrays.items()
            if (
                type(desc) is data.Array
                and desc.transient
                and desc.lifetime == dtypes.AllocationLifetime.Scope
                and desc.free_symbols
            )
        }
        if not sym_transients:
            continue
        all_size_syms = set().union(*sym_transients.values())

        # Single pass over ConditionalBlocks: only those assigning some transient's size symbol can matter.
        cond_assigned: dict[ConditionalBlock, set[str]] = {}
        for blk in sd.all_control_flow_blocks():
            if not isinstance(blk, ConditionalBlock):
                continue
            assigned = {str(k) for e in blk.all_interstate_edges() for k in e.data.assignments}
            hit = assigned & all_size_syms
            if hit:
                cond_assigned[blk] = hit
        if not cond_assigned:
            continue

        active_syms = set().union(*cond_assigned.values())
        candidates = {name: sizes for name, sizes in sym_transients.items() if sizes & active_syms}
        if not candidates:
            continue

        # Single linear pass over states to index accessing states for candidate arrays only.
        cand_names = set(candidates)
        cand_descs = {n: sd.arrays[n] for n in cand_names}
        array_to_states: dict[str, set[SDFGState]] = {n: set() for n in cand_names}
        for st in sd.states():
            for node in st.nodes():
                if isinstance(node, nd.AccessNode) and node.data in cand_names:
                    array_to_states[node.data].add(st)
            parent = st.parent_graph
            if parent is not None:
                for e in parent.out_edges(st):
                    for used in e.data.used_arrays(cand_descs):
                        if used in cand_names:
                            array_to_states[used].add(st)

        # Split qualifying (cond_block, array) pairs; track tried pairs so work is bounded even on large SDFGs.
        tried: set[tuple[int, str]] = set()
        for blk, blk_syms in list(cond_assigned.items()):
            parent = blk.parent_graph
            if not isinstance(parent, ControlFlowRegion):
                continue
            blk_states = set(blk.states())
            arm_state_sets = [set(arm.states()) for _, arm in blk.branches]
            for name, sizes in candidates.items():
                if not (sizes & blk_syms):
                    continue
                key = (id(blk), name)
                if key in tried:
                    continue
                tried.add(key)
                access_states = array_to_states[name]
                if not access_states:
                    continue
                arm_hits = sum(1 for a_states in arm_state_sets if a_states & access_states)
                if arm_hits == 0:
                    continue
                outside = bool(access_states - blk_states)
                if arm_hits < 2 and not outside:
                    continue
                if not _block_dominates_accesses(parent, blk, access_states):
                    continue
                if _split_conditional_for_array(sd, blk, access_states, sizes):
                    # Refresh arm_state_sets / blk_states since prefix states moved out of blk.
                    blk_states = set(blk.states())
                    arm_state_sets = [set(arm.states()) for _, arm in blk.branches]
