# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Refuse a transient array whose size is assigned while it is allocated.

DaCe allocates an array once and reads the size symbols there, so a later assignment leaves it too
small.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Iterator
from typing import Any, cast

import networkx as nx
from dace import InterstateEdge, data, symbolic
from dace.codegen.targets.framecode import (
    DaCeCodeGenerator,
    allocation_block,
    late_allocation_block,
    paired_allocation_blocks,
)
from dace.sdfg import SDFG
from dace.sdfg.replace import replace_properties_dict
from dace.sdfg.state import AbstractControlFlowRegion, ConditionalBlock, ControlFlowBlock, LoopRegion, SDFGState

#: States whose outgoing edge gives 0 to what the program has not assigned or allocated yet.
_ENTRY_STATES = ("allocated_extents_at_entry", "define_local_symbols")


def _size_symbols(desc: data.Data) -> set[str]:
    return {str(s) for s in desc.free_symbols}


def _alive(first: ControlFlowBlock, last: ControlFlowBlock) -> Iterator[Any]:
    """The blocks and interstate edges that run from entering ``first`` until ``last`` is left."""
    seen: set[ControlFlowBlock] = set()
    stack = [first]
    while stack:
        block = stack.pop()
        if block in seen:
            continue
        seen.add(block)
        yield block
        if isinstance(block, AbstractControlFlowRegion):
            yield from block.all_control_flow_blocks()
            yield from block.all_interstate_edges()
        # A sink continues behind the region around it; ``first`` can sit deeper than ``last``.
        while (
            block is not last and not block.parent_graph.out_edges(block) and not isinstance(block.parent_graph, SDFG)
        ):
            block = block.parent_graph
        if block is last:
            continue
        for edge in block.parent_graph.out_edges(block):
            yield edge
            stack.append(edge.dst)


def _allocate_values(edges: list[Any], extent: str) -> list[str]:
    """What the ``ALLOCATE`` sites assign to ``extent``, without the one ``0`` the builder gives it at the entry."""
    values = [str(edge.data.assignments[extent]) for edge in edges if extent in edge.data.assignments]
    if "0" in values:
        values.remove("0")
    return values


def _in_loop(edge: Any) -> bool:
    graph = edge.src.parent_graph
    while not isinstance(graph, (SDFG, LoopRegion)):
        graph = graph.parent_graph
    return isinstance(graph, LoopRegion)


def assign_invariant_extents_once(sdfg: SDFG) -> None:
    """Move the extent symbol of a transient to one assignment at the start, where every site gives it the same value
    of symbols nothing assigns: each inlined copy of an ``ALLOCATE`` repeats it, one in a loop runs again, and DaCe
    sizes an array once.
    """
    for sd in sdfg.all_sdfgs_recursive():
        edges = list(sd.all_interstate_edges())
        values: dict[str, list[str]] = {}
        for edge in edges:
            for name, value in edge.data.assignments.items():
                values.setdefault(name, []).append(value)
        repeated = {name for edge in edges if _in_loop(edge) for name in edge.data.assignments}
        loops = {r.loop_variable for r in sd.all_control_flow_regions() if isinstance(r, LoopRegion)}
        fixed = set(sd.symbols) - set(values) - loops - set(sd.arrays)
        extents = {s for desc in sd.arrays.values() if desc.transient for s in _size_symbols(desc)}
        own = {f"{name}_d{dim}" for name, desc in sd.arrays.items() if desc.transient for dim in range(len(desc.shape))}
        once = {
            name: sites[0]
            for name in sorted(extents & set(values))
            if (sites := _allocate_values(edges, name) if name in own else values[name])
            and (len(sites) > 1 or name in repeated)
            and len(set(sites)) == 1
            and {str(s) for s in symbolic.pystr_to_symbolic(sites[0]).free_symbols} <= fixed
        }
        if not once:
            continue
        for edge in edges:
            for name in once.keys() & edge.data.assignments.keys():
                del edge.data.assignments[name]
        sd.add_state_before(sd.start_block, "extents", is_start_block=True, assignments=once)


def _may_run_before(first: Any, second: Any) -> bool:
    """Whether interstate edge ``first`` may be taken before ``second``; ``True`` for two edges of one loop."""

    def positions(graph: Any, block: Any) -> dict[Any, Any]:
        """``graph`` and each one around it -> the block that holds the edge there."""
        found = {graph: block}
        while not isinstance(graph, SDFG):
            graph, block = graph.parent_graph, graph
            found[graph] = block
        return found

    before = positions(first.src.parent_graph, first.dst)
    after = positions(second.src.parent_graph, second.src)
    shared = [graph for graph in before if graph in after]  # innermost first
    if any(isinstance(graph, LoopRegion) for graph in shared):
        return True
    if isinstance(shared[0], ConditionalBlock):
        return False  # two arms of one branch
    return bool(nx.has_path(shared[0].nx, before[shared[0]], after[shared[0]]))


def extent_at_call(sdfg: SDFG, extent: str, free: set[str]) -> str:
    """The value the ``ALLOCATE`` of the program gives the extent symbol ``extent``, where every site gives it the same
    value of symbols of the call that still have their value of the call there; else ``extent`` itself.

    :param free: the free symbols of ``sdfg``, which are slow to collect.
    """
    edges = list(sdfg.all_interstate_edges())
    values = set(_allocate_values(edges, extent))
    if len(values) != 1:
        return extent
    value = values.pop()
    sites = [edge for edge in edges if str(edge.data.assignments.get(extent)) == value]
    names = {str(s) for s in cast(Any, symbolic.pystr_to_symbolic(value)).free_symbols}
    if extent in free or not names <= free:
        return extent
    changes = [edge for edge in edges if names & edge.data.assignments.keys()]
    if any(change is site or _may_run_before(change, site) for change in changes for site in sites):
        return extent
    return value


def _stale_error(name: str, scope: Any, stale: set[str]) -> NotImplementedError:
    return NotImplementedError(
        f"array {name!r} is allocated at {scope.label!r} and its size symbols {sorted(stale)} are assigned "
        "afterwards: it would get a stale size"
    )


def _assigns(item: Any) -> set[str]:
    """The symbols a block or an interstate edge itself assigns."""
    if isinstance(item, LoopRegion):
        return {item.loop_variable}
    if isinstance(item, ControlFlowBlock):  # EXIT, CYCLE and RETURN are blocks too
        return set()
    return set(item.data.assignments)


def _changed_while_alive(alive: Iterable[Any], sizes: set[str]) -> set[str]:
    """The symbols of ``sizes`` that the first of the ``alive`` blocks and edges to do so assigns."""
    return next((stale for item in alive if (stale := _assigns(item) & sizes)), set())


def _stale_sizes(sdfg: SDFG) -> Iterator[tuple[SDFG, str, Any, set[str]]]:
    """``(owner, array, scope, symbols)`` of each array DaCe allocates at ``scope`` while ``symbols``, which size it,
    are assigned before its last access."""
    codegen = DaCeCodeGenerator(sdfg)
    codegen.determine_allocation_lifetime(sdfg)
    first: dict[tuple[SDFG, str], Any] = {}
    last: dict[tuple[SDFG, str], Any] = {}
    for scope, entries in codegen.to_allocate.items():
        for sd, _, node, _, allocate, deallocate in entries:
            if node is None:
                continue
            desc = node.desc(sd)
            if not isinstance(desc, data.Array) or isinstance(desc, data.View) or not _size_symbols(desc):
                continue
            if allocate:
                first[sd, node.data] = scope
            if deallocate:
                last[sd, node.data] = scope
    whole = {
        sd: [*sd.all_control_flow_blocks(), *sd.all_interstate_edges()] for sd in dict.fromkeys(sd for sd, _ in first)
    }
    changing = {sd: set().union(*map(_assigns, items)) for sd, items in whole.items()}
    for (sd, name), scope in first.items():
        sizes = _size_symbols(sd.arrays[name])
        if not sizes & changing[sd]:
            continue
        if isinstance(scope, SDFG):
            alive: Iterable[Any] = whole[sd]
        elif isinstance(scope, ControlFlowBlock):
            alive = _alive(scope, last[sd, name])
        else:
            continue  # a map scope: no symbol is assigned inside it
        if stale := _changed_while_alive(alive, sizes):
            yield sd, name, scope, stale


class _Reaching:
    """Which assignments of ``sizes`` reach each access of the array ``name``, over the nested control flow of ``sd``."""

    def __init__(self, sd: SDFG, name: str, sizes: set[str]) -> None:
        self.name, self.sizes = name, sizes
        self.at: dict[Any, set[Any]] = {}
        self.entry: dict[Any, set[Any]] = {}  # what reaches the start of each block
        self.unsupported = False  # a condition reads the array: no state holds that access
        self._region(sd, set())

    def _note(self, access: Any, reaching: set[Any]) -> None:
        self.at.setdefault(access, set()).update(reaching)

    def _region(self, region: Any, incoming: set[Any]) -> set[Any]:
        entering: dict[Any, set[Any]] = {region.start_block: set(incoming)}
        work, leaving = [region.start_block], set(incoming) if not region.nodes() else set()
        while work:
            block = work.pop()
            self.entry.setdefault(block, set()).update(entering[block])
            after = self._block(block, entering[block])
            out_edges = region.out_edges(block)
            if not out_edges:
                leaving |= after
            for edge in out_edges:
                if self.name in edge.data.free_symbols:
                    self._note(edge, after)
                assigned = edge.data.assignments.keys() & self.sizes
                passed = {(symbol, site) for symbol, site in after if symbol not in assigned}
                if edge.src.label not in _ENTRY_STATES:  # their 0 stands for: not allocated
                    passed |= {(symbol, edge) for symbol in assigned}
                known = entering.get(edge.dst)
                if known is None or not passed <= known:
                    entering[edge.dst] = passed | (known or set())
                    work.append(edge.dst)
        return leaving

    def _block(self, block: Any, incoming: set[Any]) -> set[Any]:
        if isinstance(block, SDFGState):
            if any(node.data == self.name for node in block.data_nodes()):
                self._note(block, incoming)
            return incoming
        if not isinstance(block, AbstractControlFlowRegion):
            return incoming
        if self.name in block.used_symbols(all_symbols=True, with_contents=False):
            self.unsupported = True
        if isinstance(block, ConditionalBlock):
            arms = [self._region(arm, incoming) for _, arm in block.branches]
            skipped = set() if any(condition is None for condition, _ in block.branches) else incoming
            return set(skipped).union(*arms)
        if not isinstance(block, LoopRegion):
            return self._region(block, incoming)
        around = set(incoming)
        while not (body := self._region(block, around)) <= around:
            around |= body
        return around

    def one_size(self, block: Any, accesses: list[Any]) -> bool:
        """Whether the size at ``block`` is the size at each of ``accesses``: the same assignments reach them all."""
        return all(self.at[access] == self.entry.get(block) for access in accesses)

    def later_sites(self, block: Any, accesses: list[Any]) -> set[Any] | None:
        """The ``(symbol, edge)`` assignments that change the size between ``block`` and ``accesses``, or ``None`` when
        one of them may also run before ``block``: the size there cannot be told apart from the changed one."""
        entry, later = self.entry.get(block, set()), set()
        for access in accesses:
            for symbol in self.sizes:
                at = {site for site in self.at[access] if site[0] == symbol}
                before = {site for site in entry if site[0] == symbol}
                if before - at and before & at:
                    return None
                later |= at - before
        return later

    def groups(self) -> list[list[Any]]:
        """The accesses, those that share a reaching assignment together: no value passes between two groups, as an
        ``ALLOCATE`` lies in between."""
        groups: list[tuple[set[Any], list[Any]]] = []
        for access, reaching in self.at.items():
            joined = [group for group in groups if group[0] & reaching]
            groups = [group for group in groups if not group[0] & reaching]
            groups.append((reaching.union(*(g[0] for g in joined)), [access, *(a for g in joined for a in g[1])]))
        return [accesses for _, accesses in groups]


def _own_extents(sd: SDFG, name: str) -> set[str]:
    """The extent symbols ``<name>_d<i>``, which only an ``ALLOCATE`` of ``name`` assigns."""
    return {f"{name}_d{dim}" for dim in range(len(sd.arrays[name].shape))}


def _dace_reallocates(
    name: str, desc: data.Data, states: list[SDFGState], dominators: dict[Any, Any] | None = None
) -> bool:
    """Whether DaCe allocates ``desc`` where its size is assigned, or again where it changes.

    :param dominators: DaCe's cache of dominator trees, valid while the graph does not change.
    """
    first, last = paired_allocation_blocks(states, dominators)
    accesses = set(states)
    try:
        late_allocation_block(allocation_block(cast(SDFGState, first), desc, accesses), last, name, desc, accesses)
    except NotImplementedError:  # its way to say that it cannot
        return False
    return True


def _stop_where_size_differs(sd: SDFG, name: str, frozen: dict[str, str], later: set[Any]) -> None:
    """Stop the program after an assignment in ``later`` that gives ``name`` another size than it was allocated with:
    DaCe cannot move or repeat the allocation, and going on would write past its end."""
    message = (
        f"dace-fortran: ALLOCATE of \\'{name}\\' gives another size than the array has, which is unsupported here; "
        "aborting instead of overflowing it"
    )
    for symbol, edge in sorted(later, key=lambda site: (site[0], site[1].src.label)):
        region = edge.src.parent_graph
        current = next(e for e in region.edges() if e.data is edge.data)  # an earlier guard may sit on this edge
        guard = region.add_state(f"{name}_{symbol}_check")
        region.remove_edge(current)
        region.add_edge(current.src, guard, current.data)
        region.add_edge(guard, current.dst, InterstateEdge())
        size = frozen[symbol]
        # Negative: not allocated yet. fflush: abort() does not flush stdio.
        code = f"if {size} >= 0:\n    if {symbol} != {size}:\n        printf('{message}\\n')\n        fflush(0)\n        abort()\n"
        guard.add_tasklet(f"check_{name}_{symbol}", {}, {}, code).side_effects = True
    unset = dict.fromkeys(frozen.values(), "-1")
    sd.add_state_before(sd.start_block, f"{name}_unsized", is_start_block=True, assignments=unset)


def _size_per_group(sd: SDFG, reaching: _Reaching, groups: list[list[Any]], *, stale: bool) -> bool:
    """Make each group of accesses an array of its own, sized by symbols that copy the sizes right before the block
    DaCe allocates it at.

    An ``ALLOCATE`` that changes the size after that block (QE's ``qgm``: allocated under one ``IF (okvan)``, used under
    the next) stops the program where the size differs.  Any other array whose size changes while it is in use keeps the
    changing symbols, for :func:`check_array_placement` to refuse.

    :param stale: the size is stale as DaCe allocates the array, whatever :func:`_dace_reallocates` says.
    :returns: whether every group has a size of its own.
    """
    name = reaching.name
    desc = sd.arrays[name]
    # Before any change: ``reaching`` knows only the blocks of the graph it walked.
    plans: list[tuple[Any, set[Any]] | None] = []
    for accesses in groups:
        states = [access if isinstance(access, SDFGState) else access.src for access in accesses]
        plan = None
        if all(isinstance(state, SDFGState) for state in states):
            block, _ = paired_allocation_blocks(states)
            if reaching.one_size(block, accesses):
                plan = (block, set())
            elif reaching.sizes <= _own_extents(sd, name) and (stale or not _dace_reallocates(name, desc, states)):
                later = reaching.later_sites(block, accesses)
                plan = None if later is None else (block, later)
        plans.append(plan)
    for number, (accesses, plan) in enumerate(zip(groups, plans, strict=True)):
        array = name
        if number:
            array = sd.add_datadesc(name, copy.deepcopy(desc), find_new_name=True)
            for access in accesses:
                (access if isinstance(access, SDFGState) else access.data).replace_dict({name: array})
        if plan is None:
            continue
        block, later = plan
        frozen = {}
        for symbol in sorted(_size_symbols(desc)):
            frozen[symbol] = sd.add_symbol(f"{array}_{symbol}_size", sd.symbols[symbol], find_new_name=True)
        sized = copy.deepcopy(desc)
        replace_properties_dict(sized, frozen)
        sd.arrays[array] = sized
        block.parent_graph.add_state_before(
            block,
            f"{array}_size",
            is_start_block=block is block.parent_graph.start_block,
            assignments={new: old for old, new in frozen.items()},
        )
        if later:
            _stop_where_size_differs(sd, array, frozen, later)
        states = [access if isinstance(access, SDFGState) else access.src for access in accesses]
        first, last = paired_allocation_blocks(states)
        if changed := _changed_while_alive(_alive(first, last), set(frozen.values())):
            raise _stale_error(array, first, changed)
    return None not in plans


def _states_accessing(sd: SDFG) -> dict[str, list[SDFGState]]:
    """The states that access each array, or that an interstate edge reading it leaves."""
    states: dict[str, dict[SDFGState, None]] = {}
    for state in sd.states():
        for node in state.data_nodes():
            states.setdefault(node.data, {})[state] = None
    for edge in sd.all_interstate_edges():
        for name in edge.data.free_symbols & sd.arrays.keys():
            if isinstance(edge.src, SDFGState):
                states.setdefault(name, {})[edge.src] = None
    return {name: list(accessing) for name, accessing in states.items()}


def _settle_allocates(sdfg: SDFG) -> bool:
    """Settle each ``ALLOCATABLE`` array DaCe cannot allocate as it is: one array per ``ALLOCATE`` site whose accesses
    no other site reaches (QE's ``qgm``: 20 inlined copies of its ``ALLOCATE``), each with a size of its own.

    :returns: whether ``sdfg`` changed."""
    changed = False
    for sd in list(sdfg.all_sdfgs_recursive()):
        assigned = {
            symbol
            for edge in sd.all_interstate_edges()
            if edge.src.label not in _ENTRY_STATES
            for symbol in edge.data.assignments
        }
        accessing: dict[str, list[SDFGState]] | None = None
        dominators: dict[Any, Any] = {}
        for name, desc in list(sd.arrays.items()):
            if not desc.transient or not isinstance(desc, data.Array) or isinstance(desc, data.View):
                continue
            sizes = _size_symbols(desc)
            if not sizes & assigned or not sizes <= _own_extents(sd, name):
                continue
            if accessing is None:
                accessing = _states_accessing(sd)  # settling another array adds states, but no access of this one
            states = accessing.get(name)
            if not states or _dace_reallocates(name, desc, states, dominators):
                continue
            reaching = _Reaching(sd, name, sizes)
            if not reaching.unsupported:
                _size_per_group(sd, reaching, reaching.groups(), stale=False)
                dominators = {}
                changed = True
    return changed


def size_arrays_where_allocated(sdfg: SDFG) -> bool:
    """Give each array the size it has where its accesses begin.

    An ``ALLOCATABLE`` array is settled first (:func:`_settle_allocates`).  An array with a stale size
    (:func:`_stale_sizes`), as DaCe allocates it at the very start when its size symbol is also an argument, gets a
    copy of the size from right before its first access.

    :returns: whether ``sdfg`` changed.
    :raises NotImplementedError: an array would still be allocated from a stale size.
    """
    settled = _settle_allocates(sdfg)
    found = list(_stale_sizes(sdfg))
    for sd, name, scope, stale in found:
        reaching = _Reaching(sd, name, _size_symbols(sd.arrays[name]))
        own = reaching.sizes <= _own_extents(sd, name)
        groups = reaching.groups() if own else [list(reaching.at)]
        usable = sd.arrays[name].transient and reaching.at and not reaching.unsupported
        if not usable or not _size_per_group(sd, reaching, groups, stale=True):
            raise _stale_error(name, scope, stale)
    return settled or bool(found)


def check_array_placement(sdfg: SDFG) -> None:
    """Refuse an array whose size is assigned while it is allocated, as DaCe's code generator places it.

    shortcut: a known conservative refusal is a size that only shrinks while the array is allocated (``a(n)`` with
    ``n = m - k`` in an unrolled loop), which would run correctly in the larger first buffer; compare the sizes when a
    program needs it.

    :raises NotImplementedError: such an array would be allocated from a stale size.
    """
    for _, name, scope, stale in _stale_sizes(sdfg):
        raise _stale_error(name, scope, stale)
