# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep every transient array allocated after the sizes it is allocated from are computed.

Plain DaCe allocates a scope-lifetime array once, at a block that covers all of its accesses, and reads the size
symbols there.  An access outside the region that computes a size moves the allocation before the computation.
"""

from __future__ import annotations

import ast
import copy
from collections.abc import Iterator
from typing import Any, NamedTuple, cast

import networkx as nx
from dace import InterstateEdge, data, dtypes, symbolic
from dace.codegen.targets.framecode import DaCeCodeGenerator, paired_allocation_blocks
from dace.libraries.comm.nodes.wait import Wait, Waitall
from dace.sdfg import SDFG, nodes
from dace.sdfg.replace import replace_properties_dict
from dace.sdfg.state import AbstractControlFlowRegion, ConditionalBlock, ControlFlowBlock, LoopRegion, SDFGState

#: States whose outgoing edge gives 0 to what the program has not assigned or allocated yet.
_ENTRY_STATES = ("allocated_extents_at_entry", "define_local_symbols")


class MpiPost(NamedTuple):
    """A nonblocking transfer: the container MPI owns and the 0-based element of ``request`` that completes it."""

    buffer: str
    request: str
    slot: str
    number: int = 0  # tells apart two posts of one buffer on one request


class MpiWait(NamedTuple):
    """A wait on ``request[first : first + length]``, with the transfers posted before it."""

    request: str
    first: str
    length: str
    waitall: bool
    earlier: tuple[MpiPost, ...]


def _handle_copies(sdfg: SDFG) -> dict[str, set[tuple[str, str]]]:
    """Request container -> the ``(container, element)`` pairs its handle is copied to by ``b[i] = a``, as ICON's
    ``p_isend`` files the request of a call in ``p_request``."""
    copies: dict[str, set[tuple[str, str]]] = {}
    for sd in sdfg.all_sdfgs_recursive():
        for state in sd.states():
            for edge in state.edges():
                if isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode) and edge.data.data:
                    written = cast(Any, edge.data.get_dst_subset(cast(Any, edge), state) or edge.data.subset)
                    copies.setdefault(cast(str, edge.src.data), set()).add(
                        (cast(str, edge.dst.data), str(written.min_element()[0]))
                    )
            for tasklet in [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]:
                writes = state.out_edges(tasklet)
                if len(writes) != 1 or not isinstance(writes[0].dst, nodes.AccessNode):
                    continue
                if not isinstance(tasklet.code.code, list) or len(tasklet.code.code) != 1:
                    continue
                statement = tasklet.code.code[0]
                value = statement.value if isinstance(statement, ast.Assign) else None
                while isinstance(value, ast.Call) and len(value.args) == 1:  # a cast: ``dace.int32(x)``
                    value = value.args[0]
                for read in state.in_edges(tasklet):
                    if (
                        isinstance(read.src, nodes.AccessNode)
                        and isinstance(value, ast.Name)
                        and value.id == read.dst_conn
                    ):
                        element = str(cast(Any, writes[0].data.subset).min_element()[0])
                        copies.setdefault(cast(str, read.src.data), set()).add((cast(str, writes[0].dst.data), element))
    return copies


def completes(post: MpiPost, wait: MpiWait, copies: dict[str, set[tuple[str, str]]] | None = None) -> bool:
    """Whether ``wait`` is known to complete ``post``, directly or through a copy of its request handle.

    shortcut: a ``Waitall`` with a count known only at run time counts for every slot of its request array, as in
    the pack/post/waitall exchange; prove the range when a program waits on part of it.
    """
    if post not in wait.earlier:
        return False
    low, length = (cast(Any, symbolic.pystr_to_symbolic(x)) for x in (wait.first, wait.length))
    handles, pending = set(), [(post.request, post.slot)]
    while pending:
        handle = pending.pop()
        if handle in handles:
            continue
        handles.add(handle)
        pending.extend((copies or {}).get(handle[0], ()))
    for request, element in handles:
        if request != wait.request:
            continue
        slot = cast(Any, symbolic.pystr_to_symbolic(element))
        if length - 1 == 0 and symbolic.simplify(slot - low) == 0:
            return True
        if slot.is_Integer and low.is_Integer and length.is_Integer:
            if low <= slot < low + length:
                return True
        elif wait.waitall and not length.is_Integer:
            return True
    return False


def _size_symbols(desc: data.Data) -> set[str]:
    return {str(s) for s in desc.free_symbols}


def _chain(block: Any) -> list[Any]:
    """``block`` and the regions around it, innermost first, ending at its SDFG."""
    chain = [block]
    while not isinstance(chain[-1], SDFG):
        chain.append(chain[-1].parent_graph)
    return chain


def _sizing_region(sd: SDFG, sizes: set[str]) -> Any:
    """The innermost branch arm, loop or SDFG holding every assignment of ``sizes``, or ``None`` if none is assigned."""
    chains = [
        _chain(region)
        for region in [sd, *sd.all_control_flow_regions()]
        if not isinstance(region, ConditionalBlock)
        and any(edge.data.assignments.keys() & sizes for edge in region.edges())
    ]
    if not chains:
        return None
    return next(
        r
        for r in chains[0]
        if (isinstance(r, (SDFG, LoopRegion)) or isinstance(r.parent_graph, ConditionalBlock))
        and all(r in chain for chain in chains)
    )


def drop_holds_outside_sizing(sdfg: SDFG, posts: list[MpiPost], waits: dict[Any, MpiWait]) -> None:
    """A wait holds the buffers posted before it.  A buffer whose size the program computes does not exist outside
    the region that computes it, so a wait there holds another exchange and drops it.

    :param posts: the nonblocking transfers of the program.
    :param waits: what each wait node waits on.
    :raises NotImplementedError: a buffer has a post no wait inside its region completes, so it may be freed while
        MPI owns it.
    """
    copies = _handle_copies(sdfg)
    for sd in sdfg.all_sdfgs_recursive():
        dropped: set[str] = set()
        done: set[MpiPost] = set()
        regions: dict[str, Any] = {}
        for state in sd.states():
            for wait in [n for n in state.nodes() if isinstance(n, (Wait, Waitall))]:
                for edge in list(state.in_edges(wait)):
                    if not edge.dst_conn.startswith("_in_buffer"):
                        continue
                    name = cast(str, edge.data.data)
                    if name not in regions:
                        regions[name] = _sizing_region(sd, _size_symbols(sd.arrays[name]))
                    if regions[name] is None or regions[name] in _chain(state):
                        if wait in waits:
                            done |= {post for post in posts if completes(post, waits[wait], copies)}
                        continue
                    dropped.add(name)
                    out = edge.dst_conn.replace("_in_", "_out_")
                    for held in (edge, *state.out_edges_by_connector(wait, out)):
                        state.remove_edge(held)
                        node = held.src if held.dst is wait else held.dst
                        if state.degree(node) == 0:
                            state.remove_node(node)
                    wait.remove_in_connector(edge.dst_conn)
                    wait.remove_out_connector(out)
        if open_buffers := sorted({post.buffer for post in posts if post.buffer in dropped and post not in done}):
            raise NotImplementedError(
                f"MPI buffers {open_buffers} are sized inside a branch or loop, but no MPI wait inside it is known to "
                "complete their requests"
            )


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
        sd.add_state_before(cast(SDFGState, sd.start_block), "extents", is_start_block=True, assignments=once)


def extent_at_call(sdfg: SDFG, extent: str) -> str:
    """The value the ``ALLOCATE`` of the program gives the extent symbol ``extent``, where every site gives it the same
    value of symbols of the call that still have their value of the call there; else ``extent`` itself."""
    edges = list(sdfg.all_interstate_edges())
    values = set(_allocate_values(edges, extent))
    if len(values) != 1:
        return extent
    value = values.pop()
    sites = [edge for edge in edges if str(edge.data.assignments.get(extent)) == value]
    names = {str(s) for s in cast(Any, symbolic.pystr_to_symbolic(value)).free_symbols}
    free = {str(s) for s in sdfg.free_symbols}
    if extent in free or not names <= free:
        return extent
    changes = [edge for edge in edges if names & edge.data.assignments.keys()]
    if any(change is site or _may_run_before(change, site) for change in changes for site in sites):
        return extent
    return value


def _stale_sizes(sdfg: SDFG) -> Iterator[tuple[SDFG, str, Any, set[str]]]:
    """``(owner, array, scope, symbols)`` of each array DaCe allocates at ``scope`` while ``symbols``, which size it,
    are assigned before its last access."""
    codegen = DaCeCodeGenerator(sdfg)
    codegen.determine_allocation_lifetime(sdfg)
    first: dict[tuple[SDFG, str], Any] = {}
    last: dict[tuple[SDFG, str], Any] = {}
    for scope, entries in codegen.to_allocate.items():
        for sd, _, node, _, allocate, deallocate in entries:
            assert node is not None  # DaCe records the node it allocates
            desc = node.desc(sd)
            if not isinstance(desc, data.Array) or isinstance(desc, data.View) or not _size_symbols(desc):
                continue
            if desc.lifetime != dtypes.AllocationLifetime.Scope:
                continue
            if allocate:
                first[sd, node.data] = scope
            if deallocate:
                last[sd, node.data] = scope
    for (sd, name), scope in first.items():
        sizes = _size_symbols(sd.arrays[name])
        if isinstance(scope, SDFG):
            alive: Iterator[Any] = iter([*sd.all_control_flow_blocks(), *sd.all_interstate_edges()])
        elif isinstance(scope, ControlFlowBlock):
            alive = _alive(scope, last[sd, name])
        else:
            continue  # a map scope: no symbol is assigned inside it
        for item in alive:
            if isinstance(item, LoopRegion):
                stale = {item.loop_variable} & sizes
            elif isinstance(item, ControlFlowBlock):  # EXIT, CYCLE and RETURN are blocks too
                continue
            else:
                stale = item.data.assignments.keys() & sizes
            if stale:
                yield sd, name, scope, stale
                break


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
    sd.add_state_before(cast(SDFGState, sd.start_block), f"{name}_unsized", is_start_block=True, assignments=unset)


def _size_per_group(sd: SDFG, reaching: _Reaching, groups: list[list[Any]]) -> None:
    """Make each group of accesses an array of its own, sized by symbols that copy the sizes right before the block
    DaCe allocates it at.

    An ``ALLOCATE`` that changes the size after that block (QE's ``qgm``: allocated under one ``IF (okvan)``, used under
    the next) stops the program where the size differs.  Any other array whose size changes while it is in use keeps the
    changing symbols, for :func:`check_array_placement` to refuse.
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
            elif reaching.sizes <= _own_extents(sd, name):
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
            cast(SDFGState, block),
            f"{array}_size",
            is_start_block=block is block.parent_graph.start_block,
            assignments={new: old for old, new in frozen.items()},
        )
        if later:
            _stop_where_size_differs(sd, array, frozen, later)


def size_arrays_where_allocated(sdfg: SDFG) -> bool:
    """Give each array with a stale size (:func:`_stale_sizes`) the size it has where its accesses begin.

    Plain DaCe allocates an array once, and at the very start when its size symbol is also an argument.  An
    ``ALLOCATABLE`` with several ``ALLOCATE`` sites becomes one array per site whose accesses no other site reaches.
    What stays stale is for :func:`check_array_placement` to refuse.

    :returns: whether any array had a stale size. If none had, that check has nothing to find.
    """
    found = list(_stale_sizes(sdfg))
    for sd, name, _, stale in found:
        if not sd.arrays[name].transient:
            continue
        reaching = _Reaching(sd, name, _size_symbols(sd.arrays[name]))
        if reaching.at and not reaching.unsupported:
            own = stale <= _own_extents(sd, name)
            _size_per_group(sd, reaching, reaching.groups() if own else [list(reaching.at)])
    return bool(found)


def check_array_placement(sdfg: SDFG) -> None:
    """Refuse an array whose size is assigned while it is allocated, as DaCe's code generator places it.

    shortcut: a known conservative refusal is a size that only shrinks while the array is allocated (``a(n)`` with
    ``n = m - k`` in an unrolled loop), which would run correctly in the larger first buffer; compare the sizes when a
    program needs it.

    :raises NotImplementedError: such an array would be allocated from a stale size.
    """
    for _, name, scope, stale in _stale_sizes(sdfg):
        raise NotImplementedError(
            f"array {name!r} is allocated at {scope.label!r} and its size symbols {sorted(stale)} are assigned "
            "afterwards: it would get a stale size"
        )
