# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tasklet emission: ``emit_tasklet`` (one connector and memlet per array-read occurrence, else repeated reads collapse
and miscompute), ``emit_scalar_assign`` for plain scalar assigns, and ``assign_reads_array`` to pick between them.
"""

from __future__ import annotations

import re
from collections.abc import Container, Sequence
from typing import TYPE_CHECKING

from dace import Memlet

from dace_fortran.builder.access import (
    acc,
    build_memlet_index,
    get_access,
    indirect_host,
    rename_iters,
    resolve_object_member,
    resolve_object_member_expr,
    resolve_section_alias,
    view_link_spec,
)
from dace_fortran.builder.records import AccessLike, NodeLike
from dace_fortran.dace_types import MapRanges, connectors

if TYPE_CHECKING:
    from dace.sdfg.nodes import AccessNode, Tasklet
    from dace.sdfg.state import SDFGState

    from dace_fortran.builder import SDFGBuilder

# The lookbehind skips the ``j`` of a complex literal ``1j`` while still matching a scalar named ``j``.
_IDENT_RE = re.compile(r"(?<![0-9.])[a-zA-Z_]\w*")


def _ident_tokens(expr: str) -> set:
    """Identifier tokens in ``expr``, excluding complex-literal imaginary
    units (see ``_IDENT_RE``)."""
    return set(_IDENT_RE.findall(expr))


def _is_len1_scalar_view(builder: SDFGBuilder, nm: str) -> bool:
    """True when ``nm`` is a length-1 ``view_alias`` (a scalar POINTER rebind
    ``tmp => x`` lowered as a length-1-array View).  Reads/writes like a scalar,
    so emit paths wire it as ``_in_<nm>``/``<nm>[0]``, not an indexed occurrence."""
    a = builder.arrays.get(nm)
    return a is not None and a.role == "view_alias" and list(a.shape_symbols) == ["1"]


def ensure_view_writeback_link(builder: SDFGBuilder, state: SDFGState, write_node: AccessNode, target: str) -> None:
    """Link a fresh write node of a view alias back to its source, or ``get_view_edge`` fails validation. The source
    node is fresh (the cached one would form a cycle), and ``target`` leaves the state cache so later reads mint a new
    node.
    """
    spec = view_link_spec(builder, state, target)
    if spec is None:
        return
    src, src_subset, view_subset = spec
    src_node = state.add_access(src)
    cache = builder.access_caches.get(state)
    if cache is not None:
        cache[src] = src_node
        cache.pop(target, None)
    state.add_edge(write_node, None, src_node, None, Memlet(data=src, subset=src_subset, other_subset=view_subset))


def ensure_view_read_link(builder: SDFGBuilder, state: SDFGState, read_node: AccessNode, target: str) -> None:
    """Link source to a given read node of View ``target``, from a fresh source node: a library node reading and writing
    the view (in-place FFT) would otherwise self-cycle.
    """
    spec = view_link_spec(builder, state, target)
    if spec is None:
        return
    src, src_subset, view_subset = spec
    src_node = state.add_access(src)
    state.add_edge(src_node, None, read_node, "views", Memlet(data=src, subset=src_subset, other_subset=view_subset))


def assign_reads_array(assign_node: NodeLike, arrays: Container[str]) -> bool:
    """True iff any ``accesses`` entry on ``assign_node`` reads an array.
    Promotes a nominally-scalar assign (``s = d(i) + 1``) onto the
    per-occurrence-connector tasklet path so the read gets a real memlet."""
    return any(ac.is_read and ac.array_name in arrays for ac in assign_node.accesses)


def _rewrite_read_connectors(
    code: str, sorted_tokens: Sequence[str], scalar_reads: Container[str], array_occ: dict[str, int]
) -> str:
    """Replace each read in a tasklet RHS with its per-occurrence connector, consuming the ``[...]`` of array reads.
    ``sorted_tokens`` must be longest first, and brackets are matched by hand since ``re`` cannot balance them.
    """
    for nm in sorted_tokens:
        if nm in scalar_reads:
            code = re.sub(rf"\b{re.escape(nm)}\b", f"_in_{nm}", code)
            continue
        new_chunks = []
        cursor = 0
        pat = re.compile(rf"\b{re.escape(nm)}\b")
        for m in pat.finditer(code):
            start = m.start()
            end = m.end()
            # If the very next char is '[', consume the balanced [...].
            if end < len(code) and code[end] == "[":
                depth = 1
                j = end + 1
                while j < len(code) and depth > 0:
                    ch = code[j]
                    if ch in "([{":
                        depth += 1
                    elif ch in ")]}":
                        depth -= 1
                        if depth == 0:
                            break
                    j += 1
                if depth == 0:
                    end = j + 1
            new_chunks.append(code[cursor:start])
            n = array_occ[nm]
            array_occ[nm] += 1
            new_chunks.append(f"_in_{nm}_{n}")
            cursor = end
        new_chunks.append(code[cursor:])
        code = "".join(new_chunks)
    return code


def _split_reads(builder: SDFGBuilder, r_arr: set[str], r_scl: set[str]) -> None:
    """Settle in place which read names are arrays and which are scalars."""
    # An inlined callee's scalar dummy can share its short name with an outer array: the array wins, else a
    # ``<name>[0]`` memlet fails validation against the 2D shape.
    r_scl -= r_arr
    # A length-1 view (scalar POINTER rebind) reads like a scalar, else it renders as an unwired ``_in_<nm>_0``.
    len1_views = {nm for nm in r_arr if _is_len1_scalar_view(builder, nm)}
    r_arr -= len1_views
    r_scl |= len1_views


def _reads_by_name(accesses: Sequence[AccessLike], r_arr: set[str]) -> dict[str, list[AccessLike]]:
    """The read accesses of each array in ``r_arr``, one per textual occurrence (never deduplicated: that misaligns
    them with the expression, e.g. under MIN/MAX cmp+select)."""
    reads: dict[str, list[AccessLike]] = {}
    for ac in accesses:
        if ac.is_read and ac.array_name in r_arr:
            reads.setdefault(ac.array_name, []).append(ac)
    return reads


def _wire_array_reads(
    builder: SDFGBuilder,
    state: SDFGState,
    tasklet: Tasklet,
    reads_by_name: dict[str, list[AccessLike]],
    iter_map: dict[str, str],
    indirect_syms: dict[str, str],
) -> None:
    """One edge per occurrence, into connector ``_in_<name>_<N>``."""
    for nm in sorted(reads_by_name):
        r = acc(builder, state, nm)
        for i, ac in enumerate(reads_by_name[nm]):
            # A section-alias dummy routes through its source array with the indices spliced.
            eff_nm, eff_ac = resolve_section_alias(builder, nm, ac)
            ix = build_memlet_index(builder, eff_nm, eff_ac, iter_map, indirect_syms)
            state.add_edge(r, None, tasklet, f"_in_{nm}_{i}", Memlet(f"{eff_nm}[{ix}]"))


def emit_tasklet(
    builder: SDFGBuilder,
    state: SDFGState,
    assign_node: NodeLike,
    idx: int,
    iter_map: dict[str, str],
    indirect_syms: dict[str, str] | None = None,
) -> None:
    """One Tasklet per array assignment.  Each RHS occurrence of an array
    (e.g. ``e_bln(jc,1)*z + e_bln(jc,2)*z``) gets its own input connector/memlet;
    collapsing them onto one connector would silently compute a wrong result."""
    indirect_syms = indirect_syms or {}
    accesses = assign_node.accesses

    tokens = _ident_tokens(assign_node.expr)
    r_arr = tokens & set(builder.arrays)
    r_scl = tokens & set(builder.scalars)
    # Whole-object rebind members have no descriptor: classify by the resolved one, else they leak as free symbols.
    for tok in tokens - r_arr - r_scl:
        real = resolve_object_member(builder, tok)
        if real in builder.arrays:
            r_arr.add(tok)
        elif real in builder.scalars:
            r_scl.add(tok)
    _split_reads(builder, r_arr, r_scl)
    target = assign_node.target

    # Index arrays (e.g. edge_idx) move onto the interstate edge as symbols, not connectors, unless this
    # statement also reads the array as a value.
    r_arr -= {indirect_host(expr) for expr in indirect_syms} - {ac.array_name for ac in accesses if ac.is_read}

    reads_by_name = _reads_by_name(accesses, r_arr)

    # Connector substitution: scalars -> ``_in_<name>``, Nth array occurrence
    # -> ``_in_<name>_<N>`` (see ``_rewrite_read_connectors``).
    occ = dict.fromkeys(r_arr, 0)
    sorted_tokens = sorted(r_arr | r_scl, key=len, reverse=True)

    # Connector dicts, not sets: ``add_tasklet`` turns a set into a dict anyway, and doing it here
    # keeps the connector order the one this code built rather than a hash order.
    in_c = connectors(
        [
            *(f"_in_{sc}" for sc in sorted(r_scl)),
            *(f"_in_{nm}_{i}" for nm, acs in reads_by_name.items() for i in range(len(acs))),
        ]
    )
    out_c = connectors([f"_out_{target}"])

    # Rename iterators before rewriting connectors, else the tasklet reads the SDFG symbol ``i``, not the loop's
    # ``i_0``.
    expr = rename_iters(assign_node.expr, iter_map)
    # Phantom object-alias members may resolve to real SDFG symbols. Rewrite them before connector substitution.
    expr = resolve_object_member_expr(builder, expr)
    code = f"_out_{target} = {_rewrite_read_connectors(expr, sorted_tokens, r_scl, occ)}"
    # A bare ``?`` is an index the C++ AST builder could not trace. Raise here, not as an opaque ``SyntaxError``.
    if "?" in code:
        raise NotImplementedError(
            f"emit_tasklet: unresolved operand placeholder ``?`` in tasklet "
            f"body ``{code}`` (target={target!r}).  The C++ AST builder "
            "couldn't trace one of the operand chains -- check "
            "bridge/ast/assigns.cpp ``buildIndexExpr`` and "
            "expressions.cpp ``buildExpr`` for the fallback returning "
            "``?`` against this kernel's HLFIR."
        )
    t = state.add_tasklet(f"t_{idx}", in_c, out_c, code)

    _wire_array_reads(builder, state, t, reads_by_name, iter_map, indirect_syms)

    for sc in sorted(r_scl):
        r = acc(builder, state, sc)
        # The connector keeps the (cosmetic) alias token; the memlet + access
        # node bind the REAL descriptor when ``sc`` is an object-rebind member.
        eff_sc = resolve_object_member(builder, sc) or sc
        state.add_edge(r, None, t, f"_in_{sc}", Memlet(data=eff_sc, subset="0"))

    # The cached access node is the live sink. Use a new one if this tasklet also reads ``name`` (cycle) or an earlier
    # tasklet read the sink (the write could be scheduled first). Section aliases retarget to the source array.
    v_target = builder.arrays.get(target)
    eff_target = target
    if v_target is not None and v_target.role == "section_alias":
        eff_target = v_target.view_source
    else:
        # Whole-object rebind member write: retarget onto the real flattened
        # descriptor so the live update lands on real storage, not the alias.
        obj_real = resolve_object_member(builder, target)
        if obj_real is not None:
            eff_target = obj_real
    cache = builder.access_caches.get(state)
    is_self_update = (target in r_scl) or (target in reads_by_name) or (eff_target in reads_by_name)
    cached_has_readers = False
    if cache is not None and eff_target in cache:
        cached_has_readers = state.out_degree(cache[eff_target]) > 0
    # A write to a View must link view to source, else it never reaches the parent.
    v_eff = builder.arrays.get(eff_target)
    is_view_write = v_eff is not None and (v_eff.bounds_remap_view or v_eff.role == "view_alias")
    if is_view_write or is_self_update or cached_has_readers:
        w = _fresh_write_node(builder, state, eff_target)
    else:
        w = acc(builder, state, eff_target)

    if target in builder.scalars or eff_target in builder.scalars:
        # Scalar target: no buildable index, subset is always element 0.
        state.add_edge(t, f"_out_{target}", w, None, Memlet(data=eff_target, subset="0"))
    else:
        write_ac = get_access(accesses, target, is_read=False)
        assert write_ac is not None, f"no write access recorded for {target!r}"
        eff_nm, eff_ac = resolve_section_alias(builder, target, write_ac)
        ix = build_memlet_index(builder, eff_nm, eff_ac, iter_map, indirect_syms)
        state.add_edge(t, f"_out_{target}", w, None, Memlet(f"{eff_nm}[{ix}]"))


def add_whole_array_fill(
    state: SDFGState,
    name: str,
    shape: Sequence[object],
    value: str,
    *,
    label: str,
    output_node: AccessNode | None = None,
) -> None:
    """Write ``value`` (an expression reading no data) to every element of ``name``, of extents ``shape``.

    The full-range memlet is stated because ``propagate_memlet`` is O(SDFG) per fill (QE ``h_psi`` build time).
    """
    ranges: MapRanges = {f"__i{k}": f"0:{extent}" for k, extent in enumerate(shape)}
    _, _, map_exit = state.add_mapped_tasklet(
        name=label,
        map_ranges=ranges,
        inputs={},
        code=f"_out = {value}",
        outputs={"_out": Memlet(f"{name}[{', '.join(ranges)}]")},
        output_nodes={name: output_node} if output_node is not None else None,
        external_edges=True,
        propagate=False,
    )
    full_range = ", ".join(f"0:{extent}" for extent in shape)
    for edge in state.out_edges(map_exit):
        edge.data = Memlet(f"{name}[{full_range}]")


def _fresh_write_node(builder: SDFGBuilder, state: SDFGState, name: str) -> AccessNode:
    """A new write node of ``name`` that later reads in ``state`` pull from (linked back when ``name`` is a View)."""
    node = state.add_access(name)
    cache = builder.access_caches.get(state)
    if cache is not None:
        cache[name] = node
    ensure_view_writeback_link(builder, state, node, name)
    return node


def emit_scalar_assign(builder: SDFGBuilder, state: SDFGState, target: str, value: str) -> None:
    """Tasklet for ``target = value`` on a scalar target, one connector per SDFG scalar read. Two multi-dim arrays of
    equal shape (an uncollapsed pointer rebind) emit a whole-array copy memlet instead.
    """
    value = str(value)
    # Phantom object-alias members resolve to real SDFG symbols, so rewrite them before classifying reads.
    value = resolve_object_member_expr(builder, value)
    # A whole-object pointer rebind moves no data, and emitting it would access a descriptor-less node. Gate on
    # registered rebind targets so a truly missing descriptor still surfaces.
    if target in builder.object_alias_defs:
        return
    # A bare ``?`` is an operand the C++ AST builder could not trace. Raise here, not as an opaque ``SyntaxError``.
    if "?" in value:
        raise NotImplementedError(
            f"emit_scalar_assign: unresolved operand placeholder ``?`` in "
            f"``{target} = {value}`` -- the C++ AST builder couldn't trace "
            "one of the operand chains.  Check bridge/ast/assigns.cpp "
            "``buildIndexExpr`` and control_flow.cpp ``leafExpr`` for the "
            "fallback returning ``?`` against this kernel's HLFIR."
        )
    src_name = value.strip()
    tgt_var = builder.arrays.get(target)
    tgt_is_array = tgt_var is not None and tgt_var.rank > 0 and len(tgt_var.shape_symbols) == tgt_var.rank

    # A bounds-remap view rebind is already established by access.py, and a store would not validate.
    if tgt_var is not None and tgt_var.bounds_remap_view and tgt_var.bounds_remap_source == src_name:
        return

    # A section rebind lowered as view_alias is already linked by access.py, and a store makes the view ambiguous.
    if tgt_var is not None and tgt_var.role == "view_alias" and tgt_var.view_source == src_name:
        return

    if tgt_is_array:
        assert tgt_var is not None
        is_whole_array_copy = src_name in builder.arrays and re.fullmatch(r"[A-Za-z_]\w*", src_name) is not None
        if is_whole_array_copy:
            src_var = builder.arrays[src_name]
            if src_var.rank == tgt_var.rank and len(src_var.shape_symbols) == src_var.rank:
                # Plain whole-array copy (pointer-rebind RewritePointerAssigns didn't
                # collapse): AccessNode(src) -> AccessNode(tgt), full-shape subsets, no tasklet.
                read = acc(builder, state, src_name)
                write = _fresh_write_node(builder, state, target)
                subset = ",".join(f"0:{s}" for s in src_var.shape_symbols)
                state.add_edge(read, None, write, None, Memlet(f"{src_name}[{subset}]"))
                return

        # Fill of a multi-dim array from a RHS reading no data (``x = 0``, complex literals).
        _val_toks = _ident_tokens(src_name)
        _reads_data = bool(_val_toks & (set(builder.arrays) | set(builder.scalars) | set(builder.symbols)))
        if not _reads_data:
            dims = state.sdfg.arrays[target].shape
            w = _fresh_write_node(builder, state, target)
            add_whole_array_fill(state, target, dims, src_name, label=f"set_{target}", output_node=w)
            return

    tokens = _ident_tokens(value)

    # A length-1 view_alias lives in builder.arrays but must read as ``tmp[0]``. ``target`` itself is included: ``i = i
    # + 1`` needs a read edge.
    reads = [
        nm
        for nm in sorted(tokens, key=len, reverse=True)
        if nm in builder.scalars
        or _is_len1_scalar_view(builder, nm)
        or resolve_object_member(builder, nm) in builder.scalars
    ]

    code = value
    for nm in reads:
        code = re.sub(rf"\b{re.escape(nm)}\b", f"_in_{nm}", code)

    in_c = connectors(f"_in_{nm}" for nm in reads)
    out_c = connectors(["_out"])
    t = state.add_tasklet(f"set_{target}", in_c, out_c, f"_out = {code}")

    for nm in reads:
        r = acc(builder, state, nm)
        # ``acc`` redirected a rebind member to its real descriptor, so the memlet must name that one too.
        eff_nm = resolve_object_member(builder, nm) or nm
        state.add_edge(r, None, t, f"_in_{nm}", Memlet(data=eff_nm, subset="0"))

    # A self-update, or an earlier tasklet using the cached ``target`` node, needs a new write node to keep the state
    # acyclic and ordered.
    cache = builder.access_caches.get(state)
    cached_is_used = cache is not None and target in cache and state.degree(cache[target]) > 0
    fresh = (target in reads) or cached_is_used
    a = _fresh_write_node(builder, state, target) if fresh else acc(builder, state, target)
    state.add_edge(t, "_out", a, None, Memlet(data=target, subset="0"))


def emit_complex_component_assign(
    builder: SDFGBuilder,
    state: SDFGState,
    node: NodeLike,
    idx: int,
    iter_map: dict[str, str],
    indirect_syms: dict[str, str] | None = None,
) -> None:
    """``qg(c, i...) = <rhs>`` where ``qg`` is a ``REAL(2,N)`` component view of a COMPLEX element (QE ``qvan2``): read
    the complex value, set component ``c`` (1 real, else imaginary), write it back.
    """
    indirect_syms = indirect_syms or {}
    name = node.target  # the COMPLEX view

    # The qg write access carries the index list ``[component, elem...]``.
    accesses = node.accesses or []
    wac = next((a for a in accesses if a.array_name == node.target and not a.is_read), None)
    if wac is None:
        raise NotImplementedError(
            f"complex_component_alias '{node.target}': assign has no write access to map onto the complex source"
        )
    qg_exprs = list(wac.index_exprs)
    comp_expr = rename_iters(qg_exprs[0], iter_map)  # the leading (size-2) component dim of qg(2, ...)
    # The view's own 0-based coordinates: its descriptor and linking memlet already encode the source slab.
    elem_exprs = [rename_iters(e, iter_map) for e in qg_exprs[1:]]
    elem_sub = ", ".join(f"({e}) - offset_{name}_d{k}" for k, e in enumerate(elem_exprs))

    # rhs: replace bare ``qg`` reads with the CURRENT component ``_cur``.
    rhs = rename_iters(node.expr, iter_map)
    rhs = re.sub(rf"\b{re.escape(node.target)}\b", "_cur", rhs)

    # Collect the OTHER rhs reads (everything but ``qg``, now ``_cur``) and wire
    # like ``emit_tasklet``; the component selector scalar folds into the same set.
    tokens = _ident_tokens(rhs)
    r_arr = tokens & set(builder.arrays)
    r_scl = tokens & set(builder.scalars)
    _split_reads(builder, r_arr, r_scl)
    r_arr.discard(name)
    r_scl.discard(name)
    comp_is_scalar = comp_expr in builder.scalars
    if comp_is_scalar:
        r_scl.add(comp_expr)
    comp_ref = f"_in_{comp_expr}" if comp_is_scalar else comp_expr

    reads_by_name = _reads_by_name(accesses, r_arr)
    occ = dict.fromkeys(r_arr, 0)
    sorted_tokens = sorted(r_arr | r_scl, key=len, reverse=True)
    rhs_code = _rewrite_read_connectors(rhs, sorted_tokens, r_scl, occ)
    if "?" in rhs_code:
        raise NotImplementedError(
            f"emit_complex_component_assign: unresolved operand placeholder "
            f"``?`` in rhs ``{rhs_code}`` (target={name!r})."
        )

    in_conns = connectors(
        [
            "_in_z",
            *(f"_in_{sc}" for sc in sorted(r_scl)),
            *(f"_in_{nm}_{i}" for nm, acs in reads_by_name.items() for i in range(len(acs))),
        ]
    )
    # Use the ``.real()`` / ``.imag()`` methods: a bare ``im`` call would be rewritten as QE's variable ``im``.
    code = (
        f"_cur = ((_in_z).real() if ({comp_ref} == 1) else (_in_z).imag())\n"
        f"_new = {rhs_code}\n"
        f"_out_z = (_new + 1j*(_in_z).imag()) if ({comp_ref} == 1) else ((_in_z).real() + 1j*_new)"
    )
    t = state.add_tasklet(f"cc_{name}_{idx}", in_conns, connectors(["_out_z"]), code)

    rz = acc(builder, state, name)  # COMPLEX view read (installs src -> view link)
    state.add_edge(rz, None, t, "_in_z", Memlet(f"{name}[{elem_sub}]"))
    _wire_array_reads(builder, state, t, reads_by_name, iter_map, indirect_syms)
    for sc in sorted(r_scl):
        r = acc(builder, state, sc)
        state.add_edge(r, None, t, f"_in_{sc}", Memlet(data=sc, subset="0"))
    # Fresh write node so ``view_read -> tasklet -> view_write`` is a clean RMW
    # chain; ``ensure_view_writeback_link`` wires the view -> source direction.
    wz = state.add_access(name)
    state.add_edge(t, "_out_z", wz, None, Memlet(f"{name}[{elem_sub}]"))
    ensure_view_writeback_link(builder, state, wz, name)
