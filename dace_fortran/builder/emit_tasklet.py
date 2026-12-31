# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tasklet emission.  ``emit_tasklet``: per-occurrence connector/memlet per
array-read occurrence (else repeated reads of the same array collapse onto one
connector and silently miscompute).  ``emit_scalar_assign``: flat fast path for
plain scalar assigns (``i = i + 1``, ``c = 0.5``).  ``assign_reads_array``
is the predicate ``emit_assign`` uses to pick between them.
"""

from __future__ import annotations

import re
from collections.abc import Container, Mapping, Sequence
from typing import TYPE_CHECKING, cast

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
    write_node,
)
from dace_fortran.builder.records import AccessLike, NodeLike
from dace_fortran.dace_types import MapRanges, connectors

if TYPE_CHECKING:
    from dace.sdfg.nodes import AccessNode
    from dace.sdfg.state import SDFGState
    from dace.subsets import Subset

    from dace_fortran.builder import SDFGBuilder

# Excludes the imaginary-unit suffix of a complex literal (``1j`` in
# ``(0.0) + 1j*(0.0)``): negative lookbehind drops idents starting right after
# a digit/``.``, so a real scalar named ``j`` is still matched but ``1j``'s
# ``j`` isn't mistaken for it (else a spurious ``_in_j`` connector).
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


def ensure_view_read_link(builder: SDFGBuilder, state: SDFGState, read_node: AccessNode, target: str) -> None:
    """Link source to a given read node of View ``target``, and a source that is a view to its own, down to the
    container. Each source node is new: a library node reading and writing the view (in-place FFT) would otherwise
    self-cycle.
    """
    linked: set[str] = set()
    while target not in linked and (spec := view_link_spec(builder, state, target)) is not None:
        linked.add(target)
        src, src_subset, view_subset = spec
        src_node = state.add_access(src)
        memlet = Memlet(data=src, subset=src_subset, other_subset=view_subset)
        state.add_edge(src_node, None, read_node, "views", memlet)
        read_node, target = src_node, src


def assign_reads_array(assign_node: NodeLike, arrays: Container[str]) -> bool:
    """True iff any ``accesses`` entry on ``assign_node`` reads an array.
    Promotes a nominally-scalar assign (``s = d(i) + 1``) onto the
    per-occurrence-connector tasklet path so the read gets a real memlet."""
    return any(ac.is_read and ac.array_name in arrays for ac in assign_node.accesses)


def _rewrite_read_connectors(
    code: str, sorted_tokens: Sequence[str], scalar_reads: Container[str], array_occ: dict[str, int]
) -> str:
    """Replace each read reference in a tasklet RHS with its per-occurrence
    input connector: scalar ``<name>`` -> ``_in_<name>``; Nth array occurrence
    ``<name>[...]`` -> ``_in_<name>_<N>`` with its balanced ``[...]`` consumed
    (leftover subscript trips DaCe's dimension validator).  ``sorted_tokens``
    must be longest-first so a short name can't shadow a longer one; brackets
    are walked by hand since ``re`` can't balance them."""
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
    # Whole-object rebind member tokens (alias name, no descriptor) miss the
    # array/scalar classification above and would leak as free symbols;
    # classify by the resolved real descriptor's kind.  Connector name stays
    # the alias (cosmetic) -- memlet + access node redirect to the real name.
    for tok in tokens - r_arr - r_scl:
        real = resolve_object_member(builder, tok)
        if real in builder.arrays:
            r_arr.add(tok)
        elif real in builder.scalars:
            r_scl.add(tok)
    # Name can collide between arrays/scalars when an inlined-callee's scalar
    # dummy shares a short Fortran name with an outer array (e.g. graupel's
    # 2D ``qr`` arg vs an inlined helper's scalar ``qr`` dummy).  Prefer the
    # array classification -- a scalar ``_in_qr``/``qr[0]`` memlet would fail
    # validation against the 2D ``qr.shape``.
    r_scl -= r_arr
    # Length-1 view_alias (scalar POINTER rebind) lives in r_arr but reads like
    # a scalar -- move to r_scl for a single ``_in_tmp`` connector, else it
    # renders as an unwired ``_in_tmp_0`` array occurrence.
    _len1_views = {nm for nm in r_arr if _is_len1_scalar_view(builder, nm)}
    r_arr -= _len1_views
    r_scl |= _len1_views
    target = assign_node.target

    # Index arrays (e.g. edge_idx) move onto the interstate edge as symbols, not connectors, unless this
    # statement also reads the array as a value.
    r_arr -= {indirect_host(expr) for expr in indirect_syms} - {ac.array_name for ac in accesses if ac.is_read}

    # ONE connector + ONE memlet per textual occurrence (never deduplicated): deduplication misaligns the
    # occurrence-to-access mapping when the accesses list and the expression disagree on count (e.g. MIN/MAX
    # cmp+select).
    reads_by_name: dict[str, list[AccessLike]] = {}
    for ac in accesses:
        if ac.is_read and ac.array_name in r_arr:
            reads_by_name.setdefault(ac.array_name, []).append(ac)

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

    # iter_map rename MUST run before the connector rewrite: ``d(i) = i*2.0``
    # in ``do i = 50, 54`` renders RHS ``i * 2.0``, but the LoopRegion's iter is
    # uniquified to ``i_0`` while an SDFG-level ``i`` symbol may also exist.
    # Without the rename the tasklet reads that ``i`` (typically zero), not ``i_0``.
    expr = rename_iters(assign_node.expr, iter_map)
    # Phantom object-alias scalar members (e.g. ``p_pat_fn1_comm``) may resolve
    # to real SDFG symbols (``p_patch_comm_pat_e_comm``).  Rewrite those before
    # connector substitution so they become free symbol references rather than
    # unresolved free identifiers.
    expr = resolve_object_member_expr(builder, expr)
    code = f"_out_{target} = {_rewrite_read_connectors(expr, sorted_tokens, r_scl, occ)}"
    # Bare ``?`` means the C++ AST builder hit a buildIndexExpr/leafExpr
    # fallback it couldn't trace; raise here instead of letting it reach
    # DaCe's ast.parse as an opaque ``SyntaxError`` at ``<unknown>:1``.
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

    for nm in sorted(reads_by_name):
        r = acc(builder, state, nm)
        # One edge per occurrence (1:1 with connectors); section-alias dummies
        # route through the source array via view_dim_map-spliced indices.
        for i, ac in enumerate(reads_by_name[nm]):
            eff_nm, eff_ac = resolve_section_alias(builder, nm, ac)
            ix = build_memlet_index(builder, eff_nm, eff_ac, iter_map, indirect_syms)
            state.add_edge(r, None, t, f"_in_{nm}_{i}", Memlet(f"{eff_nm}[{ix}]"))

    for sc in sorted(r_scl):
        r = acc(builder, state, sc)
        # The connector keeps the (cosmetic) alias token; the memlet + access
        # node bind the REAL descriptor when ``sc`` is an object-rebind member.
        eff_sc = resolve_object_member(builder, sc) or sc
        state.add_edge(r, None, t, f"_in_{sc}", Memlet(data=eff_sc, subset="0"))

    # Section aliases and rebind members write their source's storage.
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

    if target in builder.scalars or eff_target in builder.scalars:
        # Scalar target: no buildable index, subset is always element 0.
        memlet = Memlet(data=eff_target, subset="0")
    else:
        write_ac = get_access(accesses, target, is_read=False)
        assert write_ac is not None, f"no write access recorded for {target!r}"
        eff_nm, eff_ac = resolve_section_alias(builder, target, write_ac)
        ix = build_memlet_index(builder, eff_nm, eff_ac, iter_map, indirect_syms)
        memlet = Memlet(f"{eff_nm}[{ix}]")
    state.add_edge(
        t, f"_out_{target}", write_node(builder, state, eff_target, cast("Subset", memlet.subset)), None, memlet
    )


def add_whole_array_fill(
    state: SDFGState,
    name: str,
    shape: Sequence[object],
    value: str,
    *,
    label: str,
    output_node: AccessNode | None = None,
    scalars: Mapping[str, AccessNode] | None = None,
) -> None:
    """Write ``value`` to every element of ``name``, of extents ``shape``. The only data ``value`` may read are the
    ``scalars``, each through the connector ``_in_<name>``.

    The map covers the whole array, so the outer memlet is the full range. Stating it beats
    ``propagate_memlet``, which resolves every symbol defined at the map -- O(SDFG) per fill, a third of a
    large build (QE ``h_psi``).
    """
    ranges: MapRanges = {f"__i{k}": f"0:{extent}" for k, extent in enumerate(shape)}
    _, map_entry, map_exit = state.add_mapped_tasklet(
        name=label,
        map_ranges=ranges,
        inputs={f"_in_{nm}": Memlet(f"{node.data}[0]") for nm, node in (scalars or {}).items()},
        code=f"_out = {value}",
        outputs={"_out": Memlet(f"{name}[{', '.join(ranges)}]")},
        input_nodes={node.data: node for node in (scalars or {}).values()},
        output_nodes={name: output_node} if output_node is not None else None,
        external_edges=True,
        propagate=False,
    )
    for edge in state.in_edges(map_entry):
        edge.data = Memlet(f"{edge.data.data}[0]")
    full_range = ", ".join(f"0:{extent}" for extent in shape)
    for edge in state.out_edges(map_exit):
        edge.data = Memlet(f"{name}[{full_range}]")


def emit_scalar_assign(builder: SDFGBuilder, state: SDFGState, target: str, value: str) -> None:
    """Tasklet for ``target = value`` on a scalar target.  Identifier tokens
    naming an SDFG scalar each get their own input connector (so ``i = i + 1``
    self-updates work).  Whole-array fast path: when target and value are BOTH
    multi-dim arrays of the same shape, it's a pointer-rebind
    ``RewritePointerAssigns`` didn't collapse (e.g. ICON's
    ``icidx => p_patch%edges%cell_idx``) -- emit a whole-array copy memlet
    instead of a scalar tasklet with the wrong subset."""
    value = str(value)
    # Phantom object-alias scalar members (``p_pat_fn1_comm``) resolve to real
    # SDFG symbols (``p_patch_comm_pat_e_comm``).  Rewrite them before the
    # scalar-read classification so the tasklet body references a registered
    # symbol rather than an unresolved free identifier.
    value = resolve_object_member_expr(builder, value)
    # Whole-OBJECT pointer rebind store (``params_oce => v_params``): a POINTER
    # association moves NO SDFG data -- member accesses resolve to the real
    # source via ``resolve_object_member`` on their own.  Emitting the store
    # would ``acc()`` a descriptor-less node that later crashes
    # ``prune_unused_arrays``.  Gate on REGISTERED rebind-store targets (not
    # merely-absent descriptor) so a genuinely-missing descriptor still surfaces.
    if target in builder.object_alias_defs:
        return
    # Bare ``?`` means the C++ AST builder couldn't trace an operand (designate
    # chain past ``kBuildIndexExprDepth``, missing indexStack entry, unresolved
    # memref).  Raise here instead of an opaque ``SyntaxError`` at ``<unknown>:1``.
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

    # Bounds-remap-view rebind (``p(1:M,1:K) => arr1d``): the View descriptor +
    # source->view linking edge (access.py) already establish the alias, so this
    # bare ``p = arr1d`` store is redundant.  Skip it -- else ``set_<target>``
    # writes a rank-1 subset against a multi-D View and the validator rejects it.
    if tgt_var is not None and tgt_var.bounds_remap_view and tgt_var.bounds_remap_source == src_name:
        return

    # Plain section rebind (``p => a(:, j)``) lowered as view_alias: the
    # source->view link (access.py) already establishes it, so this bare store
    # is NOT a data copy -- skip it, else DaCe reports "ambiguous view".
    if tgt_var is not None and tgt_var.role == "view_alias" and tgt_var.view_source == src_name:
        return

    # ``x = x`` moves nothing.
    if src_name == target:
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
                write = write_node(builder, state, target)
                subset = ",".join(f"0:{s}" for s in src_var.shape_symbols)
                state.add_edge(read, None, write, None, Memlet(f"{src_name}[{subset}]"))
                return

        # One value for every element (``x = 0``, complex literals, ``x = s``): a RHS reading no array.
        _val_toks = _ident_tokens(src_name)
        filled = sorted(
            (nm for nm in _val_toks if nm in builder.scalars or _is_len1_scalar_view(builder, nm)),
            key=len,
            reverse=True,
        )
        if not (_val_toks & set(builder.arrays)) - set(filled):
            dims = state.sdfg.arrays[target].shape
            scalars = {nm: acc(builder, state, nm) for nm in filled}
            code = src_name
            for nm in filled:
                code = re.sub(rf"\b{re.escape(nm)}\b", f"_in_{nm}", code)
            w = write_node(builder, state, target)
            add_whole_array_fill(state, target, dims, code, label=f"set_{target}", output_node=w, scalars=scalars)
            return

    tokens = _ident_tokens(value)

    # Length-1 view_alias (scalar POINTER rebind) reads like a scalar
    # (``tmp`` -> ``tmp[0]``) but lives in builder.arrays -- include it here,
    # else the tasklet emits invalid ``int*`` arithmetic (``tmp + 1`` on a view).
    # ``nm != target`` was wrong: ``i = i + 1`` needs a read edge on target itself.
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
        # A whole-object rebind scalar member (``params_oce_a_veloc_v_back``)
        # binds its real flattened descriptor; ``acc`` already redirected the
        # node, so the memlet must name the real descriptor too.
        eff_nm = resolve_object_member(builder, nm) or nm
        state.add_edge(r, None, t, f"_in_{nm}", Memlet(data=eff_nm, subset="0"))

    memlet = Memlet(data=target, subset="0")
    state.add_edge(t, "_out", write_node(builder, state, target, cast("Subset", memlet.subset)), None, memlet)


def _cc_elem_subset(name: str, elem_exprs: Sequence[str]) -> str:
    """Element subset for a complex-component-alias access in the VIEW's own
    0-based coordinates: only subtracts the element dims' Fortran lower bound
    (``qg[(i) - offset_qg_d0, ...]``) -- the view's descriptor + linking memlet
    already encode the source slab, so no base folding here."""
    return ", ".join(f"({e}) - offset_{name}_d{k}" for k, e in enumerate(elem_exprs))


def emit_complex_component_assign(
    builder: SDFGBuilder,
    state: SDFGState,
    node: NodeLike,
    idx: int,
    iter_map: dict[str, str],
    indirect_syms: dict[str, str] | None = None,
) -> None:
    """``qg(c, i...) = <rhs>`` where ``qg`` is a complex-as-2-reals component
    alias (``REAL(2,N)`` dummy bound to a COMPLEX element -- QE's ``qvan2``
    ``qg(2,ngy)`` aliasing ``qgm(1,ijh)``), registered as a SAME-dtype COMPLEX
    View.  Staged RMW: read the complex value, set component ``c`` (1=real,
    else imag) to the rhs (``qg`` reads replaced by CURRENT component
    ``_cur``), write back via ``ensure_view_writeback_link``.  Other rhs reads
    wire as ordinary per-occurrence connectors like ``emit_tasklet``."""
    indirect_syms = indirect_syms or {}
    name = node.target  # the COMPLEX view
    comp_dim = 0  # the leading (size-2) component dim of qg(2, ...)

    # The qg write access carries the index list ``[component, elem...]``.
    accesses = node.accesses or []
    wac = next((a for a in accesses if a.array_name == node.target and not a.is_read), None)
    if wac is None:
        raise NotImplementedError(
            f"complex_component_alias '{node.target}': assign has no write access to map onto the complex source"
        )
    qg_exprs = list(wac.index_exprs)
    comp_expr = rename_iters(qg_exprs[comp_dim], iter_map)
    elem_exprs = [rename_iters(e, iter_map) for i, e in enumerate(qg_exprs) if i != comp_dim]
    elem_sub = _cc_elem_subset(name, elem_exprs)

    # rhs: replace bare ``qg`` reads with the CURRENT component ``_cur``.
    rhs = rename_iters(node.expr, iter_map)
    rhs = re.sub(rf"\b{re.escape(node.target)}\b", "_cur", rhs)

    # Collect the OTHER rhs reads (everything but ``qg``, now ``_cur``) and wire
    # like ``emit_tasklet``; the component selector scalar folds into the same set.
    tokens = _ident_tokens(rhs)
    r_arr = tokens & set(builder.arrays)
    r_scl = tokens & set(builder.scalars)
    r_scl -= r_arr
    _len1_views = {nm for nm in r_arr if _is_len1_scalar_view(builder, nm)}
    r_arr -= _len1_views
    r_scl |= _len1_views
    r_arr.discard(name)
    r_scl.discard(name)
    comp_is_scalar = comp_expr in builder.scalars
    if comp_is_scalar:
        r_scl.add(comp_expr)
    comp_ref = f"_in_{comp_expr}" if comp_is_scalar else comp_expr

    reads_by_name: dict[str, list[AccessLike]] = {}
    for ac in accesses:
        if ac.is_read and ac.array_name in r_arr:
            reads_by_name.setdefault(ac.array_name, []).append(ac)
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
    # ``.real()``/``.imag()`` METHODS, not ``re()``/``im()`` helpers: a bare
    # ``im`` token collides with QE's kernel variable ``im`` (reserved-name
    # rewrite turns the call into a call on an int).  Attribute access isn't a
    # free Name, so symbol substitution can't touch it.
    code = (
        f"_cur = ((_in_z).real() if ({comp_ref} == 1) else (_in_z).imag())\n"
        f"_new = {rhs_code}\n"
        f"_out_z = (_new + 1j*(_in_z).imag()) if ({comp_ref} == 1) else ((_in_z).real() + 1j*_new)"
    )
    t = state.add_tasklet(f"cc_{name}_{idx}", in_conns, connectors(["_out_z"]), code)

    rz = acc(builder, state, name)  # COMPLEX view read (installs src -> view link)
    state.add_edge(rz, None, t, "_in_z", Memlet(f"{name}[{elem_sub}]"))
    for nm in sorted(reads_by_name):
        r = acc(builder, state, nm)
        for i, ac in enumerate(reads_by_name[nm]):
            eff_nm, eff_ac = resolve_section_alias(builder, nm, ac)
            ix = build_memlet_index(builder, eff_nm, eff_ac, iter_map, indirect_syms)
            state.add_edge(r, None, t, f"_in_{nm}_{i}", Memlet(f"{eff_nm}[{ix}]"))
    for sc in sorted(r_scl):
        r = acc(builder, state, sc)
        state.add_edge(r, None, t, f"_in_{sc}", Memlet(data=sc, subset="0"))
    state.add_edge(t, "_out_z", write_node(builder, state, name), None, Memlet(f"{name}[{elem_sub}]"))
