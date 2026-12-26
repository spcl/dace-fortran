# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Memlet subsets, per-state access-node caching and indirect-index lifting."""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable, Container, Iterable, Iterator, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

import dace
from dace import Memlet

from dace_fortran.builder.names import DACE_NAME_PREFIX, SYMPY_RESERVED_NAMES
from dace_fortran.builder.records import AccessLike, ComplexAliasSpec, NodeLike, SyntheticAccess, SyntheticVar, VarLike

if TYPE_CHECKING:
    from dace import SDFG
    from dace.sdfg.nodes import AccessNode
    from dace.sdfg.state import SDFGState

    from dace_fortran.builder import SDFGBuilder

# Process-level (not per-SDFG) counter for unique '<arr>_at<gid>' names; avoids collisions across multi-file runs.
_INDIRECTION_GIDS = itertools.count()


class ViewDim(NamedTuple):
    src_dim: int
    slot: str
    dummy_dim: int | None


def iter_view_dim_map(view_dim_map: Sequence[str]) -> Iterator[ViewDim]:
    """Decode one ``view_dim_map`` entry into ``(src_dim, slot, dummy_dim | None)``: ``"_d<N>"`` is surviving dummy dim
    N, anything else a dropped scalar's 1-based Fortran expression. Callers differ on 0 versus 1 basing.
    """
    for src_dim, slot in enumerate(view_dim_map):
        if slot.startswith("_d"):
            try:
                dummy_dim = int(slot[2:])
            except ValueError:
                dummy_dim = src_dim
            yield ViewDim(src_dim, slot, dummy_dim)
        else:
            yield ViewDim(src_dim, slot, None)


def is_declared(builder: SDFGBuilder, name: str) -> bool:
    """Whether the bridge classified ``name`` as an array, scalar or symbol."""
    return name in builder.arrays or name in builder.scalars or name in builder.symbols


def resolve_object_member(builder: SDFGBuilder, name: str) -> str | None:
    """Flat descriptor behind a member access on a whole-object rebind alias (``params_oce => v_params``), else
    ``None``.

    ``None`` on ambiguity too, so a genuinely missing descriptor still surfaces.
    """
    if is_declared(builder, name):
        return None
    aliases = builder.object_aliases
    if not aliases:
        return None
    for base in sorted(aliases, key=len, reverse=True):
        if name == base or not name.startswith(base + "_"):
            continue
        member = name[len(base) + 1 :]
        src = base
        seen = {src}
        while src in aliases and aliases[src] not in seen:
            src = aliases[src]
            seen.add(src)
        cand = f"{src}_{member}"
        if is_declared(builder, cand):
            return cand
        hit = builder.object_alias_flat_members.get(member)
        if hit is not None and is_declared(builder, hit):
            return hit
        return None
    return None


def resolve_object_member_expr(builder: SDFGBuilder, expr: str) -> str:
    """Rewrite phantom object-alias scalar members that resolve to SDFG symbols. Arrays and data scalars are left to the
    connector wiring of the tasklet emitters.
    """
    if not isinstance(expr, str) or "_" not in expr:
        return expr

    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if is_declared(builder, tok):
            return tok
        real = resolve_object_member(builder, tok)
        if real is not None and real in builder.symbols:
            return real
        return tok

    return re.sub(r"\b[A-Za-z_]\w*\b", _repl, expr)


class AliasResolution(NamedTuple):
    name: str
    access: AccessLike


def resolve_section_alias(builder: SDFGBuilder, array_name: str, access: AccessLike) -> AliasResolution:
    """For a trivial ``section_alias`` slice (full triplets and scalar drops) return the source name and the access with
    indices spliced through ``view_dim_map`` (still 1-based), else the inputs unchanged.
    """
    # Whole-object rebind member: pure rename onto the real flattened storage;
    # indices unchanged (same rank/shape), only descriptor name/offset symbols differ.
    obj_real = resolve_object_member(builder, array_name)
    if obj_real is not None:
        return AliasResolution(obj_real, access)
    v = builder.arrays.get(array_name)
    if v is None or v.role != "section_alias":
        return AliasResolution(array_name, access)
    src = v.view_source
    dummy_exprs = list(access.index_exprs or [])
    dummy_vars = list(access.index_vars or [])
    new_exprs, new_vars = [], []
    for _src_dim, slot, dummy_dim in iter_view_dim_map(v.view_dim_map):
        if dummy_dim is not None:
            new_exprs.append(dummy_exprs[dummy_dim] if dummy_dim < len(dummy_exprs) else "")
            new_vars.append(dummy_vars[dummy_dim] if dummy_dim < len(dummy_vars) else "")
        else:
            new_exprs.append(slot)
            new_vars.append("")
    spliced = SyntheticAccess(
        array_name=src,
        is_read=access.is_read,
        is_write=access.is_write,
        index_exprs=new_exprs,
        index_vars=new_vars,
    )
    # A section of a section dummy (``CALL inner(f_in(:, 1:1))`` inside a callee whose ``f_in`` is itself a section)
    # names another section_alias as its source: keep splicing until real storage.
    if src != array_name:
        return resolve_section_alias(builder, src, spliced)
    return AliasResolution(src, spliced)


def resolve_full_dim_markers(view_subset: Sequence[str], src_shape: Sequence[Any]) -> list[str]:
    """Replace bare ``":"`` markers (dynamic bounds the bridge cannot render) with the parent's SDFG extent, so the
    linking memlet covers the aliased slab only.
    """
    out = []
    for i, s in enumerate(view_subset):
        if s == ":":
            out.append(f"0:{src_shape[i]}" if i < len(src_shape) else s)
        else:
            out.append(s)
    return out


def cc_alias_view_spec(builder: SDFGBuilder, name: str) -> ComplexAliasSpec:
    """COMPLEX view spec for a ``REAL(2,N)`` alias of a complex element (QE ``qvan2``), which the bridge surfaces as an
    inexpressible float-of-complex ``view_alias``. The size-2 component axis is dropped, accesses mask re/im.
    """
    v = builder.complex_component_aliases[name]
    src_v = builder.arrays.get(v.view_source)
    base = [str(s) for s in (v.view_subset or [])]
    elem_ext = [str(s) for s in v.shape_symbols][1:]  # drop the size-2 component dim
    slab = []
    for j in range(len(base)):
        if j < len(elem_ext):
            slab.append(f"({base[j]}):({base[j]}) + ({elem_ext[j]})")
        else:
            slab.append(base[j])
    return ComplexAliasSpec(
        role="view_alias",
        view_source=v.view_source,
        view_subset=slab,
        fortran_name=name,
        shape=elem_ext,
        dtype=(src_v.dtype if src_v is not None else v.dtype),
        lower_bounds=list(v.lower_bounds)[1:],
    )


class ViewLink(NamedTuple):
    source: str
    source_subset: str
    view_subset: str


def view_link_spec(builder: SDFGBuilder, state: SDFGState, target: str) -> ViewLink | None:
    """``(src, src_subset, view_subset)`` of the linking memlet of View ``target``, or ``None``. Shared by the read-link
    and write-back paths so they agree.
    """
    v: VarLike | None
    if target in builder.complex_component_aliases:
        v = cc_alias_view_spec(builder, target)
    else:
        v = builder.arrays.get(target)
    if v is None:
        return None
    if v.bounds_remap_view and v.bounds_remap_source and v.bounds_remap_source in state.parent.arrays:
        v = SyntheticVar(
            role="view_alias",
            view_source=v.bounds_remap_source,
            view_subset=list(v.bounds_remap_source_subset) or [""],
            fortran_name=v.fortran_name,
        )
    if v.role != "view_alias":
        return None
    if not v.view_source or v.view_source not in state.parent.arrays:
        return None
    src = v.view_source
    if len(v.view_subset) == 1 and v.view_subset[0] == "":
        src_dims = [str(d) for d in state.parent.arrays[src].shape]
        src_subset = ", ".join(f"0:{d}" for d in src_dims)
    else:
        src_shape = [str(d) for d in state.parent.arrays[src].shape]
        src_subset = ", ".join(resolve_full_dim_markers(v.view_subset, src_shape))
    view_dims = [str(d) for d in state.parent.arrays[target].shape]
    view_subset = ", ".join(f"0:{d}" for d in view_dims)
    return ViewLink(src, src_subset, view_subset)


def acc(builder: SDFGBuilder, state: SDFGState, name: str) -> AccessNode:
    """The one access node for ``name`` in ``state``, so later reads see earlier writes. A view also gets its
    source link on first access.
    """
    # Section-slice dummies have no descriptor: redirect to the source.
    v_alias = builder.arrays.get(name)
    if v_alias is not None and v_alias.role == "section_alias":
        return acc(builder, state, v_alias.view_source)
    # Whole-object rebind members have no descriptor either: use the aliased object's.
    obj_real = resolve_object_member(builder, name)
    if obj_real is not None:
        return acc(builder, state, obj_real)
    cache = builder.access_caches.get(state)
    if cache is None:
        cache = {}
        builder.access_caches[state] = cache
    node = cache.get(name)
    if node is None:
        node = state.add_access(name)
        cache[name] = node
        v = builder.arrays.get(name)
        # The bridge surfaces a complex-as-2-reals component alias as an inexpressible float-of-complex view:
        # it is recast as a same-dtype COMPLEX view of the spanned source slab.
        if name in builder.complex_component_aliases:
            v = cc_alias_view_spec(builder, name)
        link = view_link_spec(builder, state, name)
        if link is not None:
            src_node = cache.get(link.source) or state.add_access(link.source)
            cache.setdefault(link.source, src_node)
            memlet = Memlet(data=link.source, subset=link.source_subset, other_subset=link.view_subset)
            state.add_edge(src_node, None, node, "views", memlet)
        elif v is not None and v.role == "view_alias":
            # Without a source the view fails only at validation, as an opaque "Ambiguous or invalid edge". Fail here.
            raise ValueError(
                f"view_alias '{name}' has no usable view source: "
                f"view_source={v.view_source!r} is "
                f"{'unset' if not v.view_source else 'not a registered array'} "
                f"(state '{state.label}'). The bridge's rebind trace must resolve "
                f"the view to a registered descriptor -- see extract_vars.cpp's "
                f"pointer-view source walk."
            )
    return node


def get_access(accesses: Sequence[AccessLike], array_name: str, is_read: bool) -> AccessLike | None:
    """Return the matching ``AccessInfo`` (exact read/write match preferred)."""
    for ac in accesses:
        if ac.array_name == array_name:
            if is_read and ac.is_read:
                return ac
            if not is_read and ac.is_write:
                return ac
    for ac in accesses:
        if ac.array_name == array_name:
            return ac
    return None


def _reserved_rewrite(name: str) -> str:
    """``program_<name>`` if ``name`` collides with :data:`~dace_fortran.builder.names.SYMPY_RESERVED_NAMES`."""
    if name in SYMPY_RESERVED_NAMES:
        return DACE_NAME_PREFIX + name
    return name


def rename_iters(expr: str, iter_map: dict[str, str]) -> str:
    """Whole-word rename of iterators to their unique DaCe names, passing through non-strings.

    No reserved-name rewrite: tasklet bodies need ``test`` bare until ``_rewrite_read_connectors`` has wired it, and
    ``_rename_reserved_collisions`` renames it later. Memlet subsets call ``apply_reserved`` on the result.
    """
    if not iter_map or not isinstance(expr, str):
        return expr
    return re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: iter_map.get(m.group(1), m.group(1)), expr)


def apply_reserved(expr: str) -> str:
    """Whole-word rename of sympy-reserved names in a subset string, which is sympified before
    ``_rename_reserved_collisions`` runs and can name loop counters that pass never sees.
    """
    if not isinstance(expr, str):
        return expr
    return re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: _reserved_rewrite(m.group(1)), expr)


def _remap_token(token: str, iter_map: dict[str, str]) -> str:
    """``rename_iters`` plus the reserved-name rewrite for one memlet subscript token."""
    token = token.strip()
    if token.lstrip("-").isdigit():
        return token
    if any(op in token for op in "+-*/") or token.startswith("("):
        return apply_reserved(rename_iters(token, iter_map))
    mapped = iter_map.get(token, token) if iter_map else token
    return _reserved_rewrite(mapped)


def _format_offset_subset(arr: str, parts: Sequence[str]) -> str:
    """Wrap a per-dim expression list in the uniform offset-symbol
    form: ``arr[(p0) - offset_arr_d0, (p1) - offset_arr_d1, ...]``."""
    items = ", ".join(f"({p}) - {_offset_token(arr, d)}" for d, p in enumerate(parts))
    return f"{arr}[{items}]"


def sdfg_is_len1_array(sdfg: SDFG, name: str) -> bool:
    """True when ``name`` is a length-1 ``Array``, the form of ``intent(out)`` / ``inout`` and complex scalars. It is a
    pointer in C, so code blocks must read ``name[0]``.
    """
    s = sdfg
    while s is not None:
        d = s.arrays.get(name)
        if d is not None:
            return isinstance(d, dace.data.Array) and tuple(d.shape) == (1,)
        # A nested-SDFG code block can reference a parent-scope length-1 Array
        # (a module global like ``kunit`` lives on the top SDFG); walk up.
        s = s.parent_sdfg
    return False


def deref_len1_array_scalars(sdfg: SDFG, expr: str) -> str:
    """Rewrite bare references to length-1 Arrays in a code-block expression as ``name[0]``. Subscripted and unknown
    names are left alone, so it is idempotent.
    """
    if not isinstance(expr, str) or sdfg is None or not expr:
        return expr
    out = []
    i = 0
    while i < len(expr):
        ch = expr[i]
        if ch.isalpha() or ch == "_":
            j = i
            while j < len(expr) and (expr[j].isalnum() or expr[j] == "_"):
                j += 1
            tok = expr[i:j]
            already_subscripted = j < len(expr) and expr[j] == "["
            attr_access = i > 0 and expr[i - 1] == "."
            if not already_subscripted and not attr_access and sdfg_is_len1_array(sdfg, tok):
                out.append(f"{tok}[0]")
            else:
                out.append(tok)
            i = j
        else:
            out.append(ch)
            i += 1
    return "".join(out)


class ArraySubscript(NamedTuple):
    start: int
    end: int
    array: str
    parts: list[str]


def iter_bracket_subscripts(text: str) -> Iterator[ArraySubscript]:
    """Yield ``(start, end, name, parts)`` for every balanced ``<name>[...]``, parts split on top-level commas.
    Nested matches yield too, ordered by start. Stops at unbalanced brackets.
    """
    if not isinstance(text, str) or "[" not in text:
        return
    n = len(text)
    i = 0
    while i < n:
        m = re.match(r"([A-Za-z_]\w*)\[", text[i:])
        if not m:
            i += 1
            continue
        arr = m.group(1)
        start = i
        inner_start = i + len(arr) + 1
        depth = 1
        j = inner_start
        while j < n and depth > 0:
            ch = text[j]
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if depth != 0:
            return  # unbalanced; bail
        inner = text[inner_start:j]
        # Split top-level commas only.
        parts, d, sp = [], 0, 0
        for k, ch in enumerate(inner):
            if ch in "([{":
                d += 1
            elif ch in ")]}":
                d -= 1
            elif ch == "," and d == 0:
                parts.append(inner[sp:k].strip())
                sp = k + 1
        parts.append(inner[sp:].strip())
        yield ArraySubscript(start, j + 1, arr, parts)
        i += 1


def find_array_subscripts(
    expr: str, names: Container[str], resolver: Callable[[str], str | None] | None = None
) -> Iterator[ArraySubscript]:
    """Like ``iter_bracket_subscripts``, but only outermost matches whose name is in ``names`` or resolves to an
    array."""
    if not isinstance(expr, str) or "[" not in expr:
        return
    skip_until = -1
    for start, end, arr, parts in iter_bracket_subscripts(expr):
        if start < skip_until:
            # Nested matches are skipped, the caller recurses into ``parts``.
            continue
        resolved: str | None
        if arr in names:
            resolved = arr
        elif resolver is not None:
            resolved = resolver(arr)
        else:
            continue
        if resolved is None:
            continue
        yield ArraySubscript(start, end, resolved, parts)
        skip_until = end


def indirect_host(expr: str) -> str:
    """Given ``edge_idx[jc,1]`` return ``edge_idx``; empty for non-indirect.
    Robust to nested brackets via the bracket-balanced walker."""
    if not isinstance(expr, str) or "[" not in expr:
        return ""
    m = re.match(r"^([A-Za-z_]\w*)\[", expr)
    return m.group(1) if m and expr.endswith("]") else ""


class IndirectExpr(NamedTuple):
    subscript: str
    array: str


def indirect_exprs(builder: SDFGBuilder, a: NodeLike) -> list[IndirectExpr]:
    """The *inline* indirect index expressions assign ``a`` reads; see :func:`indirect_exprs_in`."""
    return indirect_exprs_in(builder, [expr for ac in a.accesses for expr in ac.index_exprs or []])


def indirect_exprs_in(builder: SDFGBuilder, exprs: Iterable[str]) -> list[IndirectExpr]:
    """The inline indirect index expressions in ``exprs`` as ``(expression, source array)`` pairs, deduplicated and
    innermost first, so they can be materialised in order.
    """
    out: list[IndirectExpr] = []
    seen: set[str] = set()

    def _visit(expr: str) -> None:
        """Collect the ``<arr>[...]`` substrings of ``expr``, inner loads before outer ones."""
        if not isinstance(expr, str) or "[" not in expr:
            return

        for start, end, arr, parts in find_array_subscripts(
            expr, builder.arrays, partial(resolve_object_member, builder)
        ):
            # Recurse into each part FIRST so inner indirections come ahead of
            # the enclosing one.
            for part in parts:
                _visit(part)
            sub = expr[start:end]
            if sub not in seen:
                seen.add(sub)
                out.append(IndirectExpr(sub, arr))

    for expr in exprs:
        _visit(expr)
        # A data scalar in an index (``psis(... + right_nnr * idx)``, ``right_nnr = desc % nnr`` written by a
        # tasklet) is no symbol a subset may name: stage it into one like an indirect read.
        for name in re.findall(r"\b[A-Za-z_]\w*\b", expr if isinstance(expr, str) else ""):
            if name in builder.scalars and name not in builder.symbols and name not in seen:
                seen.add(name)
                out.append(IndirectExpr(name, name))

    return out


def collect_indirect(builder: SDFGBuilder, assigns: list) -> dict:
    """Mint an ``<arr>_at<gid>`` symbol for each distinct inline indirect index in ``assigns``. The returned map is in
    innermost-first order, which callers rely on to avoid forward references.
    """
    return collect_indirect_in(builder, [expr for a in assigns for ac in a.accesses for expr in ac.index_exprs or []])


def collect_indirect_in(builder: SDFGBuilder, exprs: Iterable[str]) -> dict:
    """:func:`collect_indirect` over plain index expressions, such as the argument subsets of a library call."""
    out: dict[str, str] = {}
    for sub, arr in indirect_exprs_in(builder, exprs):
        if sub not in out:
            out[sub] = f"{arr}_at{next(_INDIRECTION_GIDS)}"
    return out


def materialize_indirect_view_sources(builder: SDFGBuilder, state: SDFGState, indirect_syms: dict) -> None:
    """Link the source of every ``view_alias`` that an indirect assignment on an interstate edge reads.

    :func:`acc` links a view only when a state touches it. Without the link DaCe's lifetime pass raises ``KeyError``
    in ``get_view_edge`` (ICON ``iidx => vert_cell_idx``). ``state`` must precede the ``sym_*`` states.
    """

    for expr in indirect_syms:
        for _start, _end, arr, _parts in find_array_subscripts(
            expr, builder.arrays, partial(resolve_object_member, builder)
        ):
            v = builder.arrays.get(arr)
            if v is not None and v.role == "view_alias":
                acc(builder, state, arr)


def _offset_token(arr: str, dim: int) -> str:
    """The per-axis offset-symbol name every memlet subtracts."""
    return f"offset_{arr}_d{dim}"


def array_read_to_dace_expr(
    builder: SDFGBuilder,
    assign_node: NodeLike,
    iter_map: dict[str, str],
    sdfg: SDFG | None = None,
    indirect_syms: dict[str, str] | None = None,
) -> str:
    """Render a scalar assign's RHS as an interstate-edge expression with every array read in offset-symbol subscript
    form. ``accesses`` lists the reads in the left-to-right order of the bare array names in ``expr``.
    """
    reads = [ac for ac in assign_node.accesses if ac.is_read and ac.array_name in builder.arrays]
    expr = assign_node.expr
    # Phantom object-alias members must name the registered SDFG symbol.
    expr = resolve_object_member_expr(builder, expr)
    # Fast path: nothing to subscript (no array reads, and -- absent the SDFG
    # to consult for length-1 Array scalars -- no deref to add).
    if not reads and sdfg is None:
        return expr
    out = []
    ri = 0
    i = 0
    while i < len(expr):
        ch = expr[i]
        if ch.isalpha() or ch == "_":
            j = i
            while j < len(expr) and (expr[j].isalnum() or expr[j] == "_"):
                j += 1
            tok = expr[i:j]
            # Only a bare array name consumes a read access, subscripted ones stay.
            already_subscripted = j < len(expr) and expr[j] == "["
            # Reads only an index nests (``idx(mc)`` in ``i1 = in1(idx(mc))``) have no token of their own: skip them.
            k = next((k for k in range(ri, len(reads)) if reads[k].array_name == tok), None)
            if not already_subscripted and k is not None:
                ac = reads[k]
                ri = k + 1
                # A section alias has no descriptor or offset symbols: read the source array with spliced indices (QE
                # ``init_us_2``).
                eff_name, eff_ac = resolve_section_alias(builder, ac.array_name, ac)
                parts = [
                    _remap_token(_apply_indirect_syms(raw, indirect_syms or {}), iter_map)
                    for raw in (eff_ac.index_exprs or [])
                ]
                out.append(_format_offset_subset(eff_name, parts))
            elif not already_subscripted and sdfg is not None and sdfg_is_len1_array(sdfg, tok):
                # A length-1 Array is a pointer in C.
                out.append(f"{tok}[0]")
            else:
                out.append(tok)
            i = j
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _apply_indirect_syms(part: str, indirect_syms: dict) -> str:
    """``part`` with each staged read it nests (``idx[mc]``, a data scalar) replaced by its symbol."""
    part = _rewrite_inner_indirects(part, indirect_syms)
    return rename_iters(part, {k: v for k, v in indirect_syms.items() if "[" not in k})


def _rewrite_inner_indirects(part: str, indirect_syms: dict) -> str:
    """Substitute the minted symbol for every indirect ``<arr>[...]`` in ``part``, innermost first."""
    if not isinstance(part, str) or "[" not in part:
        return part
    changed = True
    out = part
    while changed:
        changed = False
        # Restart after each replacement, offsets shift.
        for start, end, _arr, _parts in iter_bracket_subscripts(out):
            sub = out[start:end]
            if sub in indirect_syms:
                out = out[:start] + indirect_syms[sub] + out[end:]
                changed = True
                break  # restart the scan from the beginning
    return out


def indirect_to_dace(builder: SDFGBuilder, expr: str, iter_map: dict, indirect_syms: dict | None = None) -> str:
    """Convert Fortran ``arr[i,j]`` to the offset-symbol subscript form. Nested indirect loads are replaced by their
    minted symbols first, since sympy would misread the raw ``[]`` as a function call.
    """
    if not isinstance(expr, str) or "[" not in expr:
        return expr

    matches = list(find_array_subscripts(expr, builder.arrays, partial(resolve_object_member, builder)))
    # Single full-string match -- the typical inline-indirection shape.
    if len(matches) == 1:
        start, end, arr, parts = matches[0]
        if start == 0 and end == len(expr):
            if indirect_syms:
                parts = [_rewrite_inner_indirects(p, indirect_syms) for p in parts]
            # Section aliases have no offset symbols: use the source array.
            v = builder.arrays.get(arr)
            if v is not None and v.role == "section_alias":
                _src, _sp = resolve_section_alias(
                    builder, arr, SyntheticAccess(index_exprs=parts, index_vars=[""] * len(parts))
                )
                arr, parts = _src, list(_sp.index_exprs)
            return _format_offset_subset(arr, [_remap_token(p, iter_map) for p in parts])
    return expr


def build_memlet_index(
    builder: SDFGBuilder,
    array_name: str,
    access: AccessLike,
    iter_map: dict[str, str],
    indirect_syms: dict[str, str] | None = None,
) -> str:
    """Build the memlet subset of one access: each dim is ``(index) - offset_<arr>_d<i>``, with the offset folded by
    ``sdfg.specialize`` at the end of ``build()``. Arrays not in ``builder.arrays`` get a literal ``- 1``.
    """
    indirect_syms = indirect_syms or {}
    if access is None:
        return ""
    exprs = list(access.index_exprs) if access.index_exprs else []
    ivars = list(access.index_vars)
    rank = max(len(ivars), len(exprs))

    parts = []
    for dim in range(rank):
        v = ivars[dim] if dim < len(ivars) else ""
        expr = exprs[dim] if dim < len(exprs) else v
        offset_sym = _offset_token(array_name, dim) if array_name in builder.arrays else "1"

        # Every embedded indirect read and staged data scalar (see :func:`indirect_exprs`) becomes its symbol, so
        # ``(ikidx[je,2,jk,jb] - 1)`` does not leak nested-bracket commas into the subset.
        expr = _apply_indirect_syms(expr, indirect_syms)

        # Closed-form arithmetic: remap the iter names through the
        # current LoopRegion's uniquified iter_map, then offset.
        if any(op in expr for op in "+-*/") or expr.startswith("("):
            parts.append(f"({apply_reserved(rename_iters(expr, iter_map))}) - {offset_sym}")
            continue

        # Constant literal: keep as-is, offset symbolically (sympy
        # folds it to the right value after specialise).
        if expr.lstrip("-").isdigit():
            parts.append(f"{expr} - {offset_sym}")
            continue

        # ``index_vars[dim]`` is the iterator name for a tracked iterator, but for other loads it can be the WHOLE
        # array's name (``ind_indices``), which is no index. So look it up in ``iter_map`` and fall back to
        # ``index_exprs``, which holds the lifted symbol or ``arr[idx]`` form (see ``internPosSymbol`` in
        # ``bridge/ast/assigns.cpp``).
        uid = iter_map.get(v, expr)
        # The ``expr`` fallback skipped ``iter_map``, so shield reserved names here.
        uid = _reserved_rewrite(uid)
        parts.append(f"{uid} - {offset_sym}")

    return ", ".join(parts)
