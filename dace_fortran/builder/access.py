# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Memlet subset construction, access-node caching, and indirect-index lifting.

``acc`` caches one access node per (state, name) so multi-tasklet reads/writes
in a state connect through one graph. ``build_memlet_index`` converts a bridge
``AccessInfo`` into a DaCe subset, offsetting Fortran 1-based indices to
0-based and resolving indirect-index expressions via ``collect_indirect``.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable, Container, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import dace
from dace import Memlet
from dace.subsets import Range

from dace_fortran.builder.names import DACE_NAME_PREFIX, SYMPY_RESERVED_NAMES
from dace_fortran.builder.records import AccessLike, ComplexAliasSpec, NodeLike, SyntheticAccess, SyntheticVar, VarLike

if TYPE_CHECKING:
    from dace import SDFG
    from dace.sdfg.nodes import AccessNode
    from dace.sdfg.state import SDFGState
    from dace.subsets import Subset

    from dace_fortran.builder import SDFGBuilder

# Process-level (not per-SDFG) counter for unique '<arr>_at<gid>' names; avoids collisions across multi-file runs.
_INDIRECTION_GIDS = itertools.count()


class ViewDim(NamedTuple):
    src_dim: int
    slot: str
    dummy_dim: int | None


def iter_view_dim_map(view_dim_map: Sequence[str]) -> Iterator[ViewDim]:
    """Decode one ``section_alias`` ``view_dim_map`` entry: ``"_d<N>"`` =
    surviving dim (dummy-dim index N), else a dropped scalar's 1-based
    Fortran expr. Yields ``(src_dim, slot, dummy_dim | None)``; callers
    intentionally differ on 0- vs 1-based handling (``resolve_section_alias``
    keeps 1-based, the subscript/memset emitters convert inline) -- only
    this decode is shared.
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


def resolve_object_member(builder: SDFGBuilder, name: str) -> str | None:
    """Real flat descriptor for a member access on a whole-object pointer-rebind
    alias (``params_oce => v_params`` makes ``params_oce % a_veloc_v`` the same
    storage as ``v_params``'s ``a_veloc_v``), or ``None`` if not such an access.

    Resolves the base transitively through ``builder.object_aliases``, then
    either returns ``<src>_<member>`` or borrows the uniquely-flattened member
    of the same derived type from the bridge flatten plan. Returns ``None`` on
    ambiguity so the caller keeps the original name and a genuinely-missing
    descriptor still surfaces loudly.
    """
    if name in builder.arrays or name in builder.scalars or name in builder.symbols:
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
        if cand in builder.arrays or cand in builder.scalars or cand in builder.symbols:
            return cand
        hit = builder.object_alias_flat_members.get(member)
        if hit is not None and (hit in builder.arrays or hit in builder.scalars or hit in builder.symbols):
            return hit
        return None
    return None


def resolve_object_member_expr(builder: SDFGBuilder, expr: str) -> str:
    """Rewrite bare phantom object-alias scalar-member names to their real
    flattened SDFG symbol names.

    When a dissolved object pointer rebind (``p_pat_fn1 => p_patch%comm_pat_e``)
    leaves scalar member accesses as phantom names (``p_pat_fn1_comm``), the
    real descriptor may be an SDFG symbol (``p_patch_comm_pat_e_comm``) rather
    than a data scalar.  This helper replaces such tokens in expression
    strings so downstream symbolic paths see a registered name.  Array and
    data-scalar resolutions are left untouched  --  those are handled by the
    per-occurrence connector wiring in ``emit_tasklet`` / ``emit_scalar_assign``.
    """
    if not isinstance(expr, str) or "_" not in expr:
        return expr

    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in builder.arrays or tok in builder.scalars or tok in builder.symbols:
            return tok
        real = resolve_object_member(builder, tok)
        if real is not None and real in builder.symbols:
            return real
        return tok

    return re.sub(r"\b[A-Za-z_]\w*\b", _repl, expr)


class AliasResolution(NamedTuple):
    name: str
    access: AccessLike


def _bound_shift(builder: SDFGBuilder, v: VarLike, src_dim: int, dummy_dim: int) -> str:
    """What an index of the section dummy ``v`` gains when it names its source: both count from their own lower bound.
    Empty when the bounds are the same."""
    source = builder.arrays.get(v.view_source)
    if source is None or dummy_dim >= len(v.lower_bounds):
        return ""
    own = v.lower_bounds[dummy_dim]
    bound = source.lower_bounds[src_dim] if src_dim < len(source.lower_bounds) else "?"
    if own in (bound, "?"):
        return ""
    return f"({_offset_token(v.view_source, src_dim) if bound == '?' else bound}) - ({own})"


def resolve_section_alias(builder: SDFGBuilder, array_name: str, access: AccessLike) -> AliasResolution:
    """If ``array_name`` is a trivial ``section_alias`` slice (full-range
    triplets + scalar drops only), return ``(source_name, spliced_access)``
    with the source's index list spliced via ``view_dim_map``; otherwise
    return ``(array_name, access)`` unchanged. Spliced indices stay Fortran
    1-based -- ``build_memlet_index`` offsets them uniformly.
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
    for src_dim, slot, dummy_dim in iter_view_dim_map(v.view_dim_map):
        index = next(
            (e[dummy_dim] for e in (dummy_exprs, dummy_vars) if dummy_dim is not None and dummy_dim < len(e)), ""
        )
        if index and dummy_dim is not None and (shift := _bound_shift(builder, v, src_dim, dummy_dim)):
            new_exprs.append(f"(({index}) + {shift})")
            new_vars.append("")
        elif dummy_dim is not None:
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
    """Replace ``":"`` full-dimension markers in a section subset with an
    explicit ``"0:<extent>"`` drawn from the parent array's SDFG shape.

    Dynamic ALLOCATABLE/POINTER bounds don't render in the bridge
    (``renderDesignateSubsetStrings`` emits bare ``":"``); using the real
    SDFG extent keeps the linking memlet scoped to the aliased slab instead
    of falling back to the whole array.
    """
    out = []
    for i, s in enumerate(view_subset):
        if s == ":":
            out.append(f"0:{src_shape[i]}" if i < len(src_shape) else s)
        else:
            out.append(s)
    return out


def cc_alias_view_spec(builder: SDFGBuilder, name: str) -> ComplexAliasSpec:
    """Synthesize a COMPLEX view spec for a complex-as-2-reals component alias
    (e.g. QE ``qvan2``'s ``REAL(8) :: qg(2, ngy)`` sequence-associated to a
    ``COMPLEX`` element): the bridge surfaces this as an inexpressible
    float-of-complex ``view_alias``, so recast it as a same-dtype COMPLEX view
    with the size-2 component axis dropped (handled per-access by the re/im
    mask). Returns a ``view_alias``-shaped namespace for the shared view-link
    code in ``acc``.

    Slab subset = alias base (``view_subset``, 0-based start) extended over
    the element extent (``shape_symbols`` minus the component dim), e.g.
    ``qgm(1:ngy, ijh)`` -> ``['0:dfftt_ngm', '(ijh)-1']``.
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


def element_region(offsets: Sequence[str], shape: Sequence[Any], count: Any) -> str | None:
    """The subset of ``shape`` that starts at the element ``offsets`` and holds it and the ``count - 1`` elements after it
    in Fortran order.  ``None`` when they are no rectangle: the element is inside a column or a slab.
    """
    *leading, last = (dace.symbolic.pystr_to_symbolic(offset) for offset in offsets)
    if any(offset != 0 for offset in leading):
        return None
    slab = math.prod(shape[:-1])
    if slab == 0:
        slabs = 0  # an empty array has no element to count from
    else:
        slabs = cast(Any, dace.symbolic.pystr_to_symbolic(count)) / slab
        if slabs.as_numer_denom()[1] != 1:
            slabs = dace.symbolic.int_ceil(count, dace.symbolic.pystr_to_symbolic(f"Max(1, {slab})"))
    return ", ".join([*(f"0:{d}" for d in shape[:-1]), f"{last}:{cast(Any, last) + slabs}"])


def element_storage_name(target: str) -> str:
    """The rank-1 view of the whole source through which ``target`` starts inside a column of it."""
    return f"{target}__storage"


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
        parts = resolve_full_dim_markers(v.view_subset, src_shape)
        src_subset = ", ".join(parts)
        count = math.prod(state.parent.arrays[target].shape)
        if count != 1 and len(parts) == len(src_shape) and all(part and ":" not in part for part in parts):
            # An array element as actual. The subset names every element the view reaches: loop and fusion analyses
            # decide from it. The view still starts at its first one.
            shape = state.parent.arrays[src].shape
            region = element_region(parts, shape, count)
            storage = element_storage_name(target)
            if region is not None:
                src_subset = region
            elif storage in state.parent.arrays:
                strides = itertools.accumulate(shape[:-1], lambda a, b: a * b, initial=1)
                offset = sum(
                    cast(Any, dace.symbolic.pystr_to_symbolic(part)) * step
                    for part, step in zip(parts, strides, strict=True)
                )
                src, src_subset = storage, f"{offset}:{offset + count}"
    view_dims = [str(d) for d in state.parent.arrays[target].shape]
    view_subset = ", ".join(f"0:{d}" for d in view_dims)
    return ViewLink(src, src_subset, view_subset)


def storage_names(builder: SDFGBuilder, name: str) -> list[str]:
    """``name`` and every name whose storage it shares down to the container: a pointer's target, a section dummy's
    source, a rebind member's object.
    """
    names: list[str] = []
    step: str | None = name
    while step and step not in names:
        names.append(step)
        v = builder.arrays.get(step)
        step = resolve_object_member(builder, step) or (v.view_source or v.bounds_remap_source if v else None)
    return names


def shares_storage(builder: SDFGBuilder, name: str, other: str) -> bool:
    """Whether ``name`` and ``other`` can reach the same elements."""
    return not set(storage_names(builder, name)).isdisjoint(storage_names(builder, other))


def linear_span(builder: SDFGBuilder, state: SDFGState, name: str, subset: str) -> tuple[str, Any, Any] | None:
    """``(container, first, last)``: the linear element offsets ``name[subset]`` (``""``: all of it) lies within,
    or ``None`` when they cannot be told. A view is taken as everything its link reaches.
    """
    link = view_link_spec(builder, state, name)
    if link is not None:
        if link.source.endswith("__storage"):  # its subset is linear in the container already
            storage = view_link_spec(builder, state, link.source)
            if storage is None:
                return None
            low, high, _ = Range.from_string(link.source_subset).ranges[0]
            return storage.source, low, high
        return linear_span(builder, state, link.source, link.source_subset)
    desc = state.parent.arrays.get(name)
    if desc is None or isinstance(desc, dace.data.View) or "[" in subset:
        return None
    ranges = Range.from_string(subset).ranges if subset else [(0, extent - 1, 1) for extent in desc.shape]
    if len(ranges) != len(desc.strides):
        return None
    first: Any = 0
    last: Any = 0
    for (begin, end, step), stride in zip(ranges, desc.strides, strict=True):
        if not dace.symbolic.pystr_to_symbolic(step).is_positive:
            return None
        first += cast(Any, begin) * stride
        last += cast(Any, end) * stride
    return name, first, last


def may_overlap(builder: SDFGBuilder, state: SDFGState, name: str, subset: str, other: str, other_subset: str) -> bool:
    """Whether ``name[subset]`` and ``other[other_subset]`` can have an element in common."""
    if not shares_storage(builder, name, other):
        return False
    span = linear_span(builder, state, name, subset)
    other_span = linear_span(builder, state, other, other_subset)
    if span is None or other_span is None or span[0] != other_span[0]:
        return True
    (_, first, last), (_, other_first, other_last) = span, other_span
    gaps = [cast(Any, dace.symbolic.simplify(gap)) for gap in (other_first - last, first - other_last)]
    return not any(gap.is_Integer and gap > 0 for gap in gaps)


def _descriptor_name(builder: SDFGBuilder, name: str) -> str:
    """The container behind ``name``: section dummies and whole-object rebind members have no descriptor."""
    v = builder.arrays.get(name)
    if v is not None and v.role == "section_alias":
        return _descriptor_name(builder, v.view_source)
    real = resolve_object_member(builder, name)
    return name if real is None else _descriptor_name(builder, real)


def _view_is_stale(builder: SDFGBuilder, state: SDFGState, node: AccessNode) -> bool:
    """Whether ``node`` is a view linked to a node of its source that a later write has replaced."""
    current = builder.access_caches[state]
    return any(
        edge.dst_conn == "views"
        and (edge.src is not current.get(edge.src.data) or _view_is_stale(builder, state, edge.src))
        for edge in state.in_edges(node)
    )


# The rule for data inside a state: a read takes the container's current node (``acc``), a write goes into a node
# nothing has read and no overlapping write has filled (``write_node``), which becomes the current one. Two writers
# of one node run in no order. ``statement_order`` orders distinct nodes of a container afterwards.


def acc(builder: SDFGBuilder, state: SDFGState, name: str) -> AccessNode:
    """The current access node of ``name`` in ``state``, which every read takes, so it sees the writes made before.
    A view also gets its source link, and a new node once its source has one.
    """
    name = _descriptor_name(builder, name)
    cache = builder.access_caches.setdefault(state, {})
    node = cache.get(name)
    if node is None or _view_is_stale(builder, state, node):
        node = state.add_access(name)
        cache[name] = node
        v = builder.arrays.get(name)
        # The bridge surfaces a complex-as-2-reals component alias as an inexpressible float-of-complex view:
        # it is recast as a same-dtype COMPLEX view of the spanned source slab.
        if name in builder.complex_component_aliases:
            v = cc_alias_view_spec(builder, name)
        link = view_link_spec(builder, state, name)
        if link is not None:
            src_node = acc(builder, state, link.source)
            memlet = Memlet(data=link.source, subset=link.source_subset, other_subset=link.view_subset)
            state.add_edge(src_node, None, node, "views", memlet)
        elif v is not None and v.role == "view_alias":
            # A view with no resolvable source would be emitted as a bare
            # AccessNode and only fail much later, at SDFG validation, as an
            # opaque "Ambiguous or invalid edge to/from a View access node"
            # (exchange_data_r3d's ``send_ptr`` did exactly this when the
            # rebind trace stopped at the inlined ``recv`` dummy's declare).
            # Fail here, at the emission point, with the actual names.
            raise ValueError(
                f"view_alias '{name}' has no usable view source: "
                f"view_source={v.view_source!r} is "
                f"{'unset' if not v.view_source else 'not a registered array'} "
                f"(state '{state.label}'). The bridge's rebind trace must resolve "
                f"the view to a registered descriptor -- see extract_vars.cpp's "
                f"pointer-view source walk."
            )
    return node


def _apart(written: Memlet, name: str, subset: Subset | None) -> bool:
    """Whether ``written``, into a node of ``name``, and ``subset`` share no element: in some dimension each names one
    index, and the two are a nonzero number apart.
    """
    if subset is None or written.data != name or written.subset is None:
        return False
    # A view link of another size (an array element seen as a matrix) names only where the view starts.
    if (
        written.other_subset is not None
        and cast(Range, written.subset).num_elements() != cast(Range, written.other_subset).num_elements()
    ):
        return False
    ranges: Iterable[tuple[tuple[Any, Any, Any], tuple[Any, Any, Any]]]
    ranges = zip(cast(Range, written.subset).ndrange(), cast(Range, subset).ndrange(), strict=True)
    for (begin, end, _), (other_begin, other_end, _) in ranges:
        if begin == end and other_begin == other_end:
            gap = dace.symbolic.pystr_to_symbolic(cast(Any, begin) - other_begin)
            if gap.is_number and gap != 0:
                return True
    return False


def write_node(builder: SDFGBuilder, state: SDFGState, name: str, subset: Subset | None = None) -> AccessNode:
    """The access node a write of ``name[subset]`` (``None``: any element) in ``state`` goes into, which later reads
    take. Call it once the write's inputs are wired. A view is linked back to its source.
    """
    name = _descriptor_name(builder, name)
    cache = builder.access_caches.setdefault(state, {})
    node = cache.get(name)
    if node is None or state.out_degree(node) or not all(_apart(e.data, name, subset) for e in state.in_edges(node)):
        node = state.add_access(name)
        cache[name] = node
    ensure_view_writeback_link(builder, state, node, name)
    return node


def ensure_view_writeback_link(builder: SDFGBuilder, state: SDFGState, view_node: AccessNode, target: str) -> None:
    """Link a written node of a view alias back to its source, and a source that is a view on to its own, down to the
    container. ``get_view_edge`` fails validation otherwise, and the write never arrives. Each source node is new (the
    current one would form a cycle), and each view leaves the state cache so a later read links anew. Does nothing for a
    container that is no view.
    """
    linked: set[str] = set()
    while target not in linked and (spec := view_link_spec(builder, state, target)) is not None:
        linked.add(target)
        src, src_subset, view_subset = spec
        src_node = state.add_access(src)
        cache = builder.access_caches.setdefault(state, {})
        cache[src] = src_node
        cache.pop(target, None)
        state.add_edge(view_node, None, src_node, None, Memlet(data=src, subset=src_subset, other_subset=view_subset))
        view_node, target = src_node, src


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
    """Map a single identifier to its ``program_<name>`` form when it
    collides with a sympy attribute (``im`` -> ``sympy.im`` is a
    ``FunctionClass``; arithmetic against a ``Symbol`` then fails).
    See :data:`dace_fortran.builder.names.SYMPY_RESERVED_NAMES` for the full set."""
    if name in SYMPY_RESERVED_NAMES:
        return DACE_NAME_PREFIX + name
    return name


def rename_iters(expr: str, iter_map: dict[str, str]) -> str:
    """Whole-word substitution of Fortran iter names with their
    uniquified DaCe counterparts.  Word boundaries protect against
    partial matches inside identifiers (``i`` shouldn't rewrite
    inside ``input1``).  Pass-through for ``None`` / non-string.

    Does NOT apply the sympy-reserved-name rewrite -- this helper is
    used by ``emit_tasklet`` to rewrite the tasklet body code, where
    a Fortran identifier ``test`` must stay bare so the per-tasklet
    ``_rewrite_read_connectors`` can find it and map it to its input
    connector name; the SDFG-wide ``sdfg.replace("test",
    "program_test")`` later in ``_rename_reserved_collisions``
    handles the rename consistently for tasklet bodies + data names.
    Memlet subsets need the rewrite earlier (sympify runs at memlet
    construction time, before ``_rename_reserved_collisions``) --
    those sites call ``apply_reserved`` on the result."""
    if not iter_map or not isinstance(expr, str):
        return expr
    return re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: iter_map.get(m.group(1), m.group(1)), expr)


def apply_reserved(expr: str) -> str:
    """Whole-word rewrite of sympy-reserved Fortran identifiers
    (``im`` -> ``program_im`` etc.) inside a memlet-subset string.
    The SDFG-wide ``_rename_reserved_collisions`` only sees
    identifiers registered as arrays / symbols; loop counters and
    expression-internal names slip through, so the subset string
    is the right place to catch them before sympify."""
    if not isinstance(expr, str):
        return expr
    return re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: _reserved_rewrite(m.group(1)), expr)


def _remap_token(token: str, iter_map: dict[str, str]) -> str:
    """Rewrite a single subscript token through ``iter_map``.  Three
    forms collapse to one helper: integer literals pass through;
    arithmetic / parenthesised expressions go through whole-word
    substitution; bare identifiers do a direct dict lookup.  In
    every case the reserved-sympy-name rewrite (``im`` -> ``program_im``)
    is applied as a final guard so the memlet's sympified subset
    stays on plain Symbols.  This helper is ONLY used by memlet-subset
    paths -- the tasklet-body rewrite calls bare ``rename_iters``."""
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
    """True when ``name`` is registered on the SDFG as a length-1 ``Array``
    rather than a ``Scalar``.  The bridge keeps some logical SCALARS as
    ``(1,)``-Arrays (``descriptors.py``): an ``intent(out)`` / ``inout``
    scalar -- the caller needs a writable buffer, e.g. a module global like
    ``kunit`` / ``npool`` the kernel updates -- and a complex ``intent(in)``
    scalar (pass-by-pointer ABI).  Such a var is a POINTER in the generated
    C, so a CODE-BLOCK reference (interstate-edge assignment / condition)
    must read it as ``name[0]``; a bare ``name`` leaks the pointer
    (``int* / int*``).  Tasklets already deref correctly via the memlet
    ``[0]``; only the bridge-built code-block expression strings need the
    explicit subscript.  Keyed off the real descriptor (``dtype is array``)
    rather than the intent classification, so any length-1 Array is caught."""
    import dace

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
    """Token-walk a code-block expression STRING and rewrite every bare
    reference to a length-1 Array scalar (see :func:`sdfg_is_len1_array`) as
    ``name[0]``.  Used to repair interstate-edge assignment values /
    conditions the bridge built before the descriptor was known to be a
    length-1 Array (so a logical scalar kept as a ``(1,)``-Array -- e.g. the
    inout module globals ``kunit`` / ``npool`` -- reads its element, not the
    bare pointer).  Already-subscripted occurrences (``name[...]``) and names
    not on the SDFG (tasklet connectors, symbols, locals) are left alone, so
    the rewrite is idempotent and connector-safe."""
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
    """Leaf bracket scanner shared by :func:`find_array_subscripts` and
    :func:`_rewrite_inner_indirects`: yields ``(start, end, name, parts)``
    for each ``<name>[...]`` substring with balanced brackets, splitting
    the inner text on top-level commas only. Unfiltered (no ``names`` /
    ``resolver`` check); callers filter or match as needed. Nested matches
    (``idx[i]`` inside ``a[idx[i],j]``) surface as their own yields,
    left-to-right by start.
    Bails (yields nothing further) on unbalanced brackets."""
    if not isinstance(text, str) or "[" not in text:
        return
    n = len(text)
    # ``\b``: a name starts at a word boundary, so ``idx[`` never also yields ``dx[``.
    for m in re.finditer(r"\b([A-Za-z_]\w*)\[", text):
        arr = m.group(1)
        start = m.start()
        inner_start = m.end()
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


def find_array_subscripts(
    expr: str, names: Container[str], resolver: Callable[[str], str | None] | None = None
) -> Iterator[ArraySubscript]:
    """Generator yielding ``(start, end, arr_name, parts)`` for each
    top-level ``<arr>[...]`` substring in ``expr`` whose ``<arr>`` is in
    ``names`` or resolves (via ``resolver``) to an array.  Walks
    brackets balanced (handles nested subscripts like ``a[idx[i],j]``)
    and splits the inner range on top-level commas only.  Replaces the
    brittle ``^(\\w+)\\[([^\\]]*)\\]$`` regex used by
    indirect_to_dace / indirect_host."""
    if not isinstance(expr, str) or "[" not in expr:
        return
    skip_until = -1
    for start, end, arr, parts in iter_bracket_subscripts(expr):
        if start < skip_until:
            # Nested inside an already-yielded outer match (``idx[i]`` in
            # ``a[idx[i],j]``): the caller recurses into ``parts``, so
            # only outermost yields here (preserves the old jump-to-end).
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
    """The inline indirect index expressions in ``exprs``, as
    ``(expression, source array)`` pairs, innermost-first and deduplicated.

    Recursive, so a nested form like ``idx1[idx2[idx3[i]]]`` yields one pair per
    indirection level.  Innermost-first is what lets a caller materialise the
    levels in order without forward references.
    """
    out: list[IndirectExpr] = []
    seen: set[str] = set()

    def _visit(expr: str) -> None:
        """Visit ``expr`` and collect any ``<arr>[...]`` substring with ``<arr>``
        in ``builder.arrays``.  ``idx1[idx2[i]]`` produces two entries: first
        ``idx2[i]`` (the inner load), then ``idx1[idx2[i]]`` (the outer load).
        """
        if not isinstance(expr, str) or "[" not in expr:
            return

        def resolver(n):
            return resolve_object_member(builder, n)

        for start, end, arr, parts in find_array_subscripts(expr, builder.arrays, resolver):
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
    """Mint a fresh SDFG symbol for each distinct inline indirect index
    expression across ``assigns`` (see :func:`indirect_exprs`).  Returns a map
    from the Fortran-style expression (``edge_idx[jc,1]``) to the symbol name.

    Iteration order in the returned dict matters: ``dict`` preserves insertion
    order, and we insert innermost-first so the caller can materialise
    interstate-edge assignments in the same order without forward references.

    Naming: ``<arr>_at<gid>`` -- the prefix carries the source array's
    Fortran name so the SDFG dump shows which load the symbol holds; the
    process-level monotonic ``gid`` disambiguates same-expression-different-
    call-site without us having to normalise the inner expression.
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
    """Install the ``source -> view`` linking memlet for every ``view_alias``
    array that an INTERSTATE-edge indirection assignment reads.

    :func:`collect_indirect` mints ``<arr>_at<gid>`` symbols whose assignments
    ride interstate edges (``emit_cfg``'s ``sym_<sym>`` states).  An interstate
    edge is not a state, so :func:`acc` -- which auto-installs a ``view_alias``'s
    source->view link the first time the view is touched IN a state -- never runs
    for those reads.  The view descriptor then reaches codegen with NO ``views``
    edge, so what it aliases is undefined; DaCe's allocation-lifetime pass
    (which synthesises a placeholder ``AccessNode`` for arrays referenced only by
    interstate-edge free symbols) calls ``get_view_edge`` on that placeholder and
    raises ``KeyError``, since the placeholder is in no state.

    ICON's real ``mo_velocity_advection`` hits this: the inlined
    ``cells2verts_scalar_ri_lib`` / ``rot_vertex_ri_lib`` rebind
    ``iidx => vert_cell_idx`` / ``iblk => vert_cell_blk`` (POINTER locals onto
    TARGET dummies) and then read ``iidx(jv, jb, 1..6)`` purely as inline indirect
    indices -- so the views were never touched from a state.

    Touching each ``view_alias`` source through :func:`acc` HERE -- in ``state``,
    which PRECEDES the ``sym_*`` states -- installs the link and gives the view a
    real AccessNode ahead of every interstate reference.  Order matters: DaCe
    records a state's ``data_nodes()`` before that state's edge-referenced
    placeholders and walks states topologically, so the real node is the FIRST
    recorded instance and ``get_view_edge`` resolves against it.
    """

    def resolver(n):
        return resolve_object_member(builder, n)

    for expr in indirect_syms:
        for _start, _end, arr, _parts in find_array_subscripts(expr, builder.arrays, resolver):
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
    """Render a scalar-target assign's RHS as a DaCe interstate-edge
    expression, lifting EVERY array read to the uniform offset-symbol
    subscript form (``arr[(idx) - offset_arr_d<i>, ...]``).  Used to lift
    the assign onto an interstate edge so the value becomes a live SDFG
    symbol the consuming memlet can index by.

    The bridge emits ``expr`` with bare array names (``(dims * dims) + 1``)
    and a parallel, left-to-right-ordered ``accesses`` list (``dims(1)``,
    ``dims(2)``).  Walk ``expr`` and replace each bare array-name token
    with its subscript form, consuming the read accesses in order, so a
    COMPOUND RHS keeps all its terms.  The previous single-read form
    silently dropped everything past the first read (``k = dims(1)*
    dims(2)+1`` collapsed to ``dims(1)``), making a promoted index/size
    symbol wrong.  Falls back to ``expr`` when the RHS has no array read."""
    reads = [ac for ac in assign_node.accesses if ac.is_read and ac.array_name in builder.arrays]
    expr = assign_node.expr
    # Phantom object-alias scalar members (``p_pat_fn1_comm``) resolve to real
    # SDFG symbols.  Rewrite them so the interstate-edge expression references
    # a registered symbol instead of leaking as a free identifier.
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
            # A name already followed by ``[`` is subscripted -- leave it;
            # only a bare array-name occurrence maps to a read access (in
            # the order the bridge lists them).
            already_subscripted = j < len(expr) and expr[j] == "["
            # Reads only an index nests (``idx(mc)`` in ``i1 = in1(idx(mc))``) have no token of their own: skip them.
            k = next((k for k in range(ri, len(reads)) if reads[k].array_name == tok), None)
            if not already_subscripted and k is not None:
                ac = reads[k]
                ri = k + 1
                # Section-alias dummy (``igkp`` <- ``igk_exx(:, current_k)``):
                # resolve to the SOURCE array + spliced index list so the
                # interstate-edge read references real storage.  The alias has
                # no descriptor / ``offset_<alias>_d<i>`` symbols of its own
                # (``descriptors.py`` skips it), so emitting the bare alias
                # name here leaks ``igkp`` + ``offset_igkp_d0`` as unresolved
                # free symbols.  QE ``init_us_2``'s ``iv = igk_(ig)``
                # value-symbol read, reached after ``add_nlxx_pot`` inlines it.
                eff_name, eff_ac = resolve_section_alias(builder, ac.array_name, ac)
                parts = [
                    _remap_token(_apply_indirect_syms(raw, indirect_syms or {}), iter_map)
                    for raw in (eff_ac.index_exprs or [])
                ]
                out.append(_format_offset_subset(eff_name, parts))
            elif not already_subscripted and sdfg is not None and sdfg_is_len1_array(sdfg, tok):
                # A logical scalar kept as a length-1 Array (inout/out module
                # global like ``kunit`` / ``npool``, or a complex intent(in)):
                # it is a pointer in C, so the code-block expression must read
                # the single element ``tok[0]`` rather than leak the bare
                # pointer (``int* / int*`` compile error).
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
    """In-place substitute every ``<arr>[...]`` substring of ``part`` with
    its minted symbol from ``indirect_syms``.  Recurses through the part
    walker so a part like ``idx2[idx3[i]]`` collapses to whichever
    minted symbol covers it (innermost first, then the outer).
    Returns ``part`` unchanged if no nested indirect appears.
    """
    if not isinstance(part, str) or "[" not in part:
        return part
    changed = True
    out = part
    while changed:
        changed = False
        # One shared leaf scan per pass; restart after each replacement
        # since offsets shift. First interned substring in scan order wins,
        # so an innermost-only match collapses first and the outer (now
        # spelling the symbol) matches on a later pass.
        for start, end, _arr, _parts in iter_bracket_subscripts(out):
            sub = out[start:end]
            if sub in indirect_syms:
                out = out[:start] + indirect_syms[sub] + out[end:]
                changed = True
                break  # restart the scan from the beginning
    return out


def indirect_to_dace(builder: SDFGBuilder, expr: str, iter_map: dict, indirect_syms: dict | None = None) -> str:
    """Convert ``arr[i,j]`` (Fortran 1-based) into the uniform offset-
    symbol DaCe subscript form.  Robust to nested brackets via the
    bracket-balanced walker.

    When ``indirect_syms`` is supplied, every nested ``<inner>[...]``
    substring inside an index part is first replaced by its minted
    symbol -- so ``idx1[idx2[i]]`` becomes ``idx1[(idx2_at2) - offset_idx1_d0]``
    rather than dragging the raw inner ``idx2[i]`` text into the SDFG
    symbolic expression (where DaCe's sympy parser misreads ``[]`` and
    falls back to a function-call shape that the C++ codegen can't
    compile).
    """
    if not isinstance(expr, str) or "[" not in expr:
        return expr

    def resolver(n):
        return resolve_object_member(builder, n)

    matches = list(find_array_subscripts(expr, builder.arrays, resolver))
    # Single full-string match -- the typical inline-indirection shape.
    if len(matches) == 1:
        start, end, arr, parts = matches[0]
        if start == 0 and end == len(expr):
            if indirect_syms:
                parts = [_rewrite_inner_indirects(p, indirect_syms) for p in parts]
            # Section-alias dummy read on an interstate edge: resolve to the
            # source array + spliced dim_map (same gap as
            # ``array_read_to_dace_expr`` -- the alias has no offset symbols).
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
    """Build a memlet subset using the uniform offset-symbol form.

    For every dim of ``array_name``, the resulting subset token is
    ``(<fortran-1-based-expr>) - offset_<arr>_d<i>``  --  the offset symbol
    was declared in ``add_descriptors`` and gets folded by
    ``sdfg.specialize`` at the end of ``build()`` (default value ``1``
    collapses the form to ``expr - 1``).  Indirect-index symbols are
    used in place of the index_expr but otherwise follow the same
    form.

    Constants stay outside the subtraction: ``A(3)`` produces
    ``3 - offset_A_d0`` (sympy folds to ``2`` once specialise runs).

    Arrays not in ``builder.arrays`` (struct members the bridge
    synthesises ad hoc, etc.) fall back to a literal ``- 1`` so the
    memlet still validates  --  this matches the pre-symbolic behaviour
    for those cases and avoids a missing-symbol crash at specialise
    time.
    """
    indirect_syms = indirect_syms or {}
    arr = builder.arrays.get(array_name)
    if access is None:
        return ""
    exprs = list(access.index_exprs) if access.index_exprs else []
    ivars = list(access.index_vars)
    rank = max(len(ivars), len(exprs))

    has_offset_sym = arr is not None
    parts = []
    for dim in range(rank):
        v = ivars[dim] if dim < len(ivars) else ""
        expr = exprs[dim] if dim < len(exprs) else v
        offset_sym = f"offset_{array_name}_d{dim}" if has_offset_sym else "1"

        # Substitute every EMBEDDED indirect access in expr with its interned
        # symbol so a dim like ``(ikidx[je,2,jk,jb] - 1)`` -- arithmetic
        # wrapping an indirect read -- renders as ``(ikidx_at123 - 1)`` and
        # doesn't leak the nested-bracket commas into the memlet subset.  The
        # exact-match early-return below still catches the pure-indirect case
        # (``ikidx[...]`` with no surrounding arithmetic).
        if "[" in expr and indirect_syms:

            def resolver(n):
                return resolve_object_member(builder, n)

            while True:
                replaced = False
                for sub_start, sub_end, _arr, _parts in find_array_subscripts(expr, builder.arrays, resolver):
                    sub = expr[sub_start:sub_end]
                    if sub in indirect_syms:
                        expr = expr[:sub_start] + indirect_syms[sub] + expr[sub_end:]
                        replaced = True
                        break  # positions invalidated; rescan
                if not replaced:
                    break

        # Staged data scalars (see :func:`indirect_exprs`), by whole word.
        expr = _apply_indirect_syms(expr, {k: v for k, v in indirect_syms.items() if "[" not in k})

        # Indirect: substitute the minted symbol that holds the
        # Fortran 1-based runtime value, then offset uniformly.
        if "[" in expr and expr in indirect_syms:
            tok = indirect_syms[expr]
            parts.append(f"({tok}) - {offset_sym}")
            continue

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

        # Bare iter name: remap through iter_map, then offset.
        #
        # ``v`` is the bridge-side ``index_vars[dim]`` value  --
        # produced by ``resolveIndex(idx)`` which returns:
        #   * the loop-iter name for a tracked block-arg iter
        #     (``i``, ``je``, ...); ``iter_map`` folds the SSA rename.
        #   * ``traceToDecl(idx)`` as a fallback for everything
        #     else, including ``fir.load %dgt(%c)`` where ``%dgt``
        #     designates a flattened struct-member array  --  that
        #     trace returns the WHOLE array's name (``ind_indices``
        #     for ``fir.load %ind_indices_decl(%c1)``).
        #
        # The whole-array name is NOT a valid memlet index.  The
        # authoritative form lives on ``index_exprs[dim]`` (``expr``):
        # the bridge has already lifted the load to either a
        # ``__sym_<arr>_<n>`` symbol (constant-indexed read of a
        # read-only array) or to ``<arr>[idx]`` form (which the
        # caller has further folded via the indirect machinery).
        #
        # Defaulting the iter_map fallback to ``expr`` instead of
        # ``v`` keeps tracked iters working (iter_map.get(v, ...)
        # finds them) while letting non-iter v values fall through
        # to the richer ``expr`` rendering.  See the matching
        # ``internPosSymbol`` mutability gate in
        # ``bridge/ast/assigns.cpp``  --  the two together close the
        # ``arr(struct_member(const))`` indirect-index path
        # exercised by ``long_tasklet_test``.
        uid = iter_map.get(v, expr)
        # Shield sympy-reserved bare names (``im``, ``re``, ...) --
        # iter_map doesn't carry them, so the dict lookup returned
        # ``expr`` unchanged.  Without the rewrite, the memlet's
        # sympified subset would see ``sympy.im - Symbol(...)`` ->
        # ``FunctionClass - Symbol`` TypeError.
        uid = _reserved_rewrite(uid)
        parts.append(f"{uid} - {offset_sym}")

    return ", ".join(parts)
