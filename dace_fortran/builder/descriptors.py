# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""SDFG descriptor registration (``add_descriptors``), type mapping, and lazy declaration of synthetic scalars."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import dace
from dace import SDFG

from dace_fortran.builder.access import (
    apply_reserved,
    cc_alias_view_spec,
    element_region,
    element_storage_name,
    is_declared,
    resolve_object_member,
    resolve_object_member_expr,
)
from dace_fortran.builder.records import NodeLike, SyntheticVar, VarLike, global_is_baked_constant, walk_ast

#: The symbol an ``ALLOCATE`` binds for one extent of its array.
_EXTENT_RE = re.compile(r"_d\d+$")

if TYPE_CHECKING:
    from dace_fortran.builder import SDFGBuilder
    from dace_fortran.builder.context import Ctx

#: Pointer-association right-hand side: an identifier or flattened member chain, optionally indexed, with no
#: arithmetic. Tells a ``=>`` rebind lowered as an assign apart from a value store.
_REF_EXPR = re.compile(r"[A-Za-z_]\w*(?:\[[^\]]*\])?\Z")

#: Association naming a component chain (``src % comp1 % comp2``), stored as ``src_comp1_comp2_<member>``.
_MEMBER_REF_EXPR = re.compile(r"[A-Za-z_]\w*(?:\s*%\s*[A-Za-z_]\w*)+(?:\[[^\]]*\])?\Z")

#: Synthetic scalars declared on the emit path, after ``scan_object_aliases`` took the known names. Without this
#: exclusion they look like opaque struct members and their stores are dropped, which no-ops the loop.
_SYNTH_SCALAR_PREFIXES = ("__sc_", "__al_", "__brk_", "__brkc_", "__req_")


def is_character_dtype(dtype: object) -> bool:
    """True for any Fortran ``CHARACTER`` datum. DaCe has no string type and character compares are already folded, so
    :func:`add_descriptors` registers no descriptor (a literal-pool name would also be invalid).
    """
    return str(dtype).startswith("!fir.char")


def is_character_data(builder: SDFGBuilder, name: str) -> bool:
    """True when ``name`` is a ``CHARACTER`` variable. Stores into one are dropped, since there is no container."""
    v = builder.scalars.get(name) or builder.arrays.get(name)
    return v is not None and is_character_dtype(v.dtype)


def _infer_component_aliases(builder: SDFGBuilder) -> dict[str, str]:
    """``phantom prefix -> real prefix`` for pointer objects dissolved by inlining (``p_pat_fn2_send_src_idx`` stored
    under ``p_patch_comm_pat_c_send_src_idx``), when every accessed member matches exactly one real prefix.
    """
    known = set(builder.arrays) | set(builder.scalars) | set(builder.symbols)
    unresolved: set[str] = set()

    for c in walk_ast(builder.ast):
        for ac in c.accesses or []:
            for expr in ac.index_exprs or []:
                if isinstance(expr, str):
                    for m in re.finditer(r"([A-Za-z_]\w*)\[", expr):
                        n = m.group(1)
                        if n not in known and "_" in n:
                            unresolved.add(n)
    if not unresolved:
        return {}

    # For each phantom name, record every possible (prefix, suffix) split.
    prefix_suffixes: dict[str, set[str]] = {}
    for name in unresolved:
        for i, ch in enumerate(name):
            if ch != "_":
                continue
            prefix = name[:i]
            suffix = name[i + 1 :]
            if not prefix or not suffix:
                continue
            prefix_suffixes.setdefault(prefix, set()).add(suffix)

    real_names = set(builder.arrays)
    aliases: dict[str, str] = {}
    for prefix, suffixes in prefix_suffixes.items():
        # A real prefix must supply every suffix the phantom prefix reads.
        candidate_prefixes: set[str] | None = None
        for suffix in suffixes:
            cands = {r[: -(len(suffix) + 1)] for r in real_names if r.endswith("_" + suffix)}
            if candidate_prefixes is None:
                candidate_prefixes = cands
            else:
                candidate_prefixes &= cands
            if not candidate_prefixes:
                break
        if not candidate_prefixes or len(candidate_prefixes) != 1:
            continue
        real_prefix = next(iter(candidate_prefixes))
        # The phantom prefix must not itself host any real arrays.
        if any(r.startswith(prefix + "_") for r in real_names):
            continue
        aliases[prefix] = real_prefix
    return aliases


def _synth_view_alias(src: VarLike, fortran_name: str) -> SyntheticVar:
    """Stand-in VarInfo making ``fortran_name`` a whole-array ``view_alias`` of ``src``."""
    return SyntheticVar(
        fortran_name=fortran_name,
        role="view_alias",
        view_source=src.fortran_name,
        view_subset=[""],
        dtype=src.dtype,
        rank=src.rank,
        shape_symbols=list(src.shape_symbols),
        lower_bounds=list(src.lower_bounds),
        intent=src.intent,
        is_dynamic=src.is_dynamic,
    )


_POINTER_ASSOC_RE = re.compile(r"(?<!\w)([A-Za-z_]\w*)\s*=>\s*([A-Za-z_]\w*(?:\s*%\s*[A-Za-z_]\w*)*)", re.IGNORECASE)


def _pointer_aliases_from_source(builder: SDFGBuilder, source: str) -> dict[str, str]:
    """``alias -> component prefix`` from the pointer associations in the Fortran source, the only unambiguous way to
    recover aliases that inlining dissolved.
    """
    if not source:
        return {}
    # Strip comments and join line continuations to keep the RHS on one line.
    cleaned = re.sub(r"!.*", "", source)
    cleaned = re.sub(r"&\s*\n\s*&?", " ", cleaned)
    out: dict[str, str] = {}
    real_names = set(builder.arrays)
    for left, right in _POINTER_ASSOC_RE.findall(cleaned):
        flat = re.sub(r"\s+", "", right).replace("%", "_")
        # The alias prefix must not host real arrays, else an existing descriptor would be renamed.
        if not any(a.startswith(flat + "_") for a in real_names):
            continue
        if any(a.startswith(left + "_") for a in real_names):
            continue
        out[left] = flat
    return out


def scan_object_aliases(builder: SDFGBuilder) -> None:
    """Collect pointer rebinds of whole derived-type objects (``params_oce => v_params``), which the bridge lowers as
    scalar assigns. Such a store carries no data and would fabricate a descriptor-less AccessNode.

    Fills ``builder.object_aliases`` (``{target: source}``), ``object_alias_defs`` (every target, whose store is
    dropped) and ``object_alias_flat_members`` (``{member: flat name}`` for uniquely flattened members).
    """
    known = set(builder.arrays) | set(builder.scalars) | set(builder.symbols)
    aliases: dict = {}
    defs: set = set()
    non_desc_targets: set = set()

    # A section rebind store may be dropped only if its target is never read.
    read_names: set = set()

    for c in walk_ast(builder.ast):
        for a in c.accesses or []:
            if a.is_read and a.array_name:
                read_names.add(a.array_name)
        if c.reduce_src:
            read_names.add(c.reduce_src)
        for arg in c.call_args or []:
            read_names.add(str(arg).split("[", 1)[0].strip())

    for c in walk_ast(builder.ast):
        if (
            c.kind == "assign"
            and not c.target_is_array
            and c.target not in known
            and not c.target.startswith(_SYNTH_SCALAR_PREFIXES)
        ):
            # A scalar store into an undeclared name may be a write into an unflattened struct member.
            non_desc_targets.add(c.target)
            src = str(c.expr).strip()
            if _REF_EXPR.match(src):
                # A pointer association moves no data.
                defs.add(c.target)
                if src.isidentifier() and src not in known:
                    # ``tgt_obj => src_obj``: member accesses redirect through this edge.
                    aliases[c.target] = src
            elif _MEMBER_REF_EXPR.match(src):
                # Component association (``p_pat_fn2 => p_patch % comm_pat_c``): alias the target to the flattened
                # prefix.
                defs.add(c.target)
                flat_prefix = re.sub(r"\s+", "", src).replace("[", "").replace("]", "").replace("%", "_")
                if any(a.startswith(flat_prefix + "_") for a in builder.arrays):
                    aliases[c.target] = flat_prefix
        elif c.kind == "assign" and not c.target_is_array and c.target in builder.arrays:
            # A section rebind onto a registered companion of another rank (``b_loc_wp => rhs_e(:, jk, :)``) loses its
            # slice and renders a scalar store that fails validation. A rank change means a reshape (a same-rank copy
            # does move data), so drop it, but only if the companion is never read.
            src = str(c.expr).strip()
            if _REF_EXPR.match(src) and c.target not in read_names:
                src_base = src.split("[", 1)[0]
                tgt_v = builder.arrays.get(c.target)
                src_v = builder.arrays.get(src_base)
                if tgt_v is not None and src_v is not None and tgt_v.rank != src_v.rank:
                    defs.add(c.target)

    # Members flattened under exactly one root, so an aliased object without its own companion can borrow it.
    # Ambiguous suffixes are dropped.
    plan = builder.module.get_flatten_plan() or {}
    per_member: dict = {}
    for e in plan.get("entries") or []:
        outer = str(e.get("outer_expr") or "")
        root = outer.split("%", 1)[0].strip()
        if not root:
            continue
        recipe = e.get("recipe") or {}
        for flat in recipe.get("flat_names") or []:
            if flat.startswith(root + "_"):
                per_member.setdefault(flat[len(root) + 1 :], set()).add(flat)
    flat_members = {m: next(iter(s)) for m, s in per_member.items() if len(s) == 1}

    # Must run before ``add_descriptors`` registers symbols: the synthetic views need offset symbols.
    source_aliases = _pointer_aliases_from_source(builder, builder.fortran_source)
    inferred_aliases = _infer_component_aliases(builder)
    all_aliases: dict[str, str] = {**inferred_aliases, **source_aliases}
    aliases.update(all_aliases)

    # Stash the recovered alias tables on ``builder`` so emit-time member
    # resolution (``access.resolve_object_member`` and the expression rewrite
    # helpers) can redirect phantom object-alias members to their real
    # flattened descriptors.
    builder.object_aliases = aliases
    builder.object_alias_defs = defs
    builder.object_alias_flat_members = flat_members

    # Collect every bare identifier token used in the AST so we only synthesise
    # the phantom members that are actually referenced.
    used_tokens: set[str] = set()
    _ident_re = re.compile(r"\b[A-Za-z_]\w*\b")

    for c in walk_ast(builder.ast):
        # Scan every string attribute of the AST node (loop bounds,
        # conditions, expressions, ...) plus nested AccessInfo strings.
        for val in (
            c.kind,
            c.loop_iter,
            c.loop_bound,
            c.loop_lower_expr,
            c.loop_step_expr,
            c.target,
            c.expr,
            c.condition,
            c.callee,
            c.reduce_src,
            c.reduce_wcr,
            c.reduce_identity,
        ):
            used_tokens.update(_ident_re.findall(val))
        for ac in c.accesses or []:
            for expr in ac.index_exprs or []:
                if isinstance(expr, str):
                    used_tokens.update(_ident_re.findall(expr))
            for iv in ac.index_vars or []:
                if isinstance(iv, str):
                    used_tokens.update(_ident_re.findall(iv))
        for arg in c.call_args or []:
            used_tokens.update(_ident_re.findall(str(arg)))

    # Array members of a dissolved alias become ``view_alias`` descriptors. Scalar members resolve at emit time, since
    # AST string attributes are immutable.
    for prefix, real_prefix in all_aliases.items():
        for real_name in list(builder.arrays):
            if not real_name.startswith(real_prefix + "_"):
                continue
            suffix = real_name[len(real_prefix) + 1 :]
            phantom = f"{prefix}_{suffix}"
            if is_declared(builder, phantom):
                continue
            if phantom not in used_tokens:
                continue
            builder.arrays[phantom] = _synth_view_alias(builder.arrays[real_name], phantom)

    # Plain stores into OPAQUE struct members (``this % is_const = 0``) have no descriptor either. An opaque struct
    # shows as a prefix shared by two or more such sinks. A lone missing name forms no cluster, so a missing numeric
    # descriptor still surfaces.
    sinks = {t for t in non_desc_targets if "_" in t and resolve_object_member(builder, t) is None}
    prefix_sinks: dict = {}
    for t in sinks:
        parts = t.split("_")
        for i in range(1, len(parts)):
            prefix = "_".join(parts[:i])
            # A prefix of only underscores is no struct root and would cluster unrelated ``__`` names.
            if prefix.strip("_") and prefix not in known:
                prefix_sinks.setdefault(prefix, set()).add(t)
    opaque_owners = {p for p, members in prefix_sinks.items() if len(members) > 1}
    for t in sinks:
        if any(t == owner or t.startswith(owner + "_") for owner in opaque_owners):
            defs.add(t)


DTYPE = {
    "float64": dace.float64,
    "float32": dace.float32,
    "int8": dace.int8,
    "int16": dace.int16,
    "int32": dace.int32,
    "int64": dace.int64,
    # MLIR ``index`` backs extents and ``cap_`` symbols: an integer.
    "index": dace.int64,
    "bool": dace.bool_,
    # LOGICAL(KIND=1/2/4/8): the caller's storage, read as ``!= 0`` (see ``dtypeName`` in bridge/trace_utils.h).
    "uint8": dace.uint8,
    "uint16": dace.uint16,
    "uint32": dace.uint32,
    "uint64": dace.uint64,
    "float16": dace.float16,
    "complex64": dace.complex64,
    "complex128": dace.complex128,
}


def dt(s: str) -> dace.typeclass:
    """Map a Fortran type string to its DaCe ``typeclass`` (unknown strings raise)."""
    # An assumed-length CHARACTER dummy retains only its first byte for the
    # stripped character-runtime plumbing; character data itself is not modelled.
    if s.startswith("!fir.boxchar<"):
        return cast(dace.typeclass, DTYPE["uint8"])
    # ``dace.float64`` & co. are declared as array classes for annotations; at runtime they are typeclasses.
    try:
        return cast(dace.typeclass, DTYPE[s])
    except KeyError:
        raise NotImplementedError(f"unsupported Fortran dtype {s!r}: no DaCe typeclass mapping") from None


def sdfg_name(builder: SDFGBuilder) -> str:
    """SDFG name, hence ``.so`` name, from the entry procedure, else the first ``_QF<proc>`` name, else ``sdfg``.
    External callees link against it.
    """
    entry = builder.entry
    if entry:
        proc = entry.rsplit("P", 1)[-1] if "P" in entry else entry
        if proc:
            return proc
    for v in builder.arrays.values():
        mn = v.mangled_name
        if "_QF" in mn and "E" in mn:
            return mn.split("_QF")[1].split("E")[0]
    return "sdfg"


def _fortran_strides(dims: Sequence[Any]) -> list[Any]:
    """Column-major strides of ``dims``, since DaCe's C-order default would mis-index Fortran-order inputs."""
    strides = []
    acc = 1
    for d in dims:
        strides.append(acc)
        acc = acc * d
    return strides


def _is_expr(s: str) -> bool:
    """A closed-form extent (``max((endcol - startcol) + 1, 0)``): a bare symbol or literal has no operator."""
    return any(c in s for c in "+-*/()")


def _written_after_allocate(nodes: Sequence[NodeLike]) -> dict[str, set[str]]:
    """``{extent: names}`` for every ``<arr>_d<i>`` an ``ALLOCATE`` binds: the names written after it in program order,
    or anywhere in a loop around it."""
    after: dict[str, set[str]] = {}

    def walk(children: Sequence[NodeLike]) -> tuple[set[str], set[str]]:
        written: set[str] = set()
        bound: set[str] = set()
        for c in children:
            names = {str(a).split("[", 1)[0].strip() for a in c.call_args or []} | {c.target, c.loop_iter}
            for later in after.values():
                later |= names
            if c.kind == "assign" and _EXTENT_RE.search(c.target):
                after.setdefault(c.target, set())
                bound.add(c.target)
            inner_written, inner_bound = walk([*c.children, *c.else_children])
            if c.kind in ("loop", "while"):
                for extent in inner_bound:
                    after[extent] |= names | inner_written
            written |= names | inner_written
            bound |= inner_bound
        return written, bound

    walk(nodes)
    return after


def add_descriptors(builder: SDFGBuilder, sdfg: SDFG) -> None:
    """Add the symbols, arrays and scalars of ``builder``'s variable dicts to ``sdfg``. A local scalar is a transient
    ``Scalar``, an output a length-1 ``Array`` (writable buffer), an input a non-transient ``Scalar``.
    """
    # Whole-derived-type-OBJECT pointer rebinds (``params_oce => v_params``,
    # ``this % patch_3d => patch_3d``): collect the alias edges + the flattened
    # member index so member accesses on an aliased object resolve to the real
    # source descriptor and the (data-less) rebind stores are dropped at emit.
    scan_object_aliases(builder)

    # Named Fortran symbols (nproma, nlev, ...).
    for v in builder.symbols.values():
        sdfg.add_symbol(v.fortran_name, dt(v.dtype))

    # Deferred ``ptr => derived%pointer_member`` rebinds left as plain transients (ICON ``iplev => ...%pg_vertidx``):
    # FlattenStructs skips pointer members, so the target gets an unbindable ``iplev_d0`` extent and the copy overruns.
    # Inherit the source's extents. Only single-source targets with all-``?`` dims qualify.
    #
    # A ``?`` dim (an arith-derived extent) becomes ``<arr>_d<dim>``. ``v.shape_symbols`` is a fresh copy on every
    # read, so the rewritten lists live in a dict.
    rebind_srcs: dict = {}

    for c in walk_ast(builder.ast):
        # Only a pointer association (``target_is_array`` False) inherits the shape. A real array copy writes a
        # caller-bound array whose own extents are used elsewhere.
        if c.kind == "assign" and not c.target_is_array and c.target in builder.arrays:
            src = str(c.expr).strip()
            if src.isidentifier() and src in builder.arrays:
                rebind_srcs.setdefault(c.target, set()).add(src)
    ptr_rebind_src = {t: next(iter(s)) for t, s in rebind_srcs.items() if len(s) == 1}

    shape_syms = {}
    resized = _written_after_allocate(builder.ast)
    for v in builder.arrays.values():
        syms = list(v.shape_symbols)
        # A whole-array rebind view of the SAME rank has the source's shape. A rank-reinterpreting view keeps its own.
        if (
            v.role == "view_alias"
            and list(v.view_subset) == [""]
            and v.view_source in builder.arrays
            and len(syms) == len(builder.arrays[v.view_source].shape_symbols)
        ):
            syms = list(builder.arrays[v.view_source].shape_symbols)
        # A deferred non-view rebind target (every dim a placeholder) inherits the source's shape, see above.
        elif (
            v.fortran_name in ptr_rebind_src
            and all(s in ("?", f"{v.fortran_name}_d{i}") for i, s in enumerate(syms))
            and len(syms) == len(builder.arrays[ptr_rebind_src[v.fortran_name]].shape_symbols)
        ):
            syms = list(builder.arrays[ptr_rebind_src[v.fortran_name]].shape_symbols)
        # Section view whose full ``:`` dim did not render in the bridge: the
        # view dim spans the whole source dim, so take the source's extent.
        if v.role == "view_alias" and ":" in syms and v.view_source in builder.arrays:
            src_syms = builder.arrays[v.view_source].shape_symbols
            source_dim_indices = [i for i, sub in enumerate(v.view_subset) if ":" in sub]
            src_ext = [f"{v.view_source}_d{i}" if s == "?" else s for i, s in enumerate(src_syms)]
            syms = [src_ext[source_dim_indices[d]] if s == ":" else s for d, s in enumerate(syms)]
        for dim, s in enumerate(syms):
            if s == "?":
                syms[dim] = f"{v.fortran_name}_d{dim}"
        # Phantom object-alias members can appear in extent symbols.
        syms = [resolve_object_member_expr(builder, str(s)) for s in syms]
        # Fortran fixes an extent at the ALLOCATE: one whose variables change later is the value bound there.
        for d, s in enumerate(syms):
            extent = f"{v.fortran_name}_d{d}"
            if extent in resized and resized[extent] & {
                str(x) for x in dace.symbolic.pystr_to_symbolic(s).free_symbols
            }:
                syms[d] = extent
        shape_syms[v.fortran_name] = syms
        # An inlined ``SIZE(arr, i+1)`` mints ``<name>_d<i>`` even when the extent is concrete. Bind it to the declared
        # extent, else it leaks as a free symbol. Deferred dims keep their own.
        for i, ext in enumerate(syms):
            syn = f"{v.fortran_name}_d{i}"
            # A section dummy's extent is the section's, often a literal (``f_in(:, 1:1)``) or a closed form.
            if ext in (syn, "?") or (not ext.isidentifier() and v.role not in ("section_alias", "view_alias")):
                continue
            builder.extent_aliases[syn] = resolve_object_member_expr(builder, str(ext))

    # Literal dims need no symbol, and ``_dim`` declares the names inside an expression.
    known = {v.fortran_name for v in builder.variables}
    for v in builder.arrays.values():
        for s in shape_syms[v.fortran_name]:
            if s.lstrip("-").isdigit() or _is_expr(s):
                continue
            if s not in known and s not in sdfg.symbols:
                sdfg.add_symbol(s, dace.int64)

    def _dim(s: str) -> Any:
        if s.lstrip("-").isdigit():
            return int(s)
        if not _is_expr(s):
            return dace.symbol(s)
        extent = dace.symbolic.pystr_to_symbolic(apply_reserved(s))
        # DaCe declares a dimension that is a symbol, but no name inside an expression. Such a name is a symbol with the
        # scalar's own type: the scalars below then skip it (QE's ``ylmk0(ngms, lmaxq * lmaxq)``).
        for name in sorted(str(x) for x in extent.free_symbols):
            if name not in sdfg.symbols and name not in builder.arrays:
                scalar = builder.scalars.get(name)
                sdfg.add_symbol(name, dt(scalar.dtype) if scalar else dace.int64)
        return extent

    # DaCe rejects dotted names (flang temporaries like ``.tmp.arrayctor``). Accesses use the source names.
    def _is_flang_internal(nm: str) -> bool:
        return nm.startswith(".")

    # ``offset_<arr>_d<i>`` is subtracted from each Fortran index. Filled here, before any memlet references it.
    # ``None`` leaves the symbol free.
    def _offset_value(s: str) -> int | str | None:
        s = s.strip()
        if s.startswith("?") or not s:
            # Left free on purpose: the caller's ALLOCATE sets this bound (ICON ``end_block(min_rl:)``).
            return None
        if s.lstrip("-").isdigit():
            return int(s)
        # A symbolic bound passes through only if all its names are declared, else the offset stays free.
        names = re.findall(r"[A-Za-z_]\w*", s)
        return s if names and all(n in sdfg.symbols or n in ("max", "min") for n in names) else None

    storage_views: dict[str, SyntheticVar] = {}
    whole_view_offsets: dict[str, str] = {}
    for v in builder.arrays.values():
        if _is_flang_internal(v.fortran_name) or is_character_dtype(v.dtype):
            continue
        if v.fortran_name in builder.complex_component_aliases:
            # ``REAL(2,N)`` alias of a COMPLEX element (QE ``qg`` <- ``qgm(1,ijh)``): a same-dtype COMPLEX view without
            # the size-2 axis, since a float view of complex data is invalid. ``qg(c, i)`` lowers to ``.real()`` /
            # ``.imag()``.
            spec = cc_alias_view_spec(builder, v.fortran_name)
            vdims = [_dim(s) for s in spec.shape]
            sdfg.add_view(
                v.fortran_name,
                shape=vdims,
                dtype=dt(spec.dtype),
                strides=_fortran_strides(vdims) if len(vdims) > 1 else [1],
            )
            for d in range(len(vdims)):
                sym_name = f"offset_{v.fortran_name}_d{d}"
                if sym_name not in sdfg.symbols:
                    sdfg.add_symbol(sym_name, dace.int64)
                lb = spec.lower_bounds[d] if d < len(spec.lower_bounds) else "1"
                builder.offset_values[sym_name] = _offset_value(lb)
            continue
        if v.role == "section_alias":
            # Trivial section slices have no descriptor: accesses are rewritten to the source array.
            continue
        dims = [_dim(s) for s in shape_syms[v.fortran_name]]
        if v.bounds_remap_view:
            # Bounds-remap pointer assignment (``MarkBoundsRemapViews.cpp``): a View of the contiguous parent storage. A
            # same-rank remap is a flat 1-D view. A rank-changing one (``p(1:M, 1:K) => arr1d``) takes the pointer's
            # shape with column-major strides. The column offset into the parent is on the linking memlet.
            same_rank = len(dims) == 1
            if same_rank:
                extent_str = v.bounds_remap_total_extent
                if not extent_str:
                    extent_str = f"{v.fortran_name}_total_extent_d0"
                    if extent_str not in sdfg.symbols:
                        sdfg.add_symbol(extent_str, dace.int64)
                sdfg.add_view(
                    v.fortran_name,
                    shape=[dace.symbolic.pystr_to_symbolic(extent_str)],
                    dtype=dt(v.dtype),
                    strides=[1],
                )
            else:
                sdfg.add_view(v.fortran_name, shape=dims, dtype=dt(v.dtype), strides=_fortran_strides(dims))
        elif v.role == "view_alias":
            # View of ``v.view_source``: strides are the source's column-major strides times each surviving section
            # dim's triplet stride. The linking memlets added by ``acc`` select the slab.
            src_v = builder.arrays.get(v.view_source)
            src_dims = shape_syms.get(v.view_source) if src_v is not None else None
            src_strides = _fortran_strides([_dim(s) for s in src_dims]) if src_dims else None
            view_strides: list[Any] = []
            # The bridge keeps the unstrided extent: the elements of a strided section dimension, by view dimension.
            section_extents = {}
            # An empty ``view_subset`` entry marks a whole-array rank reinterpretation (``tv(N)`` seen as
            # ``tv(5,M,K)``): column-major over the view's own shape.
            if len(v.view_subset) == 1 and v.view_subset[0] == "" and len(dims) >= 1:
                view_strides = _fortran_strides(dims) if len(dims) > 1 else [1]
            elif src_strides is not None and len(v.view_subset) == len(src_strides):
                for src_d, sub in enumerate(v.view_subset):
                    if ":" not in sub:
                        continue  # scalar dim  --  drops out of the view
                    lo, hi, *step = sub.split(":")
                    sec_stride = dace.symbolic.pystr_to_symbolic(step[0]) if step else 1
                    if step:
                        section_extents[len(view_strides)] = dace.symbolic.pystr_to_symbolic(
                            f"int_floor(({hi}) - ({lo}) - 1 + {sec_stride}, {sec_stride})"
                        )
                    view_strides.append(src_strides[src_d] * sec_stride)
            element_actual = (
                src_dims is not None
                and len(v.view_subset) == len(src_dims)
                and all(sub and ":" not in sub for sub in v.view_subset)
            )
            # An array element as actual: the dummy takes the storage from there on, column-major over its own shape.
            # A flattening ``fir.convert`` yields more strides than the view has dims. The section is then contiguous.
            if len(view_strides) != len(dims):
                view_strides = _fortran_strides(dims) if element_actual and len(dims) > 1 else [1] * len(dims)
            else:
                dims = [section_extents.get(d, extent) for d, extent in enumerate(dims)]
            # An assumed-size dummy takes its last extent from what the actual's storage leaves.
            last = len(dims) - 1
            if (
                src_dims
                and (v.view_subset == [""] or element_actual)
                and last >= 0
                and str(dims[last]) == f"{v.fortran_name}_d{last}"
            ):
                remaining = " * ".join(f"({d})" for d in src_dims)
                if element_actual:
                    strides = _fortran_strides([_dim(s) for s in src_dims])
                    remaining += "".join(
                        f" - ({sub}) * ({stride})" for sub, stride in zip(v.view_subset, strides, strict=True)
                    )
                total = dace.symbolic.pystr_to_symbolic(remaining)
                leading = dace.symbolic.pystr_to_symbolic(" * ".join(f"({d})" for d in dims[:last]) or "1")
                dims[last] = dace.symbolic.int_floor(total, leading) if last else total
            sdfg.add_view(
                v.fortran_name,
                shape=dims,
                dtype=dt(v.dtype),
                strides=view_strides or None,
            )
            # No subset of the source names the elements from inside a column on. A rank-1 view of the whole source
            # does: the link from it is exact, and the one from the source covers everything.
            if element_actual and src_dims:
                source = [_dim(s) for s in src_dims]
                if element_region(v.view_subset, source, math.prod(dims)) is None:
                    storage = element_storage_name(v.fortran_name)
                    sdfg.add_view(storage, shape=[math.prod(source)], dtype=dt(v.dtype), strides=[1])
                    storage_views[storage] = _synth_view_alias(builder.arrays[v.view_source], storage)
                    shape_syms[storage] = [str(math.prod(source))]
        else:
            # A length-1 transient becomes a Scalar, which DaCe transformations handle better. A caller's length-1
            # argument stays an Array (pointer ABI). Baked constants are transient, other intent-less globals are
            # kwargs.
            transient = v.intent == "" and global_is_baked_constant(v)
            # An inlined dummy bound to an unrepresentable struct-component section is internal data: a read-only
            # transient, not a required argument.
            if v.unbindable_section:
                transient = True
            # A global the kernel allocates and frees within the call is scratch the kernel owns (QE's qgm): the
            # binding could not size it, as only the kernel computes its extent.
            if v.kernel_scoped_alloc:
                transient = True
            is_length_one = len(dims) == 1 and dims[0] == 1
            if transient and is_length_one:
                sdfg.add_scalar(v.fortran_name, dtype=dt(v.dtype), transient=True)
            else:
                sdfg.add_array(
                    v.fortran_name,
                    shape=dims,
                    dtype=dt(v.dtype),
                    transient=transient,
                    strides=_fortran_strides(dims) if len(dims) > 1 else None,
                )
        # Sized by the array's rank, ``v.lower_bounds`` may be shorter.
        rank = len(dims)
        for d in range(rank):
            sym_name = f"offset_{v.fortran_name}_d{d}"
            if sym_name not in sdfg.symbols:
                sdfg.add_symbol(sym_name, dace.int64)
            if v.bounds_remap_view:
                # A view's offset is its remap lower bound. The source column offset lives in the linking memlet.
                # Unknown bounds stay free, since baking 1 would misindex.
                lb = v.lower_bounds[d] if d < len(v.lower_bounds) else "?"
                builder.offset_values[sym_name] = _offset_value(lb)
                continue
            # A dim without a known bound is not known to be 1-based: keep it free.
            lb = v.lower_bounds[d] if d < len(v.lower_bounds) else "?"
            offset = _offset_value(lb)
            if offset is None and v.role == "view_alias" and v.view_subset == [""]:
                whole_view_offsets[sym_name] = f"offset_{v.view_source}_d{d}"
            builder.offset_values[sym_name] = offset

    # Whole-array ``p => a`` takes a's bounds: ICON's ``p_pat => p_patch % comm_pat_e`` left free bound the alias's
    # offset to 0 and shifted every ``pelist_recv(np)`` read by one. After the loop, when the source's bound is known:
    # a constant one has no symbol left for the alias to name.
    for sym_name, source_offset in whole_view_offsets.items():
        source_bound = builder.offset_values.get(source_offset)
        if source_bound is None and source_offset not in sdfg.symbols:
            sdfg.add_symbol(source_offset, dace.int64)
        builder.offset_values[sym_name] = source_offset if source_bound is None else source_bound

    builder.arrays.update(storage_views)

    # Targets of a scalar pointer rebind must be length-1 arrays: a View only aliases an Array, and a ``Scalar`` source
    # is ``const`` in codegen.
    scalar_view_sources = {
        a.view_source for a in builder.arrays.values() if a.role == "view_alias" and a.view_source in builder.scalars
    }
    for v in builder.scalars.values():
        # A polymorphic object has no value descriptor; only its flattened
        # numeric members participate in the SDFG.
        if _is_flang_internal(v.fortran_name) or is_character_dtype(v.dtype) or v.dtype.startswith("!fir.class<"):
            continue
        if v.fortran_name in scalar_view_sources and v.fortran_name not in sdfg.arrays:
            # length-1 Array view source (see note above).  Local target ->
            # transient; a dummy target keeps the caller-visible buffer.
            sdfg.add_array(v.fortran_name, shape=(1,), dtype=dt(v.dtype), transient=(v.intent == ""))
            continue
        # Inlining can surface one name in several roles (graupel ``qs``: entry array and scalar dummy of pure
        # functions). The array or symbol already holds the storage, and a second add would raise.
        if v.fortran_name in sdfg.arrays or v.fortran_name in sdfg.symbols:
            continue
        if v.intent == "":
            # No zero-init: the local is uninitialised in Fortran too, and masking gcc's ``-Wmaybe-uninitialized`` would
            # hide real source bugs.
            sdfg.add_scalar(v.fortran_name, dtype=dt(v.dtype), transient=True)
        elif v.intent in ("out", "inout"):
            # A scalar output needs a caller-owned buffer, by value the update would be lost.
            sdfg.add_array(v.fortran_name, shape=(1,), dtype=dt(v.dtype), transient=False)
        elif v.dtype in ("complex64", "complex128"):
            # Complex scalar inputs become length-1 Arrays: DaCe's ``as_ctypes`` maps complex to real ctypes and drops
            # the imaginary part.
            sdfg.add_array(v.fortran_name, shape=(1,), dtype=dt(v.dtype), transient=False)
        else:
            # By-value input: a true Scalar.
            sdfg.add_scalar(v.fortran_name, dtype=dt(v.dtype), transient=False)


def declare_synth_array(builder: SDFGBuilder, name: str, shape: Sequence[Any], dtype: str, ctx: Ctx) -> None:
    """Register a bridge-synthesised transient array. ``shape`` holds integer literals, symbol names or expressions.
    No-op if ``name`` exists.
    """
    if name in ctx.sdfg.arrays:
        return
    dims = []
    for s in shape:
        if isinstance(s, int):
            dims.append(s)
            continue
        s_str = str(s).strip()
        if s_str.lstrip("-").isdigit():
            dims.append(int(s_str))
            continue
        # A compound expression is parsed, so its leaf names get registered instead of the whole string.
        if _is_expr(s_str):
            sym_expr = dace.symbolic.pystr_to_symbolic(s_str)
            for leaf in sym_expr.free_symbols:
                leaf_name = str(leaf)
                if leaf_name not in ctx.sdfg.symbols:
                    ctx.sdfg.add_symbol(leaf_name, dace.int64)
            dims.append(sym_expr)
            continue
        if s_str not in ctx.sdfg.symbols:
            ctx.sdfg.add_symbol(s_str, dace.int64)
        dims.append(dace.symbol(s_str))
    # Column-major like the declared arrays, so library nodes write the layout their readers expect.
    strides = _fortran_strides(dims) if len(dims) > 1 else None
    # Length-1 synthesised transient -> Scalar (same rule as the
    # outer add_descriptors path).  Better DaCe-pass compatibility.
    if len(dims) == 1 and dims[0] == 1:
        ctx.sdfg.add_scalar(name, dtype=dt(dtype), transient=True)
    else:
        ctx.sdfg.add_array(name, shape=dims, dtype=dt(dtype), transient=True, strides=strides)
    # Mirror the entry into ``builder.arrays`` so subsequent emit_assign
    # / emit_libcall calls find it via the existing arrays-dict lookups.
    builder.arrays[name] = SyntheticVar(
        fortran_name=name,
        dtype=dtype,
        rank=len(shape),
        role="array",
        shape_symbols=[str(s) for s in shape],
        lower_bounds=["1"] * len(shape),
    )
    # Per-axis offset symbols + values (always 1 for bridge-synthesised
    # transients  --  they're allocated fresh with Fortran's default lb).
    for d in range(len(shape)):
        sym_name = f"offset_{name}_d{d}"
        if sym_name not in ctx.sdfg.symbols:
            ctx.sdfg.add_symbol(sym_name, dace.int64)
        builder.offset_values[sym_name] = 1


def auto_declare_synth(builder: SDFGBuilder, name: str, ctx: Ctx) -> None:
    """Declare a synthetic scalar: ``__sc_N`` (``scf.if`` results) and ``__al_N`` (scratch counters) of the bridge's
    scf.while walker, ``__req_N`` of an ALLOCATE guard.
    """
    if name in builder.scalars or name in builder.symbols:
        return
    if not name.startswith(_SYNTH_SCALAR_PREFIXES):
        return
    # ``__al_N`` is a loop counter decremented on an interstate edge, ``__brk_N`` a pure-scalar break snapshot, and
    # ``__req_N`` a value a guard tasklet reads, so they are symbols.
    is_sym = name.startswith(("__brk_", "__al_", "__req_"))
    # ``__brkc_N`` is written by a tasklet, so it is a scalar transient.
    dtype = "int64" if name.startswith("__req_") else "int32"
    v = SyntheticVar(fortran_name=name, dtype=dtype, role="symbol" if is_sym else "scalar")
    if is_sym:
        builder.symbols[name] = v
        if name not in ctx.sdfg.symbols:
            ctx.sdfg.add_symbol(name, getattr(dace, dtype))
    else:
        builder.scalars[name] = v
        if name not in ctx.sdfg.arrays:
            ctx.sdfg.add_scalar(name, dtype=dace.int32, transient=True)
