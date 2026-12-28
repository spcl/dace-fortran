# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""SDFG descriptor registration + type mapping + synthetic-scalar lazy decl.

``add_descriptors`` is called once from ``SDFGBuilder.build()`` to register
symbols, arrays, and scalars on the fresh SDFG.  ``auto_declare_synth``
runs on-demand from the emit path when the bridge introduces synthetic
scalars (``__sc_N`` / ``__al_N``) that weren't in the original variable
classification.
"""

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
    resolve_object_member,
    resolve_object_member_expr,
)
from dace_fortran.builder.records import NodeLike, SyntheticVar, VarLike, global_is_baked_constant

#: The symbol an ``ALLOCATE`` binds for one extent of its array.
_EXTENT_RE = re.compile(r"_d\d+$")

if TYPE_CHECKING:
    from dace_fortran.builder import SDFGBuilder
    from dace_fortran.builder.context import Ctx

#: A pointer-ASSOCIATION right-hand side: a bare identifier or a flattened
#: member chain (``patch_2d % edges % in_domain`` -> ``patch_2d_edges_in_domain``),
#: optionally whole-array-indexed (``p_patch_2d(1)`` -> ``p_patch_2d[1]``).  It
#: carries NO arithmetic -- an arithmetic RHS is a data assignment, not a
#: ``=>`` rebind.  Used to tell an object/pointer rebind store apart from a
#: value store when the bridge lowered ``obj_ptr => src`` as a plain assign.
_REF_EXPR = re.compile(r"[A-Za-z_]\w*(?:\[[^\]]*\])?\Z")

#: Pointer-association right-hand side that names a derived-type component
#: chain (``obj_ptr => src % comp1 % comp2``).  The bridge lowers the
#: association as a plain scalar assign, but the flattened storage for the
#: component's members lives under ``src_comp1_comp2_<member>``.
_MEMBER_REF_EXPR = re.compile(r"[A-Za-z_]\w*(?:\s*%\s*[A-Za-z_]\w*)+(?:\[[^\]]*\])?\Z")

#: Reserved names the bridge's faithful scf.while walker mints and
#: ``auto_declare_synth`` lazily registers as REAL SDFG scalars / symbols
#: (``__sc_N`` scf.if results, ``__al_N`` scratch counters, ``__brk_N`` /
#: ``__brkc_N`` break-continuation snapshots).  Because they are declared on
#: the emit path -- AFTER ``scan_object_aliases`` snapshots the known
#: names -- they would otherwise look like descriptor-less scalar sinks and be
#: mis-swept into the opaque-struct-member alias set (two ``__brk_N`` / ``__sc_N``
#: share a ``__brk`` / ``__sc`` prefix, tripping the >=2-sink opaque-owner
#: heuristic), which drops their store and no-ops the loop.  Not Fortran-derived
#: flat member names (those never start with ``__``), so excluding them narrows
#: the alias heuristic to its real domain rather than special-casing.
_SYNTH_SCALAR_PREFIXES = ("__sc_", "__al_", "__brk_", "__brkc_", "__req_")


def _is_synth_scalar(name: str) -> bool:
    """True for a bridge-minted synthetic scalar / symbol (see
    :data:`_SYNTH_SCALAR_PREFIXES`), lazily declared by ``auto_declare_synth``."""
    return name.startswith(_SYNTH_SCALAR_PREFIXES)


def is_character_dtype(dtype: object) -> bool:
    """True for any Fortran ``CHARACTER`` datum (``!fir.char<...>``): a local
    string, a named constant, or a flang literal-pool entry.

    DaCe has no string data type and character data is outside the bridge's
    numerical contract (``hlfir-strip-character-runtime`` folds the compares),
    so :func:`add_descriptors` registers no descriptor for it.  Registering one
    would also mint invalid array names -- a literal-pool entry is keyed by its
    hex-encoded contents (``747874`` for ``txt``), which starts with a digit.
    """
    return str(dtype).startswith("!fir.char")


def is_character_data(builder: SDFGBuilder, name: str) -> bool:
    """True when ``name`` is a bridge variable of ``CHARACTER`` type, i.e. one
    :func:`add_descriptors` deliberately left without an SDFG descriptor.

    The emit path mirrors that refusal (``emit_assign`` drops the store): a
    store into character data has no container to land in, and emitting it
    fabricates an AccessNode whose ``data`` resolves to nothing -- an invalid
    SDFG.  QE's ``xclib_dft_is`` (``cwhat(i:i) = capital(what(i:i))``) is the
    pattern: it left ``Cupper`` / ``capital`` / ``cwhat`` nodes behind.  No
    numeric value depends on the store -- ``hlfir-strip-character-runtime`` has
    already folded every compare that reads the string.
    """
    v = builder.scalars.get(name) or builder.arrays.get(name)
    return v is not None and is_character_dtype(v.dtype)


def _infer_component_aliases(builder: SDFGBuilder) -> dict[str, str]:
    """Recover pointer-object aliases the bridge inlining chain dissolved.

    When Fortran source contains ``p_pat_fn2 => p_patch % comm_pat_c``,
    the inlined HLFIR no longer exposes a single association node: the
    pointer object's member accesses surface as bare array names such as
    ``p_pat_fn2_send_src_idx`` that have NO descriptor, while the real
    flattened storage lives under ``p_patch_comm_pat_c_send_src_idx``.

    This pass looks for such phantom prefixes by comparing the suffixes
    of unresolved array subscripts against the registered arrays.  When
    every member accessed through a phantom prefix has a matching member
    under exactly one real prefix, we treat the phantom prefix as an
    alias of that real prefix.

    Returns ``prefix -> real_prefix``.
    """
    known = set(builder.arrays) | set(builder.scalars) | set(builder.symbols)
    unresolved: set[str] = set()

    def walk(nodes: Sequence[NodeLike]) -> None:
        for c in nodes:
            for ac in c.accesses or []:
                for expr in ac.index_exprs or []:
                    if isinstance(expr, str):
                        for m in re.finditer(r"([A-Za-z_]\w*)\[", expr):
                            n = m.group(1)
                            if n not in known and "_" in n:
                                unresolved.add(n)
            walk(c.children)
            walk(c.else_children)

    walk(builder.ast)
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
        if not suffixes:
            continue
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
    """Build a stand-in VarInfo for a phantom pointer-component array.

    The real storage descriptor is ``src`` (already in ``builder.arrays``);
    the phantom name ``fortran_name`` becomes a whole-array ``view_alias``
    pointing at it.  Only the fields actually consulted by
    ``add_descriptors`` and ``access.py`` are populated.
    """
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
    """Parse the original Fortran source for pointer-association statements.

    The bridge's inlining pass dissolves object aliases such as
    ``p_pat_fn2 => p_patch % comm_pat_c``; recovering them from the source
    is the only unambiguous way to map the phantom prefix
    ``p_pat_fn2`` to the real flattened component prefix
    ``p_patch_comm_pat_c``.  Inline comments and ``&`` line continuations
    are stripped before matching.
    """
    if not source:
        return {}
    # Strip comments and join line continuations to keep the RHS on one line.
    cleaned = re.sub(r"!.*", "", source)
    cleaned = re.sub(r"&\s*\n\s*&?", " ", cleaned)
    out: dict[str, str] = {}
    real_names = set(builder.arrays)
    for left, right in _POINTER_ASSOC_RE.findall(cleaned):
        left = left.strip()
        right = right.strip()
        if not left or not right:
            continue
        # Only component-chain or bare identifier RHS; arithmetic indicates
        # a data assignment, not a pointer association.
        if any(op in right for op in "+-*/()"):
            continue
        flat = re.sub(r"\s+", "", right).replace("%", "_")
        if not flat.isidentifier():
            continue
        # The alias must be useful: real arrays live under the flattened
        # component prefix, and the alias prefix must not itself host real
        # arrays (otherwise we would be renaming an existing descriptor).
        if not any(a.startswith(flat + "_") for a in real_names):
            continue
        if any(a.startswith(left + "_") for a in real_names):
            continue
        out[left] = flat
    return out


def scan_object_aliases(builder: SDFGBuilder) -> None:
    """Collect whole-derived-type-OBJECT pointer rebinds (``obj_ptr => src_obj``)
    the bridge lowered as plain scalar ``assign`` nodes.

    The target of such a rebind is a ``TYPE(...), POINTER`` object, not numeric
    data, so it misses every array/view tag: it is absent from
    ``builder.arrays`` / ``builder.scalars`` / ``builder.symbols`` and its RHS is
    a bare reference (``params_oce => v_params``, ``this % patch_3d => patch_3d``,
    ``edges_in_domain => patch_2d % edges % in_domain``).  Emitting the store as a
    tasklet would fabricate a descriptor-less AccessNode that later crashes
    ``read_and_write_sets`` / ``prune_unused_arrays``.

    Three products land on ``builder``:

    * ``object_aliases``  --  ``{tgt_obj: src_obj}`` for the WHOLE-object rebinds
      whose RHS is a bare identifier, resolved transitively at access time
      (``params_oce -> v_params``).
    * ``object_alias_defs``  --  every rebind-store target name; the store itself
      carries no SDFG data, so ``emit_scalar_assign`` returns early for these.
    * ``object_alias_flat_members``  --  ``{member_suffix: flat_name}`` for the
      UNIQUELY flattened struct members (from the bridge flatten plan), so a
      member access on an aliased object whose own flat companion was never
      materialised (``params_oce % a_veloc_v`` -> ``v_params % a_veloc_v``, which
      has no descriptor) resolves to the real flattened storage of the SAME
      derived type (``p_phys_param_a_veloc_v``).
    """
    known = set(builder.arrays) | set(builder.scalars) | set(builder.symbols)
    aliases: dict = {}
    defs: set = set()
    non_desc_targets: set = set()

    # Names READ anywhere in the AST (any is_read access, a reduction / copy
    # source, or a call argument).  A section-RHS pointer-rebind store may be
    # dropped only when its target companion is never read -- a rebind whose
    # reads DO depend on the store's data must survive.  Collected once up front
    # so the rebind classifier below is O(1).
    read_names: set = set()

    def collect_reads(nodes: Sequence[NodeLike]) -> None:
        for c in nodes:
            for a in c.accesses or []:
                if a.is_read and a.array_name:
                    read_names.add(a.array_name)
            if c.reduce_src:
                read_names.add(c.reduce_src)
            for arg in c.call_args or []:
                read_names.add(str(arg).split("[", 1)[0].strip())
            collect_reads(c.children)
            collect_reads(c.else_children)

    collect_reads(builder.ast)

    def visit(nodes: Sequence[NodeLike]) -> None:
        for c in nodes:
            if (
                c.kind == "assign"
                and not c.target_is_array
                and c.target not in known
                and not _is_synth_scalar(c.target)
            ):
                # A SCALAR store into a name with no descriptor is a candidate
                # opaque-struct-member sink (a write into an object the flatten
                # pass never materialised); classified below.  Array-target
                # stores route through ``emit_tasklet`` (which resolves object
                # aliases), not the scalar early-return, so they are excluded.
                # Bridge synthetic scalars (``__brk_N`` / ``__sc_N`` / ...) are
                # lazily declared REAL scalars/symbols, not opaque members -- see
                # ``_SYNTH_SCALAR_PREFIXES`` -- so they are excluded here too,
                # else the opaque-owner clustering drops their break/counter store.
                non_desc_targets.add(c.target)
                src = str(c.expr).strip()
                if _REF_EXPR.match(src):
                    # A pointer ASSOCIATION store, not a data assignment.  The
                    # target names a POINTER (object or data pointer); the store
                    # itself moves no SDFG data -- drop it at emit time.
                    defs.add(c.target)
                    if src.isidentifier() and src not in known:
                        # Whole-OBJECT alias: ``tgt_obj => src_obj`` where the
                        # source is itself an (unflattened) object.  Member
                        # accesses on ``tgt_obj`` redirect through this edge.
                        aliases[c.target] = src
                elif _MEMBER_REF_EXPR.match(src):
                    # Component-chain pointer association: ``p_pat_fn2 => p_patch % comm_pat_c``.
                    # The target is an object pointer; its member accesses must
                    # resolve to the already-flattened storage of the source
                    # component (``p_patch_comm_pat_c_<member>``).  Record an
                    # alias from the target to the flattened component prefix so
                    # ``resolve_object_member`` can follow it transitively.
                    defs.add(c.target)
                    flat_prefix = re.sub(r"\s+", "", src).replace("[", "").replace("]", "").replace("%", "_")
                    if any(a.startswith(flat_prefix + "_") for a in builder.arrays):
                        aliases[c.target] = flat_prefix
            elif c.kind == "assign" and not c.target_is_array and c.target in builder.arrays:
                # Section-RHS pointer rebind onto a MATERIALISED array companion:
                # ``inv_mm_solver % b_loc_wp => rhs_e(:, jk, :)`` flattens to a
                # bare-name store ``inv_mm_solver_b_loc_wp = rhs_e`` whose target
                # is a registered (deferred) RANK-2 companion but whose source
                # ``rhs_e`` is RANK-3.  The section ``(:, jk, :)`` reshapes 3-D
                # -> 2-D; the bridge left the slice off the flattened rebind, so
                # the emit path renders a degenerate scalar ``companion[0] =
                # ...`` -- a rank-1 memlet on the rank-2 array that fails
                # ``validate``.  A ``=>`` association moves no data, and the rank
                # CHANGE marks it as a (view) reshape rather than a same-rank
                # whole-array copy that DOES move data (``iplev => metrics %
                # pg_vertidx``, both rank-1, whose copy-in the reads depend on --
                # left untouched).  Drop the rebind store ONLY when the companion
                # is never READ (a live read would depend on the aliased data): a
                # dead, write-only reshape target's degenerate store is pure
                # noise.  ``emit_scalar_assign`` returns early for
                # ``object_alias_defs`` targets.
                src = str(c.expr).strip()
                if _REF_EXPR.match(src) and c.target not in read_names:
                    src_base = src.split("[", 1)[0]
                    tgt_v = builder.arrays.get(c.target)
                    src_v = builder.arrays.get(src_base)
                    if tgt_v is not None and src_v is not None and tgt_v.rank != src_v.rank:
                        defs.add(c.target)
            visit(c.children)
            visit(c.else_children)

    visit(builder.ast)

    # Uniquely flattened struct members, keyed by member suffix, from the bridge
    # flatten plan.  ``outer_expr`` is ``<root>%<member>``; the flat name is
    # ``<root>_<member>``.  A member that flattens under exactly ONE root is
    # unambiguous, so an object-alias whose own flat companion is missing can
    # borrow the real descriptor of the same derived type.  Ambiguous members
    # (same suffix under two roots) are dropped so a wrong unification never fires.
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

    # Recover aliases dissolved by inlining (e.g. ``p_pat_fn2 => p_patch%comm_pat_c``)
    # and materialise phantom pointer-component names as mirrors of the real
    # flattened storage.  This must happen before ``add_descriptors`` registers the
    # SDFG symbols/arrays because the synthetic views need their own offset symbols.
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

    def _collect_tokens(nodes: Sequence[NodeLike]) -> None:
        for c in nodes:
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
            _collect_tokens(c.children)
            _collect_tokens(c.else_children)

    _collect_tokens(builder.ast)

    # Array members (e.g. ``p_pat_fn2_send_src_idx``) become whole-array
    # ``view_alias`` descriptors so ``collect_indirect`` / ``build_memlet_index``
    # treat them like explicit pointer-to-array aliases.  Scalar members of a
    # dissolved object alias are resolved at emit time (see
    # ``access.resolve_object_member_expr``) because the AST string attributes
    # are immutable nanobind properties.
    for prefix, real_prefix in all_aliases.items():
        for real_name in list(builder.arrays):
            if not real_name.startswith(real_prefix + "_"):
                continue
            suffix = real_name[len(real_prefix) + 1 :]
            phantom = f"{prefix}_{suffix}"
            if phantom in builder.arrays or phantom in builder.scalars or phantom in builder.symbols:
                continue
            if phantom not in used_tokens:
                continue
            builder.arrays[phantom] = _synth_view_alias(builder.arrays[real_name], phantom)

    # Value stores into OPAQUE (unflattened) struct members.  ``this % patch_3d
    # => patch_3d`` (a rebind) is dropped above, but the same opaque solver
    # struct also takes plain scalar stores (``this % is_const = 0``); those are
    # not rebinds, yet their flat target (``free_sfc_solver_lhs_t_lhs_agen_is_const``)
    # has no descriptor either and would fabricate a dangling AccessNode.  An
    # opaque struct is one whose members are written but never materialised:
    # detect it as a name prefix shared by TWO OR MORE distinct member sinks
    # that (a) have no descriptor and (b) do NOT resolve to a real object-alias
    # member.  A lone missing name never forms such a cluster, so a genuinely
    # missing NUMERIC descriptor still surfaces loudly at emit rather than being
    # silently swallowed here.
    sinks = {t for t in non_desc_targets if "_" in t and resolve_object_member(builder, t) is None}
    prefix_sinks: dict = {}
    for t in sinks:
        parts = t.split("_")
        for i in range(1, len(parts)):
            prefix = "_".join(parts[:i])
            # An opaque-struct OWNER prefix must be a real identifier root; a run
            # of underscores (``""`` / ``"_"`` from a leading-underscore name)
            # is never a derived-type root, and clustering on it would unify
            # every such name (the degenerate ``"_"`` that any two ``__``-prefixed
            # synth transients share).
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
    # MLIR ``index`` (pointer-width integer) backs array extents and the
    # AoS-allocatable ``cap_<base>_<member>`` symbol; it is an integer,
    # not the ``float64`` default.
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
    # An assumed-length CHARACTER dummy retains only its first byte for the stripped character-runtime plumbing;
    # character data itself is not modelled.
    if s.startswith("!fir.boxchar<"):
        return cast(dace.typeclass, DTYPE["uint8"])
    # ``dace.float64`` & co. are declared as array classes for annotations; at runtime they are typeclasses.
    try:
        return cast(dace.typeclass, DTYPE[s])
    except KeyError:
        raise NotImplementedError(f"unsupported Fortran dtype {s!r}: no DaCe typeclass mapping") from None


def sdfg_name(builder: SDFGBuilder) -> str:
    """Derive the SDFG name -- and therefore the generated ``.so``
    library name -- from the procedure being built.

    Prefers the entry procedure of :class:`SDFGBuilder` (its resolved
    Flang symbol, demangled back to the procedure name).  Falls back to the first ``_QF<proc>``
    mangled name on a registered variable, then to a generic ``sdfg``.

    Using the entry-procedure name means
    ``build_sdfg_from_hlfir(..., entry="mo_velocity_advection::velocity_tendencies")``
    produces ``libvelocity_tendencies.so`` instead of a generic name,
    so a registered external callee can be linked against it by
    function-keyed library name.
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
    """Column-major strides: ``stride[i]`` is the product of
    ``dims[0..i-1]``.  Fortran's declaration ``real :: a(nproma, nlev,
    nblks_e)`` has nproma as the fastest-varying index (stride 1),
    matching what Flang's HLFIR expects  --  so the SDFG descriptor must
    advertise the same layout or DaCe's C-order default will mis-index
    when called with numpy F-order inputs.

    :param dims: ordered extents (ints or symbolic).
    :returns: column-major stride list, same length as ``dims``.
    """
    strides = []
    acc = 1
    for d in dims:
        strides.append(acc)
        acc = acc * d
    return strides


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
    """Add symbols, arrays, and scalars to ``sdfg`` from ``builder``'s
    classified variable dicts.

    Scalar rule: locals (``intent=''``) -> ``dace.data.Scalar`` transient.
    Scalar OUTPUTS (``intent in/out/inout`` other than pure ``in``) land as
    length-1 ``dace.data.Array`` because the caller needs a writable buffer.
    Scalar INPUTS (``intent(in)`` or ``REAL(8), VALUE :: x``) register as
    non-transient ``dace.data.Scalar`` so callers pass plain ``int`` /
    ``float`` and the C++ codegen reads ``x`` directly.
    """
    # Whole-derived-type-OBJECT pointer rebinds (``params_oce => v_params``,
    # ``this % patch_3d => patch_3d``): collect the alias edges + the flattened
    # member index so member accesses on an aliased object resolve to the real
    # source descriptor and the (data-less) rebind stores are dropped at emit.
    scan_object_aliases(builder)

    # Named Fortran symbols (nproma, nlev, ...).
    for v in builder.symbols.values():
        sdfg.add_symbol(v.fortran_name, dt(v.dtype))

    # Per-dim ``?`` entries (e.g. ``vn_ie(nproma, nlev+1, nblks_e)``  --
    # ``resolveShapeSyms`` returns ``"?"`` for the arith-derived middle
    # extent) become a synthetic ``<arr>_d<dim>`` name so DaCe sees a
    # legal symbol; the caller-side binding emitter still passes the real
    # extent at call time.  Same shape as the whole-list-empty fallback
    # in the bridge, just applied per-dim.  ``v.shape_symbols`` is a
    # fresh-copy nanobind property on every read, so we materialise the
    # rewritten list in a Python-side dict keyed by name and route the
    # downstream loops through it.
    # Whole-array ``ptr => derived%pointer_member`` rebinds that the bridge
    # left as PLAIN deferred transients (``role='array'``), not ``view_alias``.
    # A rebind onto a POINTER / ALLOCATABLE member of a derived type (ICON
    # ``iplev => p_nh%metrics%pg_vertidx``, ``icidx => p_patch%edges%cell_idx``)
    # is out of scope for FlattenStructs (pointer members are not collapsed),
    # so the rebind value keeps its component ``hlfir.designate`` chain and the
    # view-tagging in RewritePointerAssigns -- whose whole-array arm needs an
    # EMPTY chain -- never fires.  The target then stays a deferred ``iplev(:)``
    # transient with a fresh, caller-UNBINDABLE ``iplev_d0`` shape symbol plus a
    # whole-array copy-in from the source; the bindings emitter has no plan
    # entry for ``iplev_d0`` and the SDFG allocates ``new int[iplev_d0]`` at an
    # unset size, so the copy of ``pg_vertidx_d0`` elements overruns it.  The
    # rebind aliases the WHOLE source at the same rank, so the deferred
    # ``iplev(:)`` has exactly the source's shape: inherit the source's
    # already-caller-bound extent symbols, exactly as the ``view_alias`` branch
    # below does.  Only a target with a SINGLE source qualifies (interleaved
    # rebinds are rejected upstream); the ``all == '?'`` guard restricts this to
    # genuinely deferred targets, so a plain array copy is never mistaken for a
    # rebind.
    rebind_srcs: dict = {}

    def _scan_rebinds(nodes: Sequence[NodeLike]) -> None:
        for c in nodes:
            # A whole-array ``ptr => src`` rebind surfaces as an ``assign`` whose
            # RHS is the bare source name and which carries
            # ``target_is_array == False`` -- a POINTER ASSOCIATION, not an
            # array-VALUED assignment.  A genuine whole-array data COPY
            # (``a = b``, both real arrays -- ICON ``p_nh%prog(nnew)%w =
            # p_nh%diag%w_concorr_c``) carries ``target_is_array == True`` and
            # writes a real, caller-bound array whose extent symbols are used
            # elsewhere; inheriting a source shape onto it would orphan those.
            # Gate on the pointer-association form so only true rebinds inherit.
            if c.kind == "assign" and not c.target_is_array and c.target in builder.arrays:
                src = str(c.expr).strip()
                if src.isidentifier() and src in builder.arrays:
                    rebind_srcs.setdefault(c.target, set()).add(src)
            _scan_rebinds(c.children)
            _scan_rebinds(c.else_children)

    _scan_rebinds(builder.ast)
    ptr_rebind_src = {t: next(iter(s)) for t, s in rebind_srcs.items() if len(s) == 1}

    shape_syms = {}
    resized = _written_after_allocate(builder.ast)
    for v in builder.arrays.values():
        syms = list(v.shape_symbols)
        # Whole-array pointer-rebind view (``p => a`` / ``p => s%w``): the
        # deferred ``p(:)`` spans the entire SOURCE at the SAME rank, so it
        # has exactly the source's shape -- inherit it.  A rank-reinterpret
        # ``view_alias`` (e.g. ``buts_tv(5, M, K)`` of a 1-D ``tv``) shares
        # the same ``['']`` whole-array sentinel but has its OWN concrete
        # declared shape at a DIFFERENT rank; rank-equality distinguishes
        # the two.  (The old ``all == '?'`` guard missed this case once the
        # bridge began minting ``p_d0`` placeholders for the deferred dims
        # -- they are no longer literal ``?`` -- leaving ``p`` with an
        # unbound free symbol instead of the source extent.)
        if (
            v.role == "view_alias"
            and list(v.view_subset) == [""]
            and v.view_source in builder.arrays
            and len(syms) == len(builder.arrays[v.view_source].shape_symbols)
        ):
            syms = list(builder.arrays[v.view_source].shape_symbols)
        # Plain (non-view) ``ptr => derived%pointer_member`` rebind target left
        # deferred by the bridge: inherit the source's bound shape symbols (see
        # the ``ptr_rebind_src`` construction above).  The deferred pointer has
        # no real shape -- every dim is a synthetic placeholder (``?`` or the
        # bridge-minted ``<name>_d<i>``), which is what marks it as a rebind
        # target rather than a genuine concrete-shape array copied whole.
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
            sliced_dims = [i for i, sub in enumerate(v.view_subset) if ":" in sub]
            src_ext = [f"{v.view_source}_d{i}" if s == "?" else s for i, s in enumerate(src_syms)]
            syms = [src_ext[sliced_dims[d]] if s == ":" else s for d, s in enumerate(syms)]
        for dim, s in enumerate(syms):
            if s == "?":
                syms[dim] = f"{v.fortran_name}_d{dim}"
        # Phantom object-alias scalar members (e.g. ``p_pat_fn1_n_pnts``)
        # leak into extent symbols when the flattened component inherits the
        # pointer object's name.  Rewrite them to the real SDFG symbol so the
        # registration loop below sees a registered name.
        syms = [resolve_object_member_expr(builder, str(s)) for s in syms]
        # Fortran fixes an extent at the ALLOCATE: one whose variables change later is the value bound there.
        for d, s in enumerate(syms):
            extent = f"{v.fortran_name}_d{d}"
            if extent in resized and resized[extent] & {
                str(x) for x in dace.symbolic.pystr_to_symbolic(s).free_symbols
            }:
                syms[d] = extent
        shape_syms[v.fortran_name] = syms
        # A SEPARATE ``fir.box_dims`` synthetic ``<name>_d<i>`` -- minted by an
        # inlined ``SIZE(arr, i+1)`` (e.g. the ``init_zero_3d_dp`` zero-fill) and
        # rendered by trace_utils.cpp against dim i -- leaks as a free symbol
        # when the array descriptor itself is already concrete.  For a
        # concrete-extent dim the runtime extent equals the declared extent
        # ``syms[i]`` (bit-exact), so bind the synthetic to it.  A deferred/
        # allocatable dim keeps its own binding: there ``syms[i]`` IS that same
        # synthetic (set just above) or a non-identifier (``?`` / literal /
        # closed-form expr) -- ``ext == syn`` / ``not isidentifier`` skip those.
        for i, ext in enumerate(syms):
            syn = f"{v.fortran_name}_d{i}"
            # A section dummy's extent is the section's, often a literal (``f_in(:, 1:1)``) or a closed form.
            if ext in (syn, "?") or (not ext.isidentifier() and v.role not in ("section_alias", "view_alias")):
                continue
            builder.extent_aliases[syn] = resolve_object_member_expr(builder, str(ext))

    # Closed-form extent expressions (``traceExtentExpr`` output for a
    # dynamic gather-temp first dim, e.g. ``"max((endcol - startcol) +
    # 1, 0)"``).  Detect by presence of arithmetic operators or
    # parentheses -- a bare symbol/literal won't contain any of those.
    def _is_expr(s: str) -> bool:
        return any(c in s for c in "+-*/()")

    # Synthetic symbols for dims that stayed unresolved after passes.
    # Literal-integer dimensions (e.g. the "3" in ``edge_idx(nc, 3)``) stay
    # as Python ints and do not need a symbol registration.  Expression
    # strings (gather-temp dynamic extents) reference leaf symbols that
    # are registered separately (via the Pass 2c triplet-bound
    # promotion) -- skip the registration here.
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
        if _is_expr(s):
            return dace.symbolic.pystr_to_symbolic(apply_reserved(s))
        return dace.symbol(s)

    # Flang emits internal temporaries with dotted names (e.g.
    # ``.tmp.arrayctor`` for the array constructor backing an
    # ``out = [n, m]``-style RHS, and ``.c.<type>`` /
    # ``.dt.<type>`` for type-info records on derived-type uses).
    # DaCe's ``NestedDict`` treats dots as nesting separators and
    # rejects them as keys.  Skip these declares at descriptor time
    #  --  the bridge's accesses still reference the original
    # dummy/declare names, so dropping the internals is safe.
    def _is_flang_internal(nm: str) -> bool:
        return nm.startswith(".")

    # Per-axis offset symbols for every array.  ``offset_<arr>_d<i>`` is
    # the value subtracted from the Fortran 1-based index in every
    # memlet (see ``access.py::build_memlet_index``).  Default value for
    # a Fortran array is ``1`` (the standard lb); ``dimension(20:24)``
    # picks up ``20`` from the declare's shape_shift; ``dimension(lo:hi)``
    # with caller-supplied ``lo`` falls through to ``None`` and the
    # symbol stays free on the SDFG signature.  Populated here so
    # ``builder.offset_values`` is fully filled before any AST emission
    # references the symbols in memlet subsets.
    def _offset_value(s: str) -> int | str | None:
        s = s.strip()
        if s == "?" or not s:
            # Unresolved lower bound -- left free ON PURPOSE for a dummy
            # deferred-shape ALLOCATABLE/POINTER whose bound is set by the
            # caller's ALLOCATE/association (e.g. ICON's ``end_block(min_rl:)``,
            # a non-1 bound the bindings emitter passes via ``lbound(arr,dim)``
            # at call time).  Do NOT bake a constant here -- that would strip
            # the symbol and lose a non-default bound.  Direct ``sdfg()`` calls
            # (no bindings emitter) default it to the Fortran 1-based lower
            # bound in ``auto_dim_symbols``.
            return None
        if s.lstrip("-").isdigit():
            return int(s)
        # Symbolic lb (e.g. caller-supplied ``arrsize``, or the expression
        # ``lo + 1``).  If every name in it is declared on the SDFG (a known
        # dummy / Fortran sym), pass it through; the offset symbol is
        # replaced by it after emission.  Otherwise leave unknown so the
        # offset stays free.
        names = re.findall(r"[A-Za-z_]\w*", s)
        return s if names and all(n in sdfg.symbols or n in ("max", "min") for n in names) else None

    storage_views: dict[str, SyntheticVar] = {}
    whole_view_offsets: dict[str, str] = {}
    for v in builder.arrays.values():
        if _is_flang_internal(v.fortran_name) or is_character_dtype(v.dtype):
            continue
        if v.fortran_name in builder.complex_component_aliases:
            # Complex-as-2-reals component alias (``REAL(2,N)`` dummy bound to a
            # ``COMPLEX`` element, QE ``qvan2``'s ``qg(2, ngy)`` <- ``qgm(1,
            # ijh)``).  Register it as a SAME-dtype COMPLEX View of the source
            # slab: the leading size-2 component axis is dropped from the
            # descriptor (handled per-access by the ``re``/``im`` mask), so the
            # view is plain ``complex`` of ``complex`` -- expressible, unlike the
            # bridge's invalid float-of-complex view.  The source->view linking
            # memlet (``acc`` / ``ensure_view_writeback_link``) carries the
            # slab; ``qg(c, i)`` lowers to ``qg[i-1].real()/.imag()`` in emit.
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
            # Trivial section slice  --  no SDFG descriptor, no offset
            # symbols.  Accesses through the inlined-body dummy rewrite
            # to source-array memlets via ``view_dim_map`` in
            # ``access.py`` / ``emit_tasklet.py``.
            continue
        dims = [_dim(s) for s in shape_syms[v.fortran_name]]
        if v.bounds_remap_view:
            # Fortran 2003 bounds-remapping pointer assignment lowered
            # to a 1-D contiguous view of the parent array.  See
            # ``passes/MarkBoundsRemapViews.cpp`` for the detection
            # contract.  The View shares storage with
            # ``v.bounds_remap_source``; element ``ptr(i)`` lowers to
            # ``parent_flat[offset_<ptr>_d0 + i - 1]`` at codegen.
            #
            # Shape: ``[total_extent]`` -- the flat 1-D size flang
            # encodes on the rebox's shape-shift extent operand.  When
            # ``v.bounds_remap_total_extent`` is a plain symbol /
            # arithmetic expression the bridge extracted from the
            # rebox, use it directly; otherwise fall back to a
            # synthesised ``<ptr>_total_extent_d0`` symbol the caller
            # binds.
            #
            # Strides: ``[1]`` -- per the spec, the contiguous case.
            # QE's two sites flatten a column-major rank-2 slice over
            # the last dim, which IS stride 1.  Other contiguous-
            # column shapes also land here; non-contiguous slices
            # wouldn't have triggered the mark pass in the first
            # place (those produce a different rebox shape).
            #
            # Offset: ``0`` -- the View descriptor itself is offset-0.
            # The per-rebind column offset into the parent is bound to
            # a fresh ``offset_<ptr>_d0`` symbol (minted below
            # alongside every array's offset symbols), assigned per
            # loop iteration via interstate edge (a follow-up commit
            # wires the assignment).
            # Two flavours of bounds-remap-view reach this branch:
            #
            #  * Same-rank rebind (QE's ``ptr(:) => parent(:, k)``):
            #    pointer and target both 1D.  Original flat-view
            #    path: shape ``[total_extent]``, strides ``[1]``.
            #    Element ``ptr(i)`` lowers to
            #    ``parent_flat[offset + i - 1]`` at codegen.
            #
            #  * Rank-changing rebind (``p(1:M, 1:K) => arr1d`` --
            #    Fortran 2003 multi-D pointer remap of a 1D target):
            #    pointer is multi-D, target is 1D contiguous.  The
            #    kernel writes ``p(i, j)`` with multi-D subsets;
            #    register the view with the POINTER's own shape so
            #    those subsets match.  Strides are column-major over
            #    the view's shape (``(1, M, M*K2, ...)``) so a
            #    ``p(i, j)`` access flattens to linear offset
            #    ``i + M*(j-1)`` in the source's 1D storage --
            #    matching the rank-reinterpretation view-alias path
            #    for dummy reshapes (see access.py / extract_vars
            #    asAssumedShapeAlias rank-mismatch refusal).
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
                view_strides: list[Any] | None = _fortran_strides(dims)
                sdfg.add_view(
                    v.fortran_name,
                    shape=dims,
                    dtype=dt(v.dtype),
                    strides=view_strides,
                )
        elif v.role == "view_alias":
            # Pointer alias of ``v.view_source``  --  no separate storage.
            # ``sdfg.add_view`` registers a static reference that DaCe
            # codegen lowers to a typed pointer into the source's
            # buffer; per-state linking memlets (added by the ``acc``
            # factory) tell DaCe which slice of the source the view
            # covers.
            #
            # View strides are derived from the source array's Fortran
            # column-major strides times each surviving section dim's
            # triplet stride.  Example: source ``a(100, 10)`` has
            # strides ``(1, 100)``; section ``a(:, 1:10:2)`` keeps both
            # dims (full range on dim 0, stride-2 on dim 1) so the view
            # has shape ``(100, 5)`` strides ``(1, 200)``.  Source dims
            # collapsed to a scalar are dropped.  Section ``a(i, :)``
            # has shape ``(10,)`` stride ``(100,)``.
            src_v = builder.arrays.get(v.view_source)
            src_dims = shape_syms.get(v.view_source) if src_v is not None else None
            src_strides = _fortran_strides([_dim(s) for s in src_dims]) if src_dims else None
            view_strides = []
            # The bridge keeps the unstrided extent: the elements of a strided section dimension, by view dimension.
            section_extents = {}
            # Whole-array rank reinterpretation -- ssor's ``tv(N)``
            # 1D passed unmodified to buts's ``tv(5, M, K)`` 3D.
            # ``extract_vars`` signals this with a single empty
            # entry in ``view_subset``.  Build view strides as
            # column-major over the view's OWN shape; the source's
            # flat storage is reinterpreted as the multi-D view.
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
                strides=view_strides,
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
            # Length-1 transient arrays become Scalars for better
            # compatibility with DaCe transformations (which often
            # recognise ``Scalar`` natively but skip ``Array(shape=(1,))``).
            # Caller-provided length-1 args stay ``Array(1,)`` -- the
            # caller owns the buffer and the pass-by-pointer ABI needs
            # a real array descriptor.  Rank-0 source vars don't hit
            # this branch (they live in ``builder.scalars``); this only
            # triggers for explicit ``REAL :: x(1)`` declarations whose
            # source already names a length-1 array.
            #
            # ``transient`` follows the bake / kwarg classification
            # mirrored from ``hlfir-preserve-mutable-globals`` -- a
            # baked constant (PARAMETER or function-scope local) is a
            # transient backed by ``add_constant`` data; every other
            # intent-empty global is a caller kwarg (non-transient
            # (1,)-Array surfacing on the SDFG signature).
            transient = v.intent == "" and global_is_baked_constant(v)
            # An inlined-callee dummy bound to an unrepresentable struct-
            # component section (AoS-global ``becxx(ikq)%k``) is the kernel's
            # OWN internal data, never a true external input -- register it as a
            # read-only transient (full-view SoA, no copy-back) instead of
            # leaking it onto the SDFG signature as a required argument.  Its
            # reads are dead on every path that doesn't allocate the global.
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
        # Declare an offset symbol per dim, sized from the SDFG array's
        # rank (not ``v.lower_bounds`` which may be shorter for some
        # synth shapes).  Unknown lower bounds default to ``1``.
        rank = len(dims)
        for d in range(rank):
            sym_name = f"offset_{v.fortran_name}_d{d}"
            if sym_name not in sdfg.symbols:
                sdfg.add_symbol(sym_name, dace.int64)
            if v.bounds_remap_view:
                # The view's OWN access offset is its Fortran lower bound: the
                # remap shape-shift's per-dim lb, surfaced by extract_vars as
                # ``lower_bounds`` (``p(1:n*k) => ...`` pins them to 1; a
                # ``p(-1:0, 0:1) => ...`` remap carries -1 / 0).  A
                # ``p(i)`` / ``p(i, j)`` access subtracts it to reach the
                # 0-based view element.  The per-rebind SOURCE column offset
                # (``a(:, c0:c1)``) is carried by the original->view linking
                # memlet's source subset (see
                # ``VarInfo.bounds_remap_source_subset`` / access.py), NOT
                # here.  An unknown bound stays FREE: never bake 1, which
                # would silently misindex a non-default remap lb.
                lb = v.lower_bounds[d] if d < len(v.lower_bounds) else "?"
                builder.offset_values[sym_name] = _offset_value(lb)
                continue
            # A dim the VarInfo has no bound for is NOT known to be 1-based:
            # struct-member companions list only the bounds they recovered
            # (record dims, ...), and a deferred member desc is runtime-bounded.
            # Keep its offset free and caller-bindable rather than baking 1.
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

    # Scalars that are the TARGET of a scalar POINTER rebind (``tmp => x``)
    # must be materialised as a length-1 ARRAY, not a ``Scalar``: the rebind
    # is lowered as a length-1 ``view_alias`` of the target, and a View can
    # only alias an Array source (a ``Scalar`` source is emitted ``const`` in
    # codegen so the view write-back fails to compile).  DaCe's
    # ``ConvertLengthOneArraysToScalars`` pass skips view-sources, so the
    # length-1 Array survives the later scalar-folding cleanup.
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
        # Cross-role collision guard.  When ``hlfir-inline-all`` splices
        # multiple callees into the entry, the bridge's collector can
        # surface several declares with the same bare ``fortran_name``
        # in different roles -- e.g. graupel's ``qs`` shows up once as
        # the entry's INTENT(INOUT) ARRAY dummy (added via ``arrays``
        # above) AND again as the scalar dummy of each inlined PURE
        # FUNCTION (``snow_lambda``, ``cloud_to_snow``, ...).  Without
        # this guard, ``sdfg.add_scalar`` raises FileExistsError on
        # the second add.  The array binding already represents the
        # storage the caller hands in; the inlined-callee scalars are
        # value-passed locals whose downstream uses route through the
        # array's access node, so skipping the scalar add is the right
        # choice.  Same applies to symbol collisions (a callee-local
        # whose name collides with a shape symbol).
        if v.fortran_name in sdfg.arrays or v.fortran_name in sdfg.symbols:
            continue
        if v.intent == "":
            # Local transient scalar.  It is declared WITHOUT an initializer, exactly like the Fortran local:
            # the frontend emits a read only where the source reads it.  gcc's ``-Wmaybe-uninitialized`` can
            # still fire for a local the source assigns under one condition and reads under a correlated one
            # (graupel: ``eta`` / ``ice_dep`` are assigned on every path that reaches the ``IF (sig)`` read,
            # and ``eflx`` is zeroed by the ``k == kstart`` first iteration of the loop that reads it).  Those
            # are false positives of the flow analysis, not a read before a definite write, so the warnings are
            # left visible rather than masked by a zero-init that would hide a genuine source-level bug.
            sdfg.add_scalar(v.fortran_name, dtype=dt(v.dtype), transient=True)
        elif v.intent in ("out", "inout"):
            # Scalar OUTPUT must remain a length-1 array on the SDFG
            # signature -- the runtime needs a writable buffer the
            # caller hands in (Python ``float`` would be pass-by-value
            # so updates wouldn't surface on the caller side).
            sdfg.add_array(v.fortran_name, shape=(1,), dtype=dt(v.dtype), transient=False)
        elif v.dtype in ("complex64", "complex128"):
            # Scalar INPUT of COMPLEX type.  DaCe's ctypes interop
            # mis-handles a by-value complex scalar argument:
            # ``complex128.as_ctypes()`` returns ``c_longdouble`` (a
            # REAL 80-bit type) and ``complex64.as_ctypes()`` returns
            # ``c_ulong`` -- both drop the imaginary part (or fail to
            # construct from a Python complex).  Fortran passes scalar
            # dummies BY REFERENCE anyway, so register the complex
            # scalar input as a length-1 ``Array`` (pointer ABI):
            # the C++ codegen reads ``z[0]`` (``complex128*``) which
            # marshals correctly, and ``z[0].real()`` / ``z[0].imag()``
            # extract the parts.  Callers bind a 1-element numpy
            # complex array.  (A by-value fix would require correcting
            # DaCe core's complex ``as_ctypes`` + the SysV 2-SSE-reg
            # complex ABI, which is out of scope here.)
            sdfg.add_array(v.fortran_name, shape=(1,), dtype=dt(v.dtype), transient=False)
        else:
            # Scalar INPUT (``intent(in)`` or ``REAL(8), VALUE :: x``).
            # Register as a true Scalar -- DaCe accepts plain Python
            # ``int`` / ``float`` for these and the C++ codegen reads
            # ``x`` directly instead of ``x[0]``.  Matches Fortran's
            # pass-by-value semantics (the kernel gets its own copy
            # of the constant).
            sdfg.add_scalar(v.fortran_name, dtype=dt(v.dtype), transient=False)


def declare_synth_array(builder: SDFGBuilder, name: str, shape: Sequence[Any], dtype: str, ctx: Ctx) -> None:
    """Register a bridge-synthesised transient array on the SDFG and in
    ``builder.arrays``.  Used by the ``kind="declare_transient"`` AST
    handler: when the bridge emits a per-element loop that fills a
    scratch mask before a reduction or select library node, this is the
    one-stop helper that creates the array descriptor.

    ``shape`` is a list of strings; literal-integer entries are parsed
    as Python ints, anything else is treated as a symbol name and looked
    up via ``dace.symbol``.  No-op if ``name`` already exists.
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
        # Compound shape expression (e.g. QE's bridge-derived
        # ``((offset + extent - 1) - offset + 1)`` for a section-view
        # transient): parse via sympy so it simplifies AND the leaf
        # symbol-registration walks the sub-expression's free names
        # rather than registering the whole string as one identifier
        # (which DaCe rejects with NameError).  Mirrors the
        # ``_dim``/``_is_expr`` path used for non-synth arrays a few
        # screens up.
        if any(c in s_str for c in "+-*/()"):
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
    # Fortran-style transient: rank > 1 -> column-major strides so the
    # matmul / transpose / dot_product library nodes (which inherit
    # layout from the source operands' strides) write the result in the
    # same layout the bridge-declared dummy arrays use.  Single-rank
    # transients (or scalars) take DaCe's default contiguous stride.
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
    """Lazy-declare a synthetic scalar minted by the bridge's faithful
    scf.while walker.  ``__sc_N`` names materialise ``scf.if -> T``
    results; ``__al_N`` names come from bare ``fir.alloca`` ops that
    lift-cf-to-scf uses as scratch counters.  Both need an SDFG
    descriptor + an entry in ``builder.scalars`` so ``emit_assign``'s
    existing dispatch (scalar pending, or symbol state-change) can
    fire normally.  Treated as transient ints  --  they only live for
    the loop's lifetime and are read only by downstream generated
    conditions.
    """
    if name in builder.scalars or name in builder.symbols:
        return
    if not _is_synth_scalar(name):
        return
    # Fake a VarInfo-like record so _add_descriptors-consistent paths work.
    # A ``SyntheticVar`` is enough  --  scalar dispatch only reads ``.intent`` and ``.dtype``.
    # ``__al_<N>`` is the lift-cf-to-scf scratch counter that drives the
    # ``do istep = 1, niter`` shape (NPB LU's ssor istep loop): each
    # iteration DECREMENTS it on an interstate edge (``__al = __al - 1``)
    # and the surrounding scf.while breaks when it hits 0.  It is genuine
    # interstate counter arithmetic, so it registers as a SYMBOL.
    # ``__brk_<N>`` is the pre-body snapshot of a PURE-SCALAR / counter-only
    # break continuation (no array reads) -- a plain symbol assignment is
    # exact, so it is a SYMBOL too.
    is_sym = name.startswith(("__brk_", "__al_", "__req_"))
    # ``__brkc_<N>`` is the array-dependent break continuation (see
    # dispatch.cpp): a tasklet writes the boolean into it and the break
    # guard reads it by its BARE name.  It is a SCALAR transient (verified
    # that a scalar reads correctly on a ConditionalBlock branch /
    # interstate edge -- no length-1 array needed).
    # ``__req_<N>`` is a value an ALLOCATE guard tasklet reads.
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
