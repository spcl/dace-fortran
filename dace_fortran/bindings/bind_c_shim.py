# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Auto-generate a ``bind(c, name='<entry>_c')`` wrapper around the
emitted ``<entry>_dace`` Fortran module procedure.

``<entry>_dace`` is a Fortran module procedure: gfortran mangles its
symbol and its dummies are Fortran shape descriptors, not flat C
pointers, so a C/ctypes/Python caller needs this shim instead.  Built
from the same :class:`OriginalInterface` the bindings emitter consumes.

Supported: flat scalar/array dummies, and derived-type dummies whose leaves are scalars or arrays of a Fortran type
the binding can spell (nested records are descended).  Anything else raises
:class:`UnsupportedShimInterfaceError`.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

from dace_fortran.bindings.block_builders import shorten_long_idents
from dace_fortran.bindings.fortran_interface import (
    DerivedType,
    OriginalArg,
    OriginalInterface,
    deferred_dims,
    fortran_c_type,
)

if TYPE_CHECKING:
    from dace_fortran.bindings.flatten_plan import FlattenPlan

# Identifier in a shape expr (e.g. nproma) -- recovers module-variable extents.
_SHAPE_IDENT_RE = re.compile(r"[A-Za-z_]\w*")


class UnsupportedShimInterfaceError(NotImplementedError):
    """Raised when a dummy has a shape the shim emitter can't handle: a member without a Fortran type, an array of
    container records, or a struct with no recorded layout."""


@dataclass(slots=True)
class _ShimParts:
    """The sections of the shim subroutine, filled dummy by dummy."""

    header_args: list[str] = field(default_factory=list)
    decls_value: list[str] = field(default_factory=list)
    decls_ptr: list[str] = field(default_factory=list)
    decls_local: list[str] = field(default_factory=list)
    c_f_calls: list[str] = field(default_factory=list)
    copy_in: list[str] = field(default_factory=list)
    copy_out: list[str] = field(default_factory=list)
    call_args: list[str] = field(default_factory=list)

    def value_arg(self, name: str, ftype: str = "integer(c_int)") -> None:
        """Add a by-value C argument."""
        self.header_args.append(name)
        self.decls_value.append(f"  {ftype}, value :: {name}")

    def pointer_arg(self, name: str) -> None:
        """Add a ``type(c_ptr), value`` C argument."""
        self.header_args.append(name)
        self.decls_ptr.append(f"  type(c_ptr), value :: {name}")


def _shape_literal(shape: Sequence[str]) -> str:
    """``[d1, d2, ...]`` Fortran array constructor for the
    ``c_f_pointer`` extent argument."""
    return "[" + ", ".join(str(s) for s in shape) + "]"


#: Intrinsics that may appear in a static extent (``a(size(b))``); never forwarded as C args.
_SHAPE_INTRINSICS = frozenset({"size", "shape", "len", "kind", "lbound", "ubound", "max", "min", "abs", "int", "real"})


def _free_shape_symbols(iface: OriginalInterface) -> list[str]:
    """Distinct identifiers, in order of appearance, that a flat array dummy's static shape references and that are
    no scalar dummy (``tracer(nproma, n_zlev)``).  The shim takes them by value: there is no module to ``use``."""
    scalar_dummies = {a.name for a in iface.args if a.rank == 0 and a.struct_type is None}
    seen: set = set()
    out: list[str] = []
    for a in iface.args:
        if a.struct_type is not None or a.rank == 0:
            continue
        if any(s in ("?", "*", ":") for s in a.shape):
            continue  # dynamic -- per-dim extent args cover it
        for entry in a.shape:
            text = str(entry)
            for match in _SHAPE_IDENT_RE.finditer(text):
                ident = match.group(0)
                # ``size(b)``: the callee is an intrinsic, not an extent symbol.
                if ident.lower() in _SHAPE_INTRINSICS and text[match.end() :].lstrip().startswith("("):
                    continue
                if ident in scalar_dummies or ident in seen:
                    continue
                seen.add(ident)
                out.append(ident)
    return out


def _is_value_record(iface: OriginalInterface, struct_name: str) -> bool:
    """``True`` iff ``struct_name`` is a flat fixed-size value record --
    every member a non-struct, static-shape leaf (e.g.
    ``t_cartesian_coordinates`` with ``x(3)``).

    An array of such a record is reconstructed element-wise
    (``arr(i)%x(j) = flat(i,j)``) because Fortran forbids whole-array
    ``arr%x`` descent ("two or more part references with nonzero
    rank").  A container record (multiple/nested/dynamic-shape members)
    returns ``False`` and is indexed at ``(1)`` and descended into.
    """
    st = iface.struct_types.get(struct_name)
    if st is None or not st.members:
        return False
    for m in st.members:
        if m.struct_name:
            return False
        if any(s in ("?", "*", ":") for s in m.shape):
            return False
    return True


def _validate_struct_layout_recursive(iface: OriginalInterface, st: DerivedType, arg_name: str, path: str) -> None:
    """Walk ``st`` (and nested derived-type members), raise
    :class:`UnsupportedShimInterfaceError` on the first unhandleable leaf.
    ``path`` is the Fortran access path used in the error message."""
    for m in st.members:
        if m.struct_name:
            nested = iface.struct_types.get(m.struct_name)
            if nested is None:
                raise UnsupportedShimInterfaceError(
                    f"bind(c) shim: nested struct member {path}%{m.name} "
                    f"is type {m.fortran_type} but no layout was recorded "
                    f"for {m.struct_name!r} in OriginalInterface."
                    f"struct_types.  The bridge's recursive struct walker "
                    f"should have populated this; check that the bridge "
                    f"build is current."
                )
            if m.rank and not _is_value_record(iface, m.struct_name) and not any(d in ("?", "*", ":") for d in m.shape):
                raise UnsupportedShimInterfaceError(
                    f"bind(c) shim: argument {arg_name!r} has member {path}%{m.name}, a fixed-size array of the "
                    f"container record {m.struct_name!r}: the shim passes one element of such an array only."
                )
            _validate_struct_layout_recursive(iface, nested, arg_name, f"{path}%{m.name}")
            continue
        if m.fortran_type is None:
            raise UnsupportedShimInterfaceError(
                f"bind(c) shim: argument {arg_name!r} has member "
                f"{path}%{m.name} ({m.fortran_type}, rank={m.rank}, "
                f"shape={m.shape}) the shim cannot handle.  Only scalar "
                f"and array-of-scalar members (static or dynamic shape) "
                f"are supported; complex / character / function-pointer "
                f"members need a hand-authored shim."
            )


def _nested_struct_names(iface: OriginalInterface, st: DerivedType) -> Iterator[str]:
    """The type names of ``st``'s derived-type members, depth first: ``type(<nested>)`` needs its own ``use``."""
    for m in st.members:
        if not m.struct_name:
            continue
        yield m.struct_name
        nested = iface.struct_types.get(m.struct_name)
        if nested is not None:
            yield from _nested_struct_names(iface, nested)


def _struct_module_use(iface: OriginalInterface, struct_name: str) -> str:
    """``use <mod>, only: <struct_name>[, shape consts...]`` for the
    module defining ``struct_name`` -- member-shape constants (``NX``/
    ``NY``) must ride along so ``c_f_pointer`` calls can spell them."""
    for mod, syms in iface.used_modules.items():
        if struct_name in syms:
            return f"  use {mod}, only: {', '.join(syms)}"
    return ""


def _extent_names(iface: OriginalInterface) -> frozenset[str]:
    """Identifiers in the static shapes of the flat array dummies."""
    return frozenset(
        ident
        for a in iface.args
        if a.struct_type is None and a.rank > 0
        for entry in a.shape
        for ident in _SHAPE_IDENT_RE.findall(str(entry))
    )


def _emit_flat_arg(a: OriginalArg, parts: _ShimParts, extents: frozenset[str], written: frozenset[str]) -> None:
    """Non-struct dummy: scalar inputs by value, arrays and the scalars the kernel may write (any INTENT but IN, so
    also none) as ``c_ptr`` + ``c_f_pointer`` alias.  A scalar without INTENT that sizes an array stays by value.
    Dynamic extents arrive as ``<name>_d<i>`` by-value args declared BEFORE the pointer (same order as
    :func:`_emit_struct_members_recursive`)."""
    if a.rank == 0 and (a.intent == "in" or (not a.intent and a.name in extents)):
        if a.name.lower() in written:
            raise UnsupportedShimInterfaceError(
                f"bind(c) shim: the kernel writes {a.name!r}, which sizes an array and has no INTENT, so it crosses by "
                "value and the new value would be lost. That is unsupported."
            )
        parts.value_arg(a.name, a.fortran_type)
        parts.call_args.append(a.name)
        return
    is_dynamic = a.rank > 0 and any(s in ("?", "*", ":") for s in a.shape)
    ext_names: list[str] = []
    if is_dynamic:
        ext_names = [f"{a.name}_d{i}" for i in range(a.rank)]
        for en in ext_names:
            parts.value_arg(en)
    ptr_name = f"{a.name}_p"
    parts.pointer_arg(ptr_name)
    if a.rank == 0:
        # A scalar output travels as a length-1 array alias.
        parts.decls_local.append(f"  {a.fortran_type}, pointer :: {a.name}(:)")
        parts.c_f_calls.append(f"  call c_f_pointer({ptr_name}, {a.name}, [1])")
        parts.call_args.append(f"{a.name}(1)")
        return
    alias = a.name
    if a.alloc == "allocatable":  # the wrapper takes no pointer for it
        alias = f"{a.name}__c"
        parts.decls_local.append(f"  {a.fortran_type}, allocatable, target :: {a.name}{deferred_dims(a.rank)}")
        parts.copy_in.append(f"  allocate({a.name}, source={alias})")
        if a.intent != "in":
            parts.copy_out.append(f"  {alias} = {a.name}")
    parts.decls_local.append(f"  {a.fortran_type}, pointer :: {alias}{deferred_dims(len(a.shape))}")
    shape_tok = "[" + ", ".join(ext_names) + "]" if is_dynamic else _shape_literal(a.shape)
    parts.c_f_calls.append(f"  call c_f_pointer({ptr_name}, {alias}, {shape_tok})")
    parts.call_args.append(a.name)


def _emit_value_record_array(
    iface: OriginalInterface,
    vt_name: str,
    outer_rank: int,
    inst_path: str,
    flat_prefix: str,
    intent: str,
    parts: _ShimParts,
    fixed: bool = False,
) -> None:
    """Reconstruct an ARRAY of a value record (:func:`_is_value_record`) element-wise into ``inst_path``.

    Member ``v`` rides the flat slot ``<flat>_<v>`` with the ``outer_rank`` record dims first.  C-ABI order: each
    field's extents ``<flat>_<v>_d<i>`` immediately precede its pointer, which must match ``emit_library``'s
    per-leaf extents.  The one allocate is sized from the FIRST field's extents (all are equal at run time).  A
    ``fixed``-size member is not allocated, and is indexed from its own lower bounds."""
    st = iface.struct_types[vt_name]
    alloc_ext_names = None
    for v in st.members:
        flat_name = f"{flat_prefix}_{v.name}"
        ext_names = [f"{flat_name}_d{i}" for i in range(outer_rank)]
        for en in ext_names:
            parts.value_arg(en)
        if alloc_ext_names is None:
            alloc_ext_names = ext_names
            if not fixed:
                parts.copy_in.append(f"  allocate({inst_path}({', '.join(ext_names)}))")
        ptr_name = f"{flat_name}_p"
        parts.pointer_arg(ptr_name)
        total_rank = outer_rank + v.rank
        shape_toks = list(ext_names) + [str(s) for s in v.shape]
        parts.decls_local.append(f"  {v.fortran_type}, pointer :: {flat_name}{deferred_dims(total_rank)}")
        parts.c_f_calls.append(f"  call c_f_pointer({ptr_name}, {flat_name}, [{', '.join(shape_toks)}])")
        idx = [f"{flat_name}_i{k}" for k in range(outer_rank)]
        parts.decls_local.append(f"  integer :: {', '.join(idx)}")
        outer_idx = idx
        # The member is assigned as a section, by position: its lower bounds need not be 1.
        section = [":"] * v.rank
        if fixed:
            outer_idx = [f"lbound({inst_path}, {k + 1}) + {i} - 1" for k, i in enumerate(outer_idx)]
        lhs = f"{inst_path}({', '.join(outer_idx)})%{v.name}"
        if section:
            lhs += f"({', '.join(section)})"
        rhs = f"{flat_name}({', '.join(idx + section)})"
        opens = ["  " + "  " * k + f"do {idx[k]} = 1, {shape_toks[k]}" for k in range(outer_rank)]
        closes = ["  " + "  " * (outer_rank - 1 - k) + "end do" for k in range(outer_rank)]
        body = "  " + "  " * outer_rank
        if intent in ("in", "inout", ""):
            parts.copy_in.extend(opens)
            parts.copy_in.append(f"{body}{lhs} = {rhs}")
            parts.copy_in.extend(closes)
        if intent != "in":
            parts.copy_out.extend(opens)
            parts.copy_out.append(f"{body}{rhs} = {lhs}")
            parts.copy_out.extend(closes)


#: Double-buffer lane source expr, ``<prefix>%<aor>(<sym>)%<leaf>`` (e.g.
#: ``p%prog(nnow)%rho``).  Never matches a plain AoS member (index there
#: rides ``$i`` placeholders, not a literal ``(<sym>)``).
_DBUF_OUTER_RE = re.compile(r"^(?P<prefix>.+)%(?P<aor>\w+)\((?P<sym>\w+)\)%(?P<leaf>.+)$")


def _build_dbuf_map(plan: FlattenPlan | None) -> dict:
    """Group the FlattenPlan's double-buffer lane recipes by
    ``(struct-instance prefix, AoR member)`` for per-time-level
    reconstruction.

    Returns ``{(prefix, aor): {sym: [leaf_info, ...]}}``; empty if
    ``plan`` is None or has no double-buffer lanes."""
    dbuf: dict = {}
    if plan is None:
        return dbuf
    for e in plan.entries:
        m = _DBUF_OUTER_RE.match(e.outer_expr)
        if not m:
            continue
        r = e.recipe
        if not r.flat_names:
            continue
        info = {
            "leaf": m["leaf"],
            "flat": r.flat_names[0],
            "rank": r.rank,
            "dtype": r.scratch_dtype,
            "intent": e.writeback_intent,
        }
        dbuf.setdefault((m["prefix"], m["aor"]), {}).setdefault(m["sym"], []).append(info)
    return dbuf


def _emit_double_buffer_member(inst_path: str, aor: str, syms: dict, parts: _ShimParts) -> None:
    """Reconstruct an ICON double-buffer AoR member (``p%prog``) from the SDFG's per-time-level lane buffers:
    allocate the record array to cover every time-level index and fill each from its own C-ABI buffer.  ``syms``
    maps index symbol -> leaf buffers."""
    sym_names = sorted(syms)
    max_expr = sym_names[0] if len(sym_names) == 1 else "max(" + ", ".join(sym_names) + ")"
    # The records are rebuilt from 1, so a level below it would be written out of bounds.
    min_expr = sym_names[0] if len(sym_names) == 1 else "min(" + ", ".join(sym_names) + ")"
    parts.copy_in.append(f"  if ({min_expr} < 1) then")
    parts.copy_in.append(f"    error stop '{inst_path}%{aor}: a time level below 1 is not supported'")
    parts.copy_in.append("  end if")
    parts.copy_in.append(f"  allocate({inst_path}%{aor}({max_expr}))")
    for sym in sym_names:
        for info in syms[sym]:
            flat, leaf, rank = info["flat"], info["leaf"], info["rank"]
            ftype = fortran_c_type(info["dtype"])
            # Per dim the lower bound, then the extent, as for any other allocatable member: the caller passes both.
            lb_names = [f"{flat}_lb{i}" for i in range(rank)]
            ext_names = [f"{flat}_d{i}" for i in range(rank)]
            for lb, en in zip(lb_names, ext_names, strict=True):
                parts.value_arg(lb)
                parts.value_arg(en)
            ptr = f"{flat}_p"
            parts.pointer_arg(ptr)
            parts.decls_local.append(f"  {ftype}, pointer :: {flat}({', '.join([':'] * rank)})")
            parts.c_f_calls.append(f"  call c_f_pointer({ptr}, {flat}, [{', '.join(ext_names)}])")
            bounds = ", ".join(f"{lb} : {lb} + {en} - 1" for lb, en in zip(lb_names, ext_names, strict=True))
            parts.copy_in.append(f"  allocate({inst_path}%{aor}({sym})%{leaf}({bounds}))")
            if info["intent"] in ("", "in", "inout"):
                parts.copy_in.append(f"  {inst_path}%{aor}({sym})%{leaf} = {flat}")
            if info["intent"] != "in":
                parts.copy_out.append(f"  {flat} = {inst_path}%{aor}({sym})%{leaf}")


def _emit_struct_members_recursive(
    iface: OriginalInterface,
    st: DerivedType,
    inst_path: str,
    flat_prefix: str,
    intent: str,
    parts: _ShimParts,
    shape_syms: Sequence[str],
    dbuf_map: dict | None = None,
    written: frozenset[str] = frozenset(),
) -> None:
    """One C-ABI slot, ``c_f_pointer`` alias and copy per leaf of ``st``, descending into nested records.
    ``inst_path`` is the Fortran access path, ``flat_prefix`` the C-ABI naming root, ``intent`` the outer dummy's.

    A scalar member whose flat name is also a shape extent (``shape_syms``) is forwarded ONCE, by value: a length-1
    pointer would declare the name twice and give the array shapes a pointer."""
    # The caller has no slot for a pointer to a record. Without a default initialiser its status is undefined, and the
    # binding asks for it (``associated(p_patch%comm_pat_c)``).
    parts.copy_in.extend(f"  nullify({inst_path}%{h.name})" for h in st.handles if h.alloc == "pointer")
    for m in st.members:
        if m.struct_name:
            if m.rank == 0:
                # Scalar nested record: descend in place, no index/alloc.
                nested = iface.struct_types[m.struct_name]
                _emit_struct_members_recursive(
                    iface,
                    nested,
                    f"{inst_path}%{m.name}",
                    f"{flat_prefix}_{m.name}",
                    intent,
                    parts,
                    shape_syms,
                    dbuf_map,
                    written,
                )
            elif _is_value_record(iface, m.struct_name):
                # Array of a value record: scatter element-wise.
                _emit_value_record_array(
                    iface,
                    m.struct_name,
                    m.rank,
                    f"{inst_path}%{m.name}",
                    f"{flat_prefix}_{m.name}",
                    intent,
                    parts,
                    fixed=not any(s in ("?", "*", ":") for s in m.shape),
                )
            elif dbuf_map and (inst_path, m.name) in dbuf_map:
                # ICON double-buffer AoR: bridge split into per-time-level lanes.
                _emit_double_buffer_member(
                    inst_path,
                    m.name,
                    dbuf_map[(inst_path, m.name)],
                    parts,
                )
            else:
                # Array of a container record: ICON ocean kernels are
                # single-patch, so allocate size 1 and descend into (1).
                parts.copy_in.append(f"  allocate({inst_path}%{m.name}(1))")
                nested = iface.struct_types[m.struct_name]
                _emit_struct_members_recursive(
                    iface,
                    nested,
                    f"{inst_path}%{m.name}(1)",
                    f"{flat_prefix}_{m.name}",
                    intent,
                    parts,
                    shape_syms,
                    dbuf_map,
                    written,
                )
            continue
        flat_name = f"{flat_prefix}_{m.name}"
        if m.rank == 0 and intent in ("in", "") and flat_name in shape_syms:
            # Also a flat-array-dummy extent: one shared by-value arg.
            if not intent and flat_name.lower() in written:
                raise UnsupportedShimInterfaceError(
                    f"bind(c) shim: the kernel writes {inst_path + '%' + m.name!r}, which sizes an array and whose "
                    "dummy has no INTENT, so it crosses by value and the new value would be lost. That is unsupported."
                )
            parts.value_arg(flat_name, cast(str, m.fortran_type))
            parts.copy_in.append(f"  {inst_path}%{m.name} = {flat_name}")
            continue
        ptr_name = f"{flat_name}_p"
        is_dynamic = any(s in ("?", "*", ":") for s in m.shape)
        lb_names: list[str] = []
        ext_names = []
        if is_dynamic:
            # Per dim the lower bound, then the extent, ahead of the pointer: ICON allocates refinement-control
            # index arrays at (min_rl:max_rl) and reads them at negative rl, so a lower bound of 1 is wrong.
            lb_names = [f"{flat_name}_lb{i}" for i in range(m.rank)]
            ext_names = [f"{flat_name}_d{i}" for i in range(m.rank)]
            for lb, en in zip(lb_names, ext_names, strict=False):
                parts.value_arg(lb)
                parts.value_arg(en)
        parts.pointer_arg(ptr_name)
        if m.rank == 0:
            parts.decls_local.append(f"  {m.fortran_type}, pointer :: {flat_name}(:)")
            parts.c_f_calls.append(f"  call c_f_pointer({ptr_name}, {flat_name}, [1])")
        else:
            parts.decls_local.append(f"  {m.fortran_type}, pointer :: {flat_name}{deferred_dims(len(m.shape))}")
            shape_tok = "[" + ", ".join(ext_names) + "]" if is_dynamic else _shape_literal(m.shape)
            parts.c_f_calls.append(f"  call c_f_pointer({ptr_name}, {flat_name}, {shape_tok})")
        if is_dynamic and m.rank > 0:
            # The bridge can't tell POINTER from ALLOCATABLE on a box, so always ``allocate`` and copy rather than
            # pointer-assign.  Allocate at the TRUE bounds so lbound() matches offset_<member>_d<i>; the whole-array
            # copy from the 1-based flat is by position.
            bounds_tok = (
                "(" + ", ".join(f"{lb} : {lb} + {en} - 1" for lb, en in zip(lb_names, ext_names, strict=False)) + ")"
            )
            parts.copy_in.append(f"  allocate({inst_path}%{m.name}{bounds_tok})")
            if intent in ("in", "inout", ""):
                parts.copy_in.append(f"  {inst_path}%{m.name} = {flat_name}")
            if intent != "in":
                parts.copy_out.append(f"  {flat_name} = {inst_path}%{m.name}")
            continue
        element = f"{flat_name}(1)" if m.rank == 0 else flat_name
        if intent in ("in", "inout", ""):
            parts.copy_in.append(f"  {inst_path}%{m.name} = {element}")
        if intent != "in":
            parts.copy_out.append(f"  {element} = {inst_path}%{m.name}")


def _emit_struct_arg(
    a: OriginalArg,
    st: DerivedType,
    iface: OriginalInterface,
    parts: _ShimParts,
    shape_syms: Sequence[str],
    dbuf_map: dict | None = None,
    written: frozenset[str] = frozenset(),
) -> None:
    """Derived-type dummy: a local ``type(<struct>), target :: <name>`` assembled from one C-ABI slot per leaf
    (transitively).  Static-shape leaves copy element-wise per :attr:`OriginalArg.intent`, dynamic-shape leaves are
    allocated and copied."""
    if a.rank > 0:
        assert a.struct_type is not None
        if not _is_value_record(iface, a.struct_type):
            raise UnsupportedShimInterfaceError(
                f"bind(c) shim: dummy {a.name!r} is an array (rank {a.rank}) of the "
                f"container record {a.struct_type!r}; only arrays of flat value "
                f"records (every member a static-shape leaf) are reconstructed "
                f"element-wise today."
            )
        _emit_value_record_array(iface, a.struct_type, a.rank, a.name, a.name, a.intent, parts)
        parts.decls_local.append(f"  {a.fortran_type}, allocatable, target :: {a.name}{deferred_dims(a.rank)}")
    else:
        _emit_struct_members_recursive(iface, st, a.name, a.name, a.intent, parts, shape_syms, dbuf_map, written)
        parts.decls_local.append(f"  {a.fortran_type}, target :: {a.name}")
    parts.call_args.append(a.name)


def _emit_module_symbol_forward(
    module_symbol_forward: Sequence[tuple[str, str, str, int]],
    parts: _ShimParts,
    use_lines: list[str],
) -> None:
    """Per ``(module, member, dtype, rank)``, let the caller write the INNER library's copy of the module variable:
    each shared library has its own, so an outer-library write never reaches this one.  A scalar is passed by value,
    a static-shape array by pointer, both assigned in ``copy_in`` ahead of the ``<entry>_dace`` call."""
    seen_use_aliases = set()
    for module, member, dtype, rank in module_symbol_forward:
        ftype = fortran_c_type(dtype)
        # Same module may repeat -- collapse into one `only:` list per module.
        alias = f"{member}__sink"
        if alias not in seen_use_aliases:
            use_lines.append(f"  use {module}, only: {alias} => {member}")
            seen_use_aliases.add(alias)
        if rank == 0:
            arg = f"{member}_arg"
            parts.value_arg(arg, ftype)
            parts.copy_in.append(f"  {alias} = {arg}")
        else:
            ptr = f"{member}_p"
            local = f"{member}_buf"
            parts.pointer_arg(ptr)
            parts.decls_local.append(f"  {ftype}, pointer :: {local}({', '.join([':'] * rank)})")
            shape_args = ", ".join(f"size({alias}, dim={d + 1})" for d in range(rank))
            parts.c_f_calls.append(f"  call c_f_pointer({ptr}, {local}, [{shape_args}])")
            parts.copy_in.append(f"  {alias} = {local}")


def scalar_pointer_members(iface: OriginalInterface) -> frozenset:
    """Flat names of rank-0 struct members this shim takes as a
    ``c_ptr, value`` POINTER rather than BY VALUE.

    A caller marshalling a struct arg to this shim (``emit_library``
    ``per_member_soa``/``dynamic_extents_abi``) MUST pass a pointer for
    these, even if it holds the member as an SDFG symbol -- passing the
    raw value where the shim expects ``c_ptr`` reinterprets the int as
    an address.

    Mirrors :func:`_emit_struct_members_recursive`'s routing, including arrays of container records: only a
    read-only member that's ALSO a flat-array-dummy extent
    (``flat_name in shape_syms``) crosses by value; every other rank-0
    member is a pointer.
    """
    shape_syms = set(_free_shape_symbols(iface))
    out: set = set()

    def walk(st: DerivedType, flat_prefix: str, intent: str) -> None:
        for m in st.members:
            flat_name = f"{flat_prefix}_{m.name}"
            if m.struct_name:
                if m.rank == 0 or not _is_value_record(iface, m.struct_name):
                    walk(iface.struct_types[m.struct_name], flat_name, intent)
                continue
            if m.rank == 0 and not (intent in ("in", "") and flat_name in shape_syms):
                out.add(flat_name)

    for a in iface.args:
        if a.struct_type is None or a.rank != 0:
            continue
        walk(iface.struct_types[a.struct_type], a.name, a.intent)
    return frozenset(out)


def emit_bind_c_shim(
    iface: OriginalInterface,
    out_path: str | Path,
    debug_prints: bool = False,
    module_symbol_forward: Sequence[tuple[str, str, str, int]] = (),
    plan: FlattenPlan | None = None,
    written_scalars: Collection[str] = (),
) -> Path:
    """Emit ``<entry>_c.f90`` -- a thin ``bind(c)`` wrapper that calls the binding module's ``<entry>_dace`` and
    then ``<entry>_dace_finalize()``.

    Scalar inputs cross by value, the other scalars as ``c_ptr`` to a length-1 array, arrays as ``c_ptr`` after their
    extents, a derived-type dummy as one slot per leaf member.

    :param iface: the caller-facing interface.
    :param out_path: file to write.
    :param debug_prints: trace each step of the shim on stderr.
    :param module_symbol_forward: ``(module, member, dtype, rank)`` module variables the caller passes in.
    :param plan: flatten plan, needed to rebuild double-buffer members.
    :param written_scalars: names the kernel writes, of scalar dummies and of flat record members (``s_n``).
    :raises UnsupportedShimInterfaceError: on a struct shape the shim can't handle, or a written by-value dummy.
    """
    # Validate every struct dummy (transitively) has only handleable leaves.
    for a in iface.args:
        if a.struct_type is None:
            continue
        st = iface.struct_types.get(a.struct_type)
        if st is None:
            raise UnsupportedShimInterfaceError(
                f"bind(c) shim: dummy {a.name!r} is type {a.fortran_type} "
                f"but no layout was recorded for {a.struct_type!r} in "
                f"OriginalInterface.struct_types.  Supply a hand-authored "
                f"interface with the member list."
            )
        _validate_struct_layout_recursive(iface, st, a.name, a.name)

    entry = iface.entry
    c_name = f"{entry}_c"
    bind_mod = f"{entry}_dace_bindings"

    parts = _ShimParts()
    struct_use_lines: list[str] = []
    shape_syms = _free_shape_symbols(iface)
    dbuf_map = _build_dbuf_map(plan)
    extents = _extent_names(iface)
    written = frozenset(name.lower() for name in written_scalars)
    for a in iface.args:
        if a.struct_type is None:
            _emit_flat_arg(a, parts, extents, written)
            continue
        st = iface.struct_types[a.struct_type]
        _emit_struct_arg(a, st, iface, parts, shape_syms, dbuf_map, written)
        for type_name in (a.struct_type, *_nested_struct_names(iface, st)):
            struct_use_lines.append(_struct_module_use(iface, type_name))
    struct_use_lines = [u for u in dict.fromkeys(struct_use_lines) if u]

    # Module-variable shape extents (``tracer(nproma, n_zlev)``) are by-value C args, PREPENDED so they precede the
    # array pointers that need them.  Struct shape constants ride the struct's module use-line instead.
    shape_args = [sym for sym in shape_syms if sym not in parts.header_args]
    parts.header_args = shape_args + parts.header_args
    parts.decls_value = [f"  integer(c_int), value :: {sym}" for sym in shape_args] + parts.decls_value

    module_forward_use_lines: list[str] = []
    _emit_module_symbol_forward(module_symbol_forward, parts, module_forward_use_lines)

    decl_block = "\n".join(parts.decls_value + parts.decls_ptr + parts.decls_local)
    body_parts: list[str] = []

    def trace(message: str) -> None:
        if debug_prints:
            body_parts.extend((f"  write(0, *) '[{c_name}] {message}'", "  flush(0)"))

    trace("enter")
    if parts.c_f_calls:
        body_parts.append("\n".join(parts.c_f_calls))
        trace("c_f_pointer done")
    if parts.copy_in:
        body_parts.append("\n".join(parts.copy_in))
        trace("copy-in done")
    trace(f"about to call {entry}_dace")
    body_parts.append(f"  call {entry}_dace({', '.join(parts.call_args)})")
    trace(f"{entry}_dace returned")
    if parts.copy_out:
        body_parts.append("\n".join(parts.copy_out))
        trace("copy-out done")
    body_parts.append(f"  call {entry}_dace_finalize()")
    trace("finalize done")
    body_block = "\n".join(body_parts)

    use_lines = [
        # `, intrinsic` forces the real module even if a USE-imported
        # source stubs iso_c_binding.
        "  use, intrinsic :: iso_c_binding",
        *struct_use_lines,
        *module_forward_use_lines,
        f"  use {bind_mod}, only: {entry}_dace, {entry}_dace_finalize",
    ]
    lines = [
        "! AUTO-GENERATED by dace_fortran.bindings.bind_c_shim -- do not edit.",
        f"! bind(c) shim around module procedure {bind_mod}::{entry}_dace.",
        f"subroutine {c_name}({', '.join(parts.header_args)}) bind(c, name='{c_name}')",
        *use_lines,
        "  implicit none",
        decl_block,
        body_block,
        f"end subroutine {c_name}",
        "",
    ]

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    # Same renaming as the binding module, so a long ``use``d name still matches.
    out_file.write_text(shorten_long_idents("\n".join(lines)))
    return out_file
