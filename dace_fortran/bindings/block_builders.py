# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Named block builders -- one function per Fortran section of the generated wrapper
module.  Each takes the canonical bundle ``(frozen, iface, plan)`` (or a subset) and
returns one rendered string.  Flattening-plan logic lives in ``loop_copy.py``, called
from ``build_wrapper_body`` / ``build_wrapper_tail``."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Collection, Container, Mapping, Sequence
from dataclasses import replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from dace_fortran.bindings.acc_transfers import Directive
from dace_fortran.bindings.flatten_plan import (
    FlattenPlan,
    FlattenRecipe,
    strip_index_args,
)
from dace_fortran.bindings.fortran_interface import (
    LOGICAL_DTYPES,
    DerivedType,
    OriginalArg,
    OriginalInterface,
    fortran_c_type,
)
from dace_fortran.bindings.frozen_signature import FrozenArg, FrozenArgKind, FrozenSignature, ModuleOrigin
from dace_fortran.bindings.loop_copy import (
    record_arrays,
    render_alias_calls,
    render_aos_alloc_pack_in,
    render_aos_alloc_pack_out,
    render_copy_in_loop,
    render_copy_out_loop,
)

if TYPE_CHECKING:
    from dace_fortran.bindings.acc_transfers import AccTransferPlan

#: gfortran caps identifiers at 63 chars (no flag to lift it); longer generated names must be renamed.
_FORTRAN_IDENT_LIMIT = 63
_BIND_NAME_OR_IDENT = re.compile(r"(bind\(c, name='[^']*')|\b[A-Za-z_]\w*")


def shorten_long_idents(src: str, limit: int = _FORTRAN_IDENT_LIMIT) -> str:
    """Rename every identifier longer than ``limit`` to a unique, deterministic ``<=limit`` form.
    Safe because these names are Fortran-internal: the C ABI is positional and ``bind(c, name=...)``
    literals, which name the linked symbols, are kept. The blake2b digest keeps renames stable across runs and disambiguates shared truncated stems."""
    all_idents = set(re.findall(r"[A-Za-z_]\w*", src))
    long_idents = sorted(i for i in all_idents if len(i) > limit)
    if not long_idents:
        return src
    used = set(all_idents)
    rename: dict[str, str] = {}
    for name in long_idents:
        digest = hashlib.blake2b(name.encode(), digest_size=4).hexdigest()  # 8 hex chars
        short = f"{name[: limit - 9]}_{digest}"
        while short in used:  # digest collision -- vanishingly unlikely; re-hash
            digest = hashlib.blake2b((short + name).encode(), digest_size=4).hexdigest()
            short = f"{name[: limit - 9]}_{digest}"
        rename[name] = short
        used.add(short)
    return _BIND_NAME_OR_IDENT.sub(lambda m: m[0] if m[1] else rename.get(m[0], m[0]), src)


_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"


def _load(name: str) -> str:
    return (_TEMPLATE_DIR / name).read_text()


# ---------------------------------------------------------------------------
# bind(c) interface block
# ---------------------------------------------------------------------------


def build_c_interface(
    frozen: FrozenSignature,
    iface: OriginalInterface,
    dace_arglist: tuple = (),
    init_symbols: Sequence[str] | None = None,
) -> str:
    """Render the ``interface ... end interface`` block declaring the three C
    entry points the compiled SDFG exports (template: ``templates/c_interface.f90.in``)."""
    tpl = _load("c_interface.f90.in")
    header_lines: list[str] = []
    body_lines: list[str] = []
    for a in _dace_call_order(frozen, dace_arglist):
        if isinstance(a, str):
            # Shape-only free symbol: pass-by-value int, except pgrid symbols
            # (dace_user_comm/dace_user_comm_size) which have non-int dtypes.
            header_lines.append(f"      {a}")
            body_lines.append(f"      {_init_symbol_decl(a, frozen)} :: {a}")
            continue
        header_lines.append(f"      {a.sdfg_name}")
        if a.rank > 0:
            # Array, or length-1 wrapper for a scalar OUTPUT -- either way DaCe passes a pointer.
            body_lines.append(f"      type(c_ptr), value :: {a.sdfg_name}")
        elif a.kind is FrozenArgKind.SYMBOL:
            # Free symbol, pass-by-value int of its own width -- must match the
            # wrapper-local decl build_wrapper_head emits for it.
            body_lines.append(f"      {fortran_c_type(a.dtype)}, value :: {a.sdfg_name}")
        elif a.kind is FrozenArgKind.MPI_COMM:
            # MPI_Comm is a pointer-sized handle (OpenMPI ompi_communicator_t*) --
            # binds as type(c_ptr), value; wrapper feeds it the MPI_Comm_f2c result.
            body_lines.append(f"      type(c_ptr), value :: {a.sdfg_name}")
        elif a.kind is FrozenArgKind.SCALAR:
            # Scalar input is a non-transient SDFG Scalar -- DaCe passes by value,
            # so the Fortran interface must bind by value too (not c_ptr).
            body_lines.append(f"      {fortran_c_type(a.dtype)}, value :: {a.sdfg_name}")
        else:
            body_lines.append(f"      type(c_ptr), value :: {a.sdfg_name}")
    init_syms = _init_sym_names(frozen, init_symbols)
    init_arg_decls = "".join(f"      {_init_symbol_decl(s, frozen)} :: {s}\n" for s in init_syms)
    rendered = tpl.format(
        entry=iface.entry,
        c_arg_decls=",  &\n".join(header_lines),
        c_arg_decls_body="\n".join(body_lines),
        init_args=", ".join(init_syms),
        init_arg_decls=init_arg_decls,
    )
    if any(a.kind is FrozenArgKind.MPI_COMM for a in frozen.args) or frozen.user_comm_source:
        # Splice MPI_Comm_f2c into the interface block so the wrapper can convert
        # the Fortran integer handle to the C MPI_Comm the SDFG entry expects.
        rendered = rendered.replace("  end interface", _MPI_COMM_F2C_IFACE + _MPI_COMM_SIZE_IFACE + "  end interface")
    return rendered


# User process-grid symbols; special-cased since FrozenSignature.free_symbols carries names only.
_USER_COMM_SYMBOL_NAME = "dace_user_comm"
_USER_COMM_SIZE_SYMBOL_NAME = "dace_user_comm_size"

_INIT_SYMBOL_DECL_OVERRIDES = {
    _USER_COMM_SYMBOL_NAME: "type(c_ptr), value",
    _USER_COMM_SIZE_SYMBOL_NAME: "integer(c_long_long), value",
}


def _init_symbol_decl(sym: str, frozen: FrozenSignature | None = None) -> str:
    """Fortran bind(c) decl for one __dace_init free-symbol parameter.
    Resolution order: (1) _INIT_SYMBOL_DECL_OVERRIDES pgrid symbols, (2) matching
    frozen.args dtype when also a kernel arg (must match what DaCe codegen emits),
    (3) default integer(c_int), value."""
    if sym in _INIT_SYMBOL_DECL_OVERRIDES:
        return _INIT_SYMBOL_DECL_OVERRIDES[sym]
    if frozen is not None:
        for a in frozen.args:
            if a.sdfg_name == sym and a.kind in (FrozenArgKind.SYMBOL, FrozenArgKind.SCALAR):
                return f"{fortran_c_type(a.dtype)}, value"
    return "integer(c_int), value"


# MPI_Comm_f2c converts the Fortran integer handle to C's pointer-sized MPI_Comm (OpenMPI).
_MPI_COMM_F2C_IFACE = """
    function dace_mpi_comm_f2c(fcomm) bind(c, name='MPI_Comm_f2c')
      import :: c_int, c_ptr
      integer(c_int), value :: fcomm
      type(c_ptr) :: dace_mpi_comm_f2c
    end function
"""

# MPI_Comm_size sizes __user_pgrid before dace_init; bound via a static size_buf(1)
# to avoid MPI_Comm <-> c_ptr confusion.
_MPI_COMM_SIZE_IFACE = """
    function dace_mpi_comm_size(comm, size) bind(c, name='MPI_Comm_size')
      import :: c_ptr, c_int
      type(c_ptr), value :: comm
      integer(c_int) :: size
      integer(c_int) :: dace_mpi_comm_size
    end function
"""


def _mpi_comm_local(sdfg_name: str) -> str:
    """Wrapper-local c_ptr name holding the MPI_Comm_f2c result (distinct from the
    caller's integer dummy of the same name)."""
    return f"{sdfg_name}__commc"


def _free_sym_names(frozen: FrozenSignature) -> list:
    """Free symbols DaCe folds into __program (shape symbols like n), sorted,
    excluding those already a frozen.args entry or DaCe-internal.
    Use _init_sym_names for __dace_init instead -- it passes every free symbol, including kernel args."""
    argnames = {a.sdfg_name for a in frozen.args}
    return sorted(s for s in frozen.free_symbols if s not in argnames and not s.startswith("__dace"))


def _init_sym_names(frozen: FrozenSignature, init_symbols: Sequence[str] | None = None) -> list:
    """Symbol list for __dace_init_<entry>.

    ``init_symbols`` is the parameter list the compiled library's ``__dace_init`` really declares (read from its
    generated header): DaCe's init routine takes only the symbols its generated code uses, which can be fewer than
    the SDFG's free symbols (a symbol only in the shape of an array no state touches is free but unused), and a
    positional call with the wrong list misbinds every later argument.  Without it, fall back to every free symbol
    (alphabetically), even ones that are also a kernel arg."""
    if init_symbols is not None:
        return list(init_symbols)
    return sorted(s for s in frozen.free_symbols if not s.startswith("__dace"))


def _dace_call_order(frozen: FrozenSignature, dace_arglist: Sequence[str]) -> list[FrozenArg | str]:
    """The exact __program_<entry> argument order DaCe codegen emitted
    (dace_arglist = CompiledSDFG._sig). Each name resolves to its FrozenArg;
    unmatched names are free symbols, yielded as str. No dace_arglist -> falls
    back to frozen.args order then sorted free symbols."""
    by_name = {a.sdfg_name: a for a in frozen.args}
    if dace_arglist:
        return [by_name.get(n, n) for n in dace_arglist]
    return [*frozen.args, *_free_sym_names(frozen)]


def _module_arg_aliasable(a: FrozenArg) -> bool:
    """True when an orphan module-global array can be zero-copy aliased via a
    ``pointer, contiguous`` local and ``X => X__mod`` instead of a deep copy.

    Criteria: rank > 0, host storage
    is deferred (allocatable/pointer) and already allocated by the caller, and
    the kernel does not allocate the array.
    Read-only or inout intent is allowed; out-only still falls back to copy.
    """
    from dace_fortran.bindings.frozen_signature import FrozenArg

    if not isinstance(a, FrozenArg):
        return False
    if a.kind is not FrozenArgKind.ARRAY or a.rank <= 0:
        return False
    if a.global_alloc_inside:
        return False
    if not (a.module_origin_allocatable or a.module_origin_pointer):
        return False
    return a.intent != "out"


# ---------------------------------------------------------------------------
# Ref-counted handle state
# ---------------------------------------------------------------------------


def build_handle_state(iface: OriginalInterface) -> str:
    """Render the module-level dace_handle + init_count declarations
    (template: templates/handle_state.f90.in) -- save-scoped, shared by
    <entry>_dace and <entry>_dace_finalize."""
    return _load("handle_state.f90.in").format(entry=iface.entry)


# ---------------------------------------------------------------------------
# Wrapper head  --  dummy decls, flat pointer / scratch decls, symbol / iter locals
# ---------------------------------------------------------------------------


def _enum_args(iface: OriginalInterface, enum_maps: dict) -> dict:
    """Filter enum_maps ({arg_name: {literal_lower: int}}) down to the iface's
    actual outer dummies (case-insensitive match); an unmatched key is silently
    dropped (dummy may have been renamed/eliminated by a later bridge pass)."""
    if not enum_maps:
        return {}
    iface_names = {a.name.lower() for a in iface.args}
    return {a: m for a, m in enum_maps.items() if a.lower() in iface_names}


def _enum_local_name(arg_name: str) -> str:
    """Local INTEGER scratch name for an enum-mapped CHARACTER dummy. Uses the
    dace_enum_<arg> prefix -- the dace_ namespace is reserved for bridge-emitted
    identifiers, so this can't collide with user kernel variables."""
    return f"dace_enum_{arg_name}"


def _enum_literal_case_clause(literal: str) -> str:
    """Render the CASE ('lower', 'UPPER') Fortran list for one enum literal --
    matches QE's ``flag == 'c' .OR. flag == 'C'`` shape collapsed to one entry."""
    lower = literal.lower()
    upper = literal.upper()
    if lower == upper:  # digits / symbols
        return f"CASE ('{lower}')"
    return f"CASE ('{lower}', '{upper}')"


def _optional_local_name(sdfg_name: str) -> str:
    """Wrapper-local holding a forwarded OPTIONAL outer dummy's data. Referencing
    an absent optional directly is undefined, so this local is set from the actual
    when present(), else a degenerate zero, keeping the SDFG's storage always valid."""
    return f"{sdfg_name}__opt"


def _optional_array_dummy(fa: FrozenArg) -> bool:
    """Whether a forwarded optional dummy carries an array (rank > 0) actual."""
    return fa.kind is FrozenArgKind.ARRAY or fa.rank > 0


def _optional_outer_dummies(frozen: FrozenSignature, iface: OriginalInterface) -> list:
    """(OriginalArg, FrozenArg) pairs for every OPTIONAL outer dummy the SDFG
    branches on via <name>_present. Scalars forward through a value local, arrays
    through a contiguous pointer local -- either way the SDFG never sees the outer
    dummy itself, whose storage and descriptor are undefined while absent."""
    optional_names = {a.name.lower() for a in iface.args if a.optional}
    if not optional_names:
        return []
    by_name = {a.name.lower(): a for a in iface.args}
    pairs = []
    for fa in frozen.args:
        if fa.kind not in (FrozenArgKind.SCALAR, FrozenArgKind.ARRAY):
            continue
        fn = (fa.fortran_name or "").lower()
        if fn in optional_names:
            pairs.append((by_name[fn], fa))
    return pairs


def _optional_absent_scratch(sdfg_name: str) -> str:
    """Degenerate target an ABSENT optional array's pointer local aliases, so the
    SDFG always receives valid storage for a region it never enters."""
    return f"{sdfg_name}__optabs"


def _dummy_storage(a: OriginalArg, frozen: FrozenSignature) -> str:
    """How the wrapper declares dummy ``a``: 'allocatable', 'pointer' or '' for a plain target. An interface written by
    hand may leave the attribute out: a dummy whose status the kernel asks is then a POINTER."""
    return a.alloc or ("pointer" if f"{a.name}_allocated" in frozen.free_symbols else "")


def build_wrapper_head(
    frozen: FrozenSignature, iface: OriginalInterface, plan: FlattenPlan, enum_maps: dict | None = None
) -> str:
    """Render the <entry>_dace subroutine header + declaration section
    (template: templates/wrapper_head.f90.in). Walks plan.entries: aliasable
    recipes -> pointer decl, non-aliasable -> allocatable/target scratch decl.
    Free symbols not already outer dummies become local integer(c_int) scalars."""
    tpl = _load("wrapper_head.f90.in")
    outer_dummy_names = [a.name for a in iface.args]
    outer_dummy_set = set(outer_dummy_names)
    enum_args = _enum_args(iface, enum_maps or {})

    # Enum-mapped arg: SDFG side is INTEGER, caller surface stays CHARACTER(LEN=N).
    # Override fortran_type and drop target (character dummy needs no c_loc --
    # the converted INTEGER local is what reaches the SDFG).
    def _outer_decl(a: OriginalArg) -> str:
        if a.name.lower() in enum_args:
            literals = enum_args[a.name.lower()]
            max_len = max((len(lit) for lit in literals), default=1)
            return f"    character(len={max_len}), intent({a.intent or 'in'}) :: {a.name}"
        opt = ", optional" if a.optional else ""
        storage = _dummy_storage(a, frozen)
        attr = {"pointer": "pointer", "allocatable": "allocatable, target", "": "target"}[storage]
        # INTENT(OUT) would free the caller's ALLOCATABLE at entry, and the kernel writes into its memory.
        intent = "inout" if storage and a.intent == "out" else a.intent or "inout"
        return (
            f"    {a.fortran_type},"
            f" intent({intent}), {attr}{opt} :: {a.name}"
            f"{_dim_spec(a.shape, {d.lower() for d in outer_dummy_names})}"
        )

    outer_dummy_decls = "\n".join(_outer_decl(a) for a in iface.args)

    # One integer(c_int) scratch per enum-mapped arg holds the SELECT CASE result
    # the SDFG receives: declared here, populated in the body, passed in the tail.
    enum_local_decls = "\n".join(
        f"    integer(c_int) :: {_enum_local_name(a.name)}" for a in iface.args if a.name.lower() in enum_args
    )

    flat_ptr_lines: list[str] = []
    scratch_lines: list[str] = []
    # Dtypes needing a presence_scratch_<dtype>(1) target: the degenerate binding
    # an ABSENT member's flat POINTER remaps onto (copy-in guard's ELSE branch).
    guard_scratch_dtypes: set = set()
    max_loop_rank = 0
    for entry in live_entries(frozen, plan):
        r = entry.recipe
        ftype = fortran_c_type(r.scratch_dtype)
        # Rank-0 member takes no array spec -- ``real :: x()`` is invalid Fortran.
        shape_dims = ("(" + ", ".join(":" for _ in range(r.rank)) + ")") if r.rank > 0 else ""
        if r.aliasable:
            for flat in r.flat_names:
                flat_ptr_lines.append(f"    {ftype}, pointer :: {flat}{shape_dims}")
            if _recipe_presence_guard(iface, r):
                guard_scratch_dtypes.add(r.scratch_dtype)
        else:
            if r.rank > 0:
                max_loop_rank = max(max_loop_rank, r.rank)
            for flat in r.flat_names:
                scratch_lines.append(f"    {ftype}, allocatable, target :: {flat}{shape_dims}")

    for dt in sorted(guard_scratch_dtypes):
        flat_ptr_lines.append(f"    {fortran_c_type(dt)}, target :: {_presence_scratch_name(dt)}(1)")

    # A free symbol that's also a frozen arg must use that arg's C type (e.g.
    # int64 extents) -- a hardcoded integer(c_int) local mismatches the bind(c) dummy.
    sym_dtype = {a.sdfg_name: a.dtype for a in frozen.args if a.kind in (FrozenArgKind.SCALAR, FrozenArgKind.SYMBOL)}
    # A rank-0 struct member is BOTH a flat companion and a free symbol wanted by
    # value -- skip re-declaring it here (duplicate "already has basic type" error).
    # LIVE entries only: a dead entry declares no companion, so a same-named free
    # symbol still needs its own scalar decl here.
    flat_names = {f for entry in live_entries(frozen, plan) for f in entry.recipe.flat_names}
    # A symbol that's also an orphan/AoS module-global arg already has a target
    # local from those paths -- skip it here (duplicate decl error otherwise).
    module_arg_names = {a.sdfg_name for a, _m, _mem in _orphan_module_args(frozen, iface, plan)} | {
        a.sdfg_name for a in _aos_module_args(frozen)
    }

    def _local_decl(s: str) -> str:
        """Wrapper-local Fortran decl for one free symbol. Mirrors build_c_interface's
        init_arg_decls overrides so pgrid params are typed consistently."""
        if s == _USER_COMM_SYMBOL_NAME:
            return "type(c_ptr)"
        if s == _USER_COMM_SIZE_SYMBOL_NAME:
            return "integer(c_long_long)"
        return fortran_c_type(sym_dtype.get(s, "int32"))

    symbol_decls = "\n".join(
        f"    {_local_decl(s)} :: {s}"
        for s in frozen.free_symbols
        if s not in outer_dummy_set and s not in flat_names and s not in module_arg_names
    )
    if max_loop_rank:
        iter_decl = "    integer(c_int) :: " + ", ".join(f"i{d + 1}" for d in range(max_loop_rank))
        symbol_decls = (symbol_decls + "\n" + iter_decl) if symbol_decls else iter_decl

    # Orphan module-global args: wrapper-local target per arg, filled from the
    # renamed module import in build_wrapper_body.  Aliasable contiguous arrays
    # use a pointer local to avoid the deep copy; scalars and non-aliasable arrays
    # keep an allocatable/target scratch.
    for a, _mod, _member in _orphan_module_args(frozen, iface, plan):
        ftype = fortran_c_type(a.dtype)
        spec = "(" + ", ".join(":" for _ in range(a.rank)) + ")" if a.rank > 0 else ""
        if _module_arg_aliasable(a):
            scratch_lines.append(f"    {ftype}, pointer, contiguous :: {a.sdfg_name}{spec}")
        elif a.rank > 0:
            scratch_lines.append(f"    {ftype}, allocatable, target :: {a.sdfg_name}{spec}")
        else:
            scratch_lines.append(f"    {ftype}, target :: {a.sdfg_name}")

    # AoS-struct component SoA buffers: allocatable/target per arg + loop index +
    # one cap per member dim (filled in build_wrapper_body, drained in build_wrapper_tail).
    for a in _aos_module_args(frozen):
        ftype = fortran_c_type(a.dtype)
        spec = "(" + ", ".join(":" for _ in range(a.rank)) + ")" if a.rank else ""
        scratch_lines.append(f"    {ftype}, allocatable, target :: {a.sdfg_name}{spec}")
        its, caps, _mrank, _elem = _aos_loop_pieces(a)
        int_names = its + caps  # scalar-struct (outer_rank 0): no loop vars
        if int_names:
            scratch_lines.append(f"    integer(c_int) :: {', '.join(int_names)}")

    # Absent-optional data buffers with no host source: a degenerate local.
    for a in _unsourced_array_args(frozen, iface, plan):
        ftype = fortran_c_type(a.dtype)
        spec = "(" + ", ".join(":" for _ in range(a.rank)) + ")"
        scratch_lines.append(f"    {ftype}, allocatable, target :: {a.sdfg_name}{spec}")

    for a in frozen.args:
        if a.sdfg_name in frozen.symbol_outputs:
            scratch_lines.append(f"    {fortran_c_type(a.dtype)}, target :: {a.sdfg_name}")

    # Unsourced scalar optionals + undeclared shape symbols (decl only; values
    # written in build_wrapper_body).
    for name, ftype, _rhs in _extra_local_symbols(frozen, iface, plan):
        scratch_lines.append(f"    {ftype} :: {name}")

    # Guarded scalar locals for FORWARDED optional dummies, so an omitted optional
    # is never referenced. Filled in build_wrapper_body, passed in build_wrapper_tail.
    for _oa, fa in _optional_outer_dummies(frozen, iface):
        local = _optional_local_name(fa.sdfg_name)
        ftype = fortran_c_type(fa.dtype)
        if _optional_array_dummy(fa):
            spec = "(" + ", ".join(":" for _ in range(fa.rank)) + ")"
            scratch_lines.append(f"    {ftype}, pointer, contiguous :: {local}{spec}")
            scratch_lines.append(f"    {ftype}, allocatable, target :: {_optional_absent_scratch(fa.sdfg_name)}{spec}")
        else:
            scratch_lines.append(f"    {ftype} :: {local}")

    # One type(c_ptr) local per communicator arg, holding the MPI_Comm_f2c result
    # fed to the SDFG call (outer dummy stays the caller's Fortran integer handle).
    for a in frozen.args:
        if a.kind is FrozenArgKind.MPI_COMM:
            scratch_lines.append(f"    type(c_ptr) :: {_mpi_comm_local(a.sdfg_name)}")
    # Pgrid path (replaces the opaque-MPI_Comm scalar arg above): scratch for the
    # MPI_Comm_size return + the call's error code. __user_comm(_size) are declared
    # above in symbol_decls.
    if frozen.user_comm_source:
        scratch_lines.append("    integer(c_int) :: dace_user_comm_size_buf")
        scratch_lines.append("    integer(c_int) :: dace_user_comm_size_err")
    if enum_local_decls:
        scratch_lines.append(enum_local_decls)

    return tpl.format(
        entry=iface.entry,
        outer_dummy_list=", ".join(outer_dummy_names),
        outer_dummy_decls=outer_dummy_decls or "    ! (no dummies)",
        flat_ptr_decls="\n".join(flat_ptr_lines) or "    ! (no flat pointers)",
        scratch_decls="\n".join(scratch_lines) or "    ! (no scratch)",
        symbol_decls=symbol_decls or "    ! (no free symbols)",
    )


# ---------------------------------------------------------------------------
# Wrapper body  --  per-entry alias calls / copy-in loops, symbol population
# ---------------------------------------------------------------------------


class SymbolBlocks(NamedTuple):
    early: list[str]
    late: list[str]


def partition_symbol_blocks(sym_lines: list[str], buffer_names: Collection[str]) -> SymbolBlocks:
    """Split symbol-population lines into ``(early, late)`` by buffer dependency.

    A shape sym read from a module global/dummy/constant is assigned BEFORE the
    buffer allocates (early); a sym reading the size/lbound of a buffer this wrapper
    allocates can only be assigned AFTER (late). Some assigns are a 5-line
    ``if (g) then / sym=<shape> / else / sym=0 / end if`` guard block whose true-branch
    alone is buffer-derived -- partition by BLOCK, never by line: a per-line split
    shears the block (true-branch late, bare else/end if early -> orphaned ELSE,
    uncompilable Fortran). A block goes late iff any of its lines needs a buffer.
    """

    def _buffer_derived(s: str) -> bool:
        return any(re.search(r"\b" + re.escape(b) + r"\b", s) for b in buffer_names)

    blocks, i = [], 0
    while i < len(sym_lines):
        s = sym_lines[i].strip()
        if s.startswith("if (") and s.endswith("then"):
            j = i + 1
            while j < len(sym_lines) and sym_lines[j].strip() != "end if":
                j += 1
            blocks.append(sym_lines[i : j + 1])
            i = j + 1
        else:
            blocks.append([sym_lines[i]])
            i += 1
    early = [ln for blk in blocks if not any(_buffer_derived(ln) for ln in blk) for ln in blk]
    late = [ln for blk in blocks if any(_buffer_derived(ln) for ln in blk) for ln in blk]
    return SymbolBlocks(early, late)


def _allocate_bound_checks(
    a: FrozenArg, actual: str, present: str, scalars: Collection[str], is_pointer: bool
) -> list[str]:
    """A run-time stop where the caller allocated ``actual`` from another lower bound than the kernel's ALLOCATE of
    it, which the kernel's offsets are baked from. ``present`` guards an OPTIONAL actual, ``scalars`` are the names a
    bound may use, ``is_pointer`` says which attribute ``actual`` has.

    :raises ValueError: a bound uses a name the wrapper cannot read.
    """
    out: list[str] = []
    for dim, bound in enumerate(a.alloc_lower_bounds, start=1):
        if bound == "?":  # the offset is free, the wrapper binds it from the actual
            continue
        unknown = [n for n in re.findall(r"[A-Za-z_]\w*", bound) if n.lower() not in scalars]
        if unknown:
            raise ValueError(
                f"{actual}: the kernel ALLOCATEs it from lower bound {bound!r}, which the bindings cannot compare "
                "with the caller's, which is unsupported"
            )
        out += [
            f"    if ({_present(actual, is_pointer)}) then",
            f"      if (lbound({actual}, {dim}) /= {bound}) then",
            f"        write(*, '(a, i0, a, i0)') '{actual}: dimension {dim} has lower bound ', lbound({actual}, {dim}), &",
            f"          ', the kernel allocates it from ', {bound}",
            "        error stop 'a lower bound the kernel does not use is not supported'",
            "      end if",
            "    end if",
        ]
    if out and present:
        return [f"    if ({present}) then", *("  " + line for line in out), "    end if"]
    return out


def _allocated_check(actual: str, present: str) -> list[str]:
    """A run-time stop where the caller passes ``actual`` unallocated: the kernel writes into the caller's memory and
    cannot hand back its own."""
    check = [
        f"    if (.not. allocated({actual})) then",
        f"      error stop '{actual}: allocate it before the call'",
        "    end if",
    ]
    return check if not present else [f"    if ({present}) then", *("  " + line for line in check), "    end if"]


def _require_bound_one(a: FrozenArg, actual: str) -> None:
    """Refuse an ALLOCATE from a bound other than 1 of a dummy the wrapper takes assumed-shape, which starts at 1
    whatever the caller allocated.

    :raises ValueError: the kernel's offsets are baked from another bound.
    """
    if other := [bound for bound in a.alloc_lower_bounds if bound not in ("1", "?")]:
        raise ValueError(
            f"{actual}: the kernel ALLOCATEs this dummy from lower bound {other[0]!r}; the bindings cannot read the "
            "caller's bound, which is unsupported"
        )


def _record_array_alias(origin: ModuleOrigin) -> str:
    return f"{origin.entity}__of_{origin.module}"


def _host_record_checks(frozen: FrozenSignature) -> list[str]:
    """Stops for each of ``frozen.host_record_arrays`` whose lower bound is not the 1 the kernel indexes from."""
    out: list[str] = []
    for origin in frozen.host_record_arrays:
        alias = _record_array_alias(origin)
        out += [
            f"    if (allocated({alias})) then",
            f"      if (any(lbound({alias}) /= 1)) then",
            f"        error stop '{origin.entity}: a lower bound other than 1 is not supported'",
            "      end if",
            "    end if",
        ]
    return out


def _host_record_bound(sym: str, frozen: FrozenSignature) -> tuple[str, str, str] | None:
    """``<a>_d<i>`` / ``offset_<a>_d<i>`` of one of ``frozen.host_record_arrays``: (Fortran expression, guard,
    value while unallocated). None for any other symbol."""
    offset = _OFFSET_SYM_RE.match(sym)
    match = offset or _EXTENT_SYM_RE.match(sym)
    if not match:
        return None
    for origin in frozen.host_record_arrays:
        if match.group(1) == origin.entity:
            alias, dim = _record_array_alias(origin), int(match.group(2)) + 1
            query, absent = ("lbound", "1") if offset else ("size", "0")
            return f"{query}({alias}, dim={dim})", f"allocated({alias})", absent
    return None


def build_wrapper_body(
    frozen: FrozenSignature, iface: OriginalInterface, plan: FlattenPlan, enum_maps: dict | None = None
) -> str:
    """Render the between-declaration-and-SDFG-call block: for each FlattenEntry
    either alias it (zero-copy) or allocate + copy in, then populate SDFG free
    symbols from size(...) on the outer storage."""
    outer_dummy_set = {a.name for a in iface.args}
    enum_args = _enum_args(iface, enum_maps or {})
    body: list[str] = _host_record_checks(frozen)
    bound_names = {"max", "min"} | {a.name.lower() for a in iface.args if a.rank == 0 and a.struct_type is None}
    dummies = {a.name.lower(): a for a in iface.args}
    for fa in frozen.args:
        dummy = dummies.get(fa.fortran_name.lower())
        if fa.alloc_lower_bounds and dummy is not None and fa.sdfg_name not in frozen.module_symbol_origins:
            present = f"present({dummy.name})" if dummy.optional else ""
            storage = _dummy_storage(dummy, frozen)
            if not storage:
                _require_bound_one(fa, dummy.name)
                continue
            if storage == "allocatable" and f"{fa.sdfg_name}_allocated" not in frozen.free_symbols:
                body.extend(_allocated_check(dummy.name, present))
            # A free offset is bound from the actual, so any lower bound will do.
            fixed_bounds = tuple(
                "?" if f"offset_{fa.sdfg_name}_d{dim}" in frozen.free_symbols else bound
                for dim, bound in enumerate(fa.alloc_lower_bounds)
            )
            body.extend(
                _allocate_bound_checks(
                    replace(fa, alloc_lower_bounds=fixed_bounds), dummy.name, present, bound_names, storage == "pointer"
                )
            )
    # Enum CHARACTER -> SELECT CASE -> INTEGER scratch; runs FIRST so the value is
    # ready before the symbol-population block (which may reference it).
    if enum_args:
        body.append("    ! ----- String-enum CHARACTER -> integer conversion -----")
        for a in iface.args:
            tbl = enum_args.get(a.name.lower())
            if not tbl:
                continue
            local = _enum_local_name(a.name)
            body.append(f"    select case ({a.name})")
            for literal, value in sorted(tbl.items(), key=lambda kv: kv[1]):
                body.append(f"    {_enum_literal_case_clause(literal)}")
                body.append(f"      {local} = {value}")
            body.append("    case default")
            # -1 is the "unknown enum value" sentinel: the SDFG's IF chain has no
            # branch for it, so the kernel falls through like the source's own
            # default (an explicit error-stop would change observable behaviour).
            body.append(f"      {local} = -1")
            body.append("    end select")
        body.append("")
    # Copy-in is BUILT here but DEFERRED -- appended after the module-global
    # reconstruction blocks below. A double-buffer alias subscripts a record array
    # with a module-global time-level symbol (nold/nnew) seeded only by that block;
    # emitting the alias first subscripts an unallocated nold -> SIGSEGV.
    copyin: list[str] = []
    copyin.append("    ! ----- Copy-in / alias per flatten entry -----")
    for entry in live_entries(frozen, plan):
        r = entry.recipe
        # Mutually exclusive emitter shapes -- see FlattenRecipe for the flag matrix.
        #
        # A deferred-storage member may be absent at runtime: unguarded c_loc/size
        # then reads garbage descriptor bounds (gfortran's internal_pack smashes the
        # stack). Guard the marshal; ABSENT branch gives the flat a degenerate binding.
        guard = _recipe_presence_guard(iface, r)
        if r.aos_alloc:
            copyin.extend(render_aos_alloc_pack_in(r, entry.outer_expr))
        elif r.aliasable:
            lines = render_alias_calls(r)
            if guard:
                copyin.append(f"    if ({guard}) then")
                copyin.extend("  " + ln for ln in lines)
                copyin.append("    else")
                scratch = _presence_scratch_name(r.scratch_dtype)
                for flat in r.flat_names:
                    if r.rank > 0:
                        bounds = ", ".join("1:1" for _ in range(r.rank))
                        copyin.append(f"      {flat}({bounds}) => {scratch}")
                    else:
                        copyin.append(f"      {flat} => {scratch}(1)")
                copyin.append("    end if")
            else:
                copyin.extend(lines)
        else:
            lines = render_copy_in_loop(r)
            if guard:
                copyin.append(f"    if ({guard}) then")
                copyin.extend("  " + ln for ln in lines)
                copyin.append("    else")
                for flat in r.flat_names:
                    degen = "(" + ", ".join("1" for _ in range(r.rank)) + ")" if r.rank > 0 else ""
                    copyin.append(f"      allocate({flat}{degen})")
                    copyin.append(f"      {flat} = {_zero_literal(r.scratch_dtype)}")
                copyin.append("    end if")
            else:
                copyin.extend(lines)

    # Symbol population is SPLIT by data dependency: a shape sym from a module
    # global/dummy/constant must be assigned BEFORE the allocates below, while a
    # buffer-EXTENT sym (size of a buffer we allocate) can only be assigned AFTER.
    sym_lines = _build_symbol_assigns(frozen, plan, outer_dummy_set, iface)
    extra_syms = _extra_local_symbols(frozen, iface, plan)
    _buffer_names = {a.sdfg_name for a, _m, _mem in _orphan_module_args(frozen, iface, plan) if a.rank > 0}
    _buffer_names |= {a.sdfg_name for a in _aos_module_args(frozen)}
    _buffer_names |= {a.sdfg_name for a in _unsourced_array_args(frozen, iface, plan)}
    # Copy-in/alias companions are also buffer-derived: a symbol reading their
    # lbound/size can only run AFTER the copy-in associates the companion, else it
    # reads an unassociated pointer (garbage lbound -> out-of-bounds SDFG index).
    if plan is not None:
        _buffer_names |= {f for e in plan.entries for f in e.recipe.flat_names}

    def _buffer_derived(rhs: str) -> bool:
        # RHS reads size/lbound of a buffer this wrapper allocates below.
        return any(re.search(r"\b" + re.escape(b) + r"\b", rhs) for b in _buffer_names)

    early_syms, late_syms = partition_symbol_blocks(sym_lines, _buffer_names)
    early_extra = [(n, ft, r) for (n, ft, r) in extra_syms if not _buffer_derived(r)]
    late_extra = [(n, ft, r) for (n, ft, r) in extra_syms if _buffer_derived(r)]
    if early_syms or early_extra:
        body.append("")
        body.append("    ! ----- Symbol population (input-derived; before allocates) -----")
        body.extend(early_syms)
        for name, _ftype, rhs in early_extra:
            body.append(f"    {name} = {rhs}")

    orphans = _orphan_module_args(frozen, iface, plan)
    if orphans:
        synth_members = _module_members(frozen, plan)
        body.append("")
        body.append("    ! ----- Module-global args sourced from use-imports -----")
        for oa, _mod, _member in orphans:
            alias = _module_value_expr(oa.sdfg_name, synth_members)
            alloc_inside = oa.global_alloc_inside
            is_alloc = oa.module_origin_allocatable
            is_ptr = oa.module_origin_pointer
            body.extend(_allocate_bound_checks(oa, alias, "", bound_names, is_pointer=is_ptr))
            # A DEFERRED-storage host global may be unallocated on entry (kernel
            # only reads it on a path the caller need not take); its SDFG extents
            # are its own size symbols, so an explicit allocate would be circular.
            # Guard with allocated/associated; fall back to a degenerate buffer.
            deferred = (is_alloc or is_ptr) and not alloc_inside and oa.rank > 0
            if alloc_inside and oa.rank > 0 and (is_alloc or is_ptr):
                # Kernel may ALLOCATE this global, but only to grow it (ICON mo_mpi p_request): an allocated host
                # copy is live data, and sizes the buffer; an unallocated one gets the arg's own extent.
                dims = _position_symbols_as_elements(_allocation_dims(oa.sdfg_name, oa.shape, oa.rank), frozen)
                body.append(f"    if ({_present(alias, is_ptr)}) then")
                body.append(f"      {oa.sdfg_name} = {alias}")
                body.append("    else")
                if _kernel_sized(oa, frozen):
                    # Only the kernel knows the size, and nothing checks a placeholder against it.
                    body.append("      error stop 'dace-fortran: allocate before the call the module array ' // &")
                    body.append(f"        '{oa.sdfg_name}'")
                else:
                    body.append(
                        f"      allocate({oa.sdfg_name}({dims}))  ! kernel-allocated, host unallocated on entry"
                    )
                body.append("    end if")
            elif alloc_inside:
                # Kernel ALLOCATEs this global itself: host alias holds no data on
                # entry (reading it is UB); write-back assigns it on exit.
                if oa.rank > 0:
                    dims = _position_symbols_as_elements(", ".join(oa.shape), frozen) if oa.shape else "1"
                    body.append(f"    allocate({oa.sdfg_name}({dims}))")
                body.append(f"    ! {oa.sdfg_name}: kernel-allocated, no copy-in (host alias unallocated on entry)")
            elif deferred:
                degen = ", ".join("1" for _ in range(oa.rank))
                aliasable = _module_arg_aliasable(oa)
                body.append(f"    if ({_present(alias, is_ptr)}) then")
                if aliasable:
                    body.append(f"      {oa.sdfg_name} => {alias}")
                else:
                    body.append(f"      {oa.sdfg_name} = {alias}")
                body.append("    else")
                if aliasable:
                    body.append(
                        f"      if (.not. associated({oa.sdfg_name})) allocate({oa.sdfg_name}({degen}))"
                        f"  ! host unallocated (absent on no-op path)"
                    )
                else:
                    body.append(f"      allocate({oa.sdfg_name}({degen}))  ! host unallocated (absent on no-op path)")
                body.append("    end if")
            else:
                # Static array or scalar module global: allocate to the arg's own
                # concrete extent, NOT size(alias) -- alias may be a scalar, and
                # size(scalar) is a hard Fortran error.
                if oa.rank > 0:
                    dims = _position_symbols_as_elements(", ".join(oa.shape), frozen) if oa.shape else "1"
                    body.append(f"    allocate({oa.sdfg_name}({dims}))")
                body.append(f"    {oa.sdfg_name} = {alias}")

    aos_args = _aos_module_args(frozen)
    if aos_args:
        body.append("")
        body.append("    ! ----- Module-global AoS-struct components (AoS->SoA) -----")
        for a in aos_args:
            body.extend(_render_aos_copy_in(a))

    unsourced = _unsourced_array_args(frozen, iface, plan)
    if unsourced:
        member_paths = _struct_member_symbol_sources(iface).member_paths
        body.append("")
        body.append("    ! ----- Absent-optional buffers (degenerate, no host source) -----")
        for a in unsourced:
            # Size the placeholder at the arg's REAL extent when recoverable: the
            # SDFG may WRITE an absent-optional buffer that's actually an inlined
            # LOCAL, and a degenerate (1,1,..) local overruns on a mesh-sized write.
            # Fall back to (1,..) only when the shape isn't symbol-recoverable.
            dims = _position_symbols_as_elements(_allocation_dims(a.sdfg_name, a.shape or (), a.rank), frozen)
            host = member_paths.get(a.sdfg_name)
            if host is None:
                body.append(f"    allocate({a.sdfg_name}({dims}))")
                body.append(f"    {a.sdfg_name} = {_zero_literal(a.dtype)}")
                continue
            # A member read through a pointer record (ICON p_patch%comm_pat_c%recv_src) has no flatten entry, only its
            # extent symbols: copy the host data in, or the kernel reads zeros (no halo exchanged). Read-only, no copy-out.
            # shortcut: guards the pointer record only, not the member's own allocation; fine while every record
            # member is allocated together (ICON setup_comm_pattern), upgrade when one is not.
            guard = _entry_presence_guard(iface, host)
            extents = ", ".join(f"size({host}, dim={i + 1})" for i in range(a.rank))
            body.append(f"    if ({guard or '.true.'}) then")
            body.append(f"      allocate({a.sdfg_name}({extents}))")
            body.append(f"      {a.sdfg_name} = {host}")
            body.append("    else")
            body.append(f"      allocate({a.sdfg_name}({dims}))")
            body.append(f"      {a.sdfg_name} = {_zero_literal(a.dtype)}")
            body.append("    end if")

    optional_dummies = _optional_outer_dummies(frozen, iface)
    if optional_dummies:
        body.append("")
        body.append("    ! ----- Forwarded optional dummies: guarded data local -----")
        for oa, fa in optional_dummies:
            local = _optional_local_name(fa.sdfg_name)
            body.append(f"    if (present({oa.name})) then")
            if _optional_array_dummy(fa):
                # Alias, never copy: an intent(inout)/(out) optional's writes must
                # reach the caller's storage.
                scratch = _optional_absent_scratch(fa.sdfg_name)
                body.append(f"      {local} => {oa.name}")
                body.append("    else")
                body.append(f"      allocate({scratch}({', '.join('1' for _ in range(fa.rank))}))")
                body.append(f"      {scratch} = {_zero_literal(fa.dtype)}")
                body.append(f"      {local} => {scratch}")
            else:
                body.append(f"      {local} = {oa.name}")
                body.append("    else")
                body.append(f"      {local} = {_zero_literal(fa.dtype)}")
            body.append("    end if")

    comm_args = [a for a in frozen.args if a.kind is FrozenArgKind.MPI_COMM]
    if comm_args:
        body.append("")
        body.append("    ! ----- Fortran integer comm -> C MPI_Comm -----")
        for comm_arg in comm_args:
            body.append(f"    {_mpi_comm_local(comm_arg.sdfg_name)} = dace_mpi_comm_f2c({comm_arg.fortran_name})")

    if frozen.user_comm_source:
        body.append("")
        body.append("    ! ----- Fortran integer comm -> __user_comm / __user_comm_size -----")
        body.append("    ! Convert the caller's MPI_Fint to a C MPI_Comm, query its")
        body.append("    ! size, and hand both to ``dace_init_<entry>`` so the")
        body.append("    ! FortranProcessGrid's MPI_Cart_create runs against the")
        body.append("    ! user's communicator (not MPI_COMM_WORLD).")
        body.append(f"    {_USER_COMM_SYMBOL_NAME} = dace_mpi_comm_f2c({frozen.user_comm_source})")
        body.append(
            f"    dace_user_comm_size_err = dace_mpi_comm_size({_USER_COMM_SYMBOL_NAME}, dace_user_comm_size_buf)"
        )
        body.append(f"    {_USER_COMM_SIZE_SYMBOL_NAME} = int(dace_user_comm_size_buf, c_long_long)")

    # Copy-in/alias (deferred from the top): now safe -- the module-global
    # time-level indices its double-buffer aliases subscript are seeded above.
    body.append("")
    body.extend(copyin)

    # Buffer-derived symbols (extent of a wrapper-allocated buffer) are valid only
    # now that the allocates above have run; input-derived ones were emitted earlier.
    if late_syms or late_extra:
        body.append("")
        body.append("    ! ----- Symbol population (buffer-derived; after allocates) -----")
        body.extend(late_syms)
        for name, _ftype, rhs in late_extra:
            body.append(f"    {name} = {rhs}")

    outputs = _symbol_outputs(frozen, iface)
    if outputs:
        body.append("")
        body.append("    ! ----- New values of symbol dummies: start from the current one -----")
    for out, dummy, source, logical in outputs:
        zero = ".false." if logical else "0"
        # INTENT(OUT) is not read: define it first, the kernel may take it as a symbol's value. A member keeps what
        # the record's default initialisation gave it.
        define = [f"    {source} = {zero}"] if dummy.intent == "out" and source == dummy.name else []
        lines = [*define, f"    {out} = {source}"]
        body.extend(_when_present(dummy, lines, otherwise=[f"    {out} = {zero}"]))
    return "\n".join(body)


# ---------------------------------------------------------------------------
# Wrapper tail  --  init-count bump, SDFG call, copy-back, deallocate, end sub
# ---------------------------------------------------------------------------


def build_wrapper_tail(
    frozen: FrozenSignature,
    iface: OriginalInterface,
    plan: FlattenPlan,
    dace_arglist: tuple = (),
    enum_maps: dict | None = None,
    init_symbols: Sequence[str] | None = None,
) -> str:
    """Render the wrapper tail: init-count bump + call dace_program_<entry> +
    copy-back for every non-aliased writeable entry, then deallocate + close.
    Template templates/wrapper_call.f90.in supplies the skeleton; we splice the
    copy-back block in before its end marker."""
    tpl = _load("wrapper_call.f90.in")

    # Enum dummies pass their SELECT CASE INTEGER scratch, not the outer CHARACTER.
    # Extend name_override so _call_actual picks up the swap.
    enum_args = _enum_args(iface, enum_maps or {})
    name_override: dict[str, str] = {}
    if enum_args:
        # name_override is keyed by FrozenArg.sdfg_name; map each iface arg's outer
        # name to its frozen sdfg_name (defensive against a future flatten-rename).
        frozen_by_fortran = {fa.fortran_name.lower(): fa for fa in frozen.args if fa.fortran_name}
        for a in iface.args:
            if a.name.lower() not in enum_args:
                continue
            fa = frozen_by_fortran.get(a.name.lower())
            sdfg_name = fa.sdfg_name if fa is not None else a.name
            name_override[sdfg_name] = _enum_local_name(a.name)

    # Forwarded optional dummies pass their guarded local, never the outer dummy
    # directly -- undefined to reference when the caller omitted it.
    for _oa, fa in _optional_outer_dummies(frozen, iface):
        name_override[fa.sdfg_name] = _optional_local_name(fa.sdfg_name)

    # C interface declares every array arg as type(c_ptr), value: wrap the actual
    # with c_loc(...) explicitly -- implicit pointer->c_ptr conversion only applies
    # to intent-typed dummies, not value dummies (gfortran rejects otherwise).
    def _call_actual(a: FrozenArg | str) -> str:
        if isinstance(a, str):
            # Free symbol: wrapper-local DaCe sees by value (declared+populated earlier).
            return a
        actual = name_override.get(a.sdfg_name, a.sdfg_name)
        if a.kind is FrozenArgKind.MPI_COMM:
            # The C ``MPI_Comm`` (f2c result), not the integer dummy.
            return _mpi_comm_local(a.sdfg_name)
        if a.kind is FrozenArgKind.ARRAY or a.rank > 0:
            return f"c_loc({actual})"
        return actual

    call_args = ",  &\n".join(f"      {_call_actual(a)}" for a in _dace_call_order(frozen, dace_arglist))
    call_block = tpl.format(
        entry=iface.entry, call_arg_list=call_args, init_call_args=", ".join(_init_sym_names(frozen, init_symbols))
    )

    copy_out_lines: list[str] = []
    for entry in live_entries(frozen, plan):
        r = entry.recipe
        if r.aos_alloc:
            if entry.writeback_intent != "in":
                copy_out_lines.extend(render_aos_alloc_pack_out(r, entry.outer_expr))
            else:
                # intent(in): no copy-back, but pack-in's scratch still needs releasing.
                copy_out_lines.append(f"    deallocate({r.flat_names[0]})")
            continue
        # Presence guard mirrors copy-in: an ABSENT member's writeback must not
        # touch the member, but its degenerate copy-in scratch still needs releasing.
        guard = _recipe_presence_guard(iface, r)
        if r.aliasable:
            continue
        # A dummy without INTENT may be written: only INTENT(IN) needs no copy back.
        if entry.writeback_intent == "in":
            continue
        # Writeable non-aliasable member -> copy flats back. A reconstruction
        # recipe carries write_expr (e.g. complex re/im -> cmplx); a plain
        # single-flat member has none and inverts its copy-in via read_exprs[0].
        if not r.write_expr and not (len(r.flat_names) == 1 and r.read_exprs):
            continue
        copy_out_lines.extend(_guarded_copy_out(render_copy_out_loop(r, entry.outer_expr), guard, r))

    # Module globals the kernel WRITES are host-shared inout state: copy the SDFG
    # arg's final value back to the host module var (symmetric to copy-in). A
    # scalar source was lifted to a length-1 array, so write back element (1).
    # Aliased arrays already write through the host pointer, so no copy-back is needed.
    module_writeback_lines: list[str] = []
    members = _module_members(frozen, plan)
    for oa, _mod, _member in _orphan_module_args(frozen, iface, plan):
        if not oa.is_written:
            continue
        if _module_arg_aliasable(oa):
            continue
        alias = _module_value_expr(oa.sdfg_name, members)
        actual = name_override.get(oa.sdfg_name, oa.sdfg_name)
        rhs = f"{actual}(1)" if tuple(oa.shape) == ("1",) else actual
        module_writeback_lines.append(f"    {alias} = {rhs}")

    # AoS-struct components: pack the SoA buffer back into the host struct only if
    # WRITTEN, always deallocate the buffer allocated in the body's copy-in.
    aos_out_lines: list[str] = []
    for a in _aos_module_args(frozen):
        if a.is_written:
            aos_out_lines.extend(_render_aos_copy_out(a))
        else:
            aos_out_lines.append(f"    deallocate({a.sdfg_name})")
    for a in _unsourced_array_args(frozen, iface, plan):
        aos_out_lines.append(f"    deallocate({a.sdfg_name})")

    # Only a changed value is stored: an unchanged dummy without INTENT may be bound to a constant.
    for out, dummy, source, logical in _symbol_outputs(frozen, iface):
        differs = ".neqv." if logical else "/="
        lines = [f"    if ({out} {differs} {source}) {source} = {out}"]
        module_writeback_lines.extend(_when_present(dummy, lines))

    writeback_block = ""
    if module_writeback_lines:
        writeback_block = "\n    ! ----- Write-back for kernel-written module globals and dummies -----\n" + "\n".join(
            module_writeback_lines
        )

    if not copy_out_lines and not module_writeback_lines and not aos_out_lines:
        return call_block

    copy_out_block = ""
    if copy_out_lines:
        copy_out_block = "\n    ! ----- Copy-out for writeable deep-copy entries -----\n" + "\n".join(copy_out_lines)
    aos_out_block = ""
    if aos_out_lines:
        aos_out_block = "\n    ! ----- AoS-struct component copy-out / dealloc -----\n" + "\n".join(aos_out_lines)
    marker = f"  end subroutine {iface.entry}_dace"
    pre, post = call_block.split(marker, 1)
    return pre + copy_out_block + writeback_block + aos_out_block + "\n" + marker + post


# ---------------------------------------------------------------------------
# OpenACC staging (optional; reuses the acc_transfers renderers)
# ---------------------------------------------------------------------------

#: Indent of a wrapper-body statement in the generated module.
_ACC_INDENT = "    "


class AccStaging(NamedTuple):
    pre: list[str]
    post: list[str]


def build_acc_staging(plan: AccTransferPlan, directive: Directive = Directive.OPENACC) -> AccStaging:
    """``(pre_lines, post_lines)`` staging ICON's device-resident arguments
    around the whole wrapper body, mirroring what
    ``scripts/build_icon_dace_libs.render_icon_wrapper`` hand-rolls: drain
    queue 1, ``UPDATE HOST ASYNC(1)`` before the copy-in reads host memory,
    ``UPDATE DEVICE ASYNC(1)`` after the copy-out has written it back, and a
    closing ``WAIT(1)``.  Empty when the plan needs no directives."""
    from dace_fortran.bindings.acc_transfers import render_post_call, render_pre_call, render_sync

    if plan is None or not plan.active:
        return AccStaging([], [])
    pre = render_sync(plan, _ACC_INDENT, directive) + render_pre_call(plan, _ACC_INDENT, directive)
    post = render_post_call(plan, _ACC_INDENT, directive) + render_sync(plan, _ACC_INDENT, directive)
    return AccStaging(pre, post)


def splice_acc_staging(
    blocks: dict[str, str], entry: str, plan: AccTransferPlan, directive: Directive = Directive.OPENACC
) -> dict[str, str]:
    """Return ``blocks`` with the staging of ``plan`` spliced in, in ``directive``'s language:
    pre-staging at the top of ``wrapper_body``, the ``DATA``/``HOST_DATA USE_DEVICE``
    regions around the SDFG invocation, post-staging before the wrapper's end statement.
    ``plan`` inactive (or ``None``) returns ``blocks`` unchanged."""
    from dace_fortran.bindings.acc_transfers import (
        render_data_close,
        render_data_open,
        render_host_data_close,
        render_host_data_open,
    )

    pre, post = build_acc_staging(plan, directive)
    if plan is None or not plan.active:
        return blocks
    language = "OpenMP" if directive is Directive.OPENMP else "OpenACC"
    out = dict(blocks)
    if pre:
        out["wrapper_body"] = (
            "\n".join([_ACC_INDENT + f"! ----- {language} staging (device -> host) -----", *pre, ""])
            + out["wrapper_body"]
        )
    tail_lines = out["wrapper_tail"].splitlines()
    # The data region encloses HOST_DATA: the device copies have to exist before
    # USE_DEVICE can hand their addresses to the SDFG.
    call_open = render_data_open(plan, _ACC_INDENT, directive) + render_host_data_open(plan, _ACC_INDENT, directive)
    call_close = render_host_data_close(plan, _ACC_INDENT, directive) + render_data_close(plan, _ACC_INDENT, directive)
    if call_open:
        call_at = next(i for i, ln in enumerate(tail_lines) if ln.lstrip().startswith(f"call dace_program_{entry}("))
        call_end = call_at
        while tail_lines[call_end].rstrip().endswith("&"):
            call_end += 1
        tail_lines = (
            tail_lines[:call_at]
            + call_open
            + tail_lines[call_at : call_end + 1]
            + call_close
            + tail_lines[call_end + 1 :]
        )
    if post:
        end_at = next(i for i, ln in enumerate(tail_lines) if ln.strip() == f"end subroutine {entry}_dace")
        post_block = [_ACC_INDENT + f"! ----- {language} staging (host -> device) -----", *post]
        tail_lines = tail_lines[:end_at] + post_block + tail_lines[end_at:]
    out["wrapper_tail"] = "\n".join(tail_lines)
    return out


# ---------------------------------------------------------------------------
# Finalize subroutine
# ---------------------------------------------------------------------------


#: A downcast: the struct-member path the kernel reads through (``p_patch%comm_pat_c``) and the module and concrete
#: type its components belong to (``mo_communication_orig``, ``t_comm_pattern_orig``).
Downcasts = Mapping[str, tuple[str, str]]


def downcast_local(path: str) -> str:
    return "dc__" + path.replace("%", "_")


def apply_downcasts(entry: str, head: str, body: str, downcasts: Downcasts) -> tuple[str, str]:
    """``head`` and ``body`` reading every component under a downcast path through a pointer of the concrete type.

    The kernel was built against a declaration where the member has the concrete type; the host declares it
    polymorphic (``CLASS(t_comm_pattern), POINTER``), which has no such components. The wrapper binds a pointer of the
    concrete type once, by SELECT TYPE, and stops with a message when the dynamic type is another one."""
    binds = []
    for path, (_, type_name) in sorted(downcasts.items()):
        local = downcast_local(path)
        component = re.compile(re.escape(path) + r"%", re.IGNORECASE)
        head, body = component.sub(f"{local}%", head), component.sub(f"{local}%", body)
        head += f"\n    type({type_name}), pointer :: {local}\n"
        binds.append(
            f"""    {local} => null()
    if (associated({path})) then
      select type (dc__selector => {path})
      type is ({type_name})
        {local} => dc__selector
      class default
        error stop "{entry}_dace: {path} is not {type_name}"
      end select
    end if
"""
        )
    return head, "".join(binds) + body


def assemble_module(
    iface: OriginalInterface,
    frozen: FrozenSignature,
    blocks: dict,
    plan: FlattenPlan | None = None,
    downcasts: Downcasts | None = None,
) -> str:
    """Stitch the rendered blocks into the complete Fortran module
    (template: templates/module.f90.in). ``downcasts``: see :func:`apply_downcasts`."""
    use_lines = [f"  use {mod}, only: {', '.join(syms)}" for mod, syms in sorted(iface.used_modules.items())]
    # Module-sourced free symbols: import each member under a <sym>__mod alias so
    # it doesn't clash with the wrapper's own local <sym>. Group by module.
    by_mod: dict = {}
    for sym, (mod, member) in sorted(effective_module_sources(frozen, iface, plan).items()):
        by_mod.setdefault(mod, []).append(f"{_module_symbol_alias(sym)} => {member}")
    for mod, renames in sorted(by_mod.items()):
        use_lines.append(f"  use {mod}, only: {', '.join(sorted(set(renames)))}")
    # AoS-struct components: import the HOST STRUCT plainly (no __mod alias, the
    # copy loop references it directly). A DUMMY-rooted component (empty
    # aos_origin_mod) needs no import -- its root is already a wrapper argument.
    aos_by_mod: dict = {}
    for a in _aos_module_args(frozen):
        if a.aos_origin_mod:
            aos_by_mod.setdefault(a.aos_origin_mod, set()).add(a.aos_origin_struct)
    for mod, structs in sorted(aos_by_mod.items()):
        use_lines.append(f"  use {mod}, only: {', '.join(sorted(structs))}")
    for origin in frozen.host_record_arrays:
        use_lines.append(f"  use {origin.module}, only: {_record_array_alias(origin)} => {origin.entity}")
    for mod, type_name in sorted(set((downcasts or {}).values())):
        use_lines.append(f"  use {mod}, only: {type_name}")
    use_statements = "\n".join(use_lines)
    head, rest = blocks["wrapper_head"], blocks["wrapper_body"] + "\n" + blocks["wrapper_tail"]
    if downcasts:
        head, rest = apply_downcasts(iface.entry, head, rest, downcasts)
    wrapper_body = head + "\n" + rest
    module_src = _load("module.f90.in").format(
        entry=iface.entry,
        schema_version=frozen.schema_version,
        use_statements=use_statements,
        c_interface=blocks["c_interface"],
        handle_state=blocks["handle_state"],
        wrapper_body=wrapper_body,
    )
    # gfortran rejects identifiers over 63 chars; rename any such name uniquely.
    return shorten_long_idents(module_src)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _shape_references_non_dummy(shape: Sequence[str], dummy_set_lower: set[str]) -> bool:
    """True iff an explicit extent in shape names an identifier that is not one of
    this wrapper's dummies. A Fortran explicit-shape dummy bound may reference only
    other dummies/literals/intrinsics -- a localized module global there is illegal
    (gfortran rejects it), so such a dummy renders assumed-size instead (see _dim_spec)."""
    for s in shape or ():
        if not s or s == "?":
            continue  # assumed-shape placeholder -- a separate, legal form
        # Identifiers that are variable references (not ``name(`` calls).
        for m in re.finditer(r"[A-Za-z_]\w*", s):
            ident, end = m.group(0), m.end()
            if end < len(s) and s[end] == "(":
                continue  # intrinsic / function call, not a bound variable
            if ident.lower() not in dummy_set_lower:
                return True
    return False


def _dim_spec(shape: Sequence[str], dummy_set_lower: set[str] | None = None) -> str:
    """Render the dimension spec suffix as postfix shape (name(d1,d2)), not a
    dimension(...) attribute -- the latter after :: is read as a SECOND variable
    declaration (silent mis-declare). An illegal dummy bound collapses the array to
    assumed-SHAPE (:,:,:), not assumed-size (*): assumed-size would drop to rank 1
    and break a full-rank AoS gather loop."""
    if not shape:
        return ""
    if dummy_set_lower is not None and _shape_references_non_dummy(shape, dummy_set_lower):
        return "(" + ",".join(":" for _ in shape) + ")"
    return f"({','.join(s if s != '?' else ':' for s in shape)})"


_OFFSET_SYM_RE = re.compile(r"^offset_(.+)_d(\d+)$")
_EXTENT_SYM_RE = re.compile(r"^(.+)_d(\d+)$")


class ExtentQuery(Enum):
    """The Fortran intrinsic that reads an array's lower bound or extent."""

    LBOUND = "lbound"
    SIZE = "size"


class IntrinsicExtent(NamedTuple):
    query: ExtentQuery
    array: str
    dim: int


class ArrayExtent(NamedTuple):
    array: str
    dim: int


class OrphanModuleArg(NamedTuple):
    arg: FrozenArg
    module: str
    entity: str


def _sym_from_intrinsic(sym: str, frozen: FrozenSignature) -> IntrinsicExtent | None:
    """Map a free SDFG symbol to the Fortran intrinsic that populates it:
    offset_<arr>_d<i> -> LBOUND of dim i+1; <arr>_d<i> -> SIZE of dim i+1.
    None when sym isn't an offset/extent of a known array arg."""
    by_sdfg = {a.sdfg_name: a for a in frozen.args}

    def _expr(arr: str) -> str | None:
        a = by_sdfg.get(arr)
        if a is None or a.kind is not FrozenArgKind.ARRAY:
            return None
        return a.from_struct_member or a.fortran_name

    m = _OFFSET_SYM_RE.match(sym)
    if m:
        e = _expr(m.group(1))
        return IntrinsicExtent(ExtentQuery.LBOUND, e, int(m.group(2)) + 1) if e else None
    m = _EXTENT_SYM_RE.match(sym)
    if m:
        e = _expr(m.group(1))
        return IntrinsicExtent(ExtentQuery.SIZE, e, int(m.group(2)) + 1) if e else None
    return None


def _sym_from_array_extent(
    sym: str, frozen: FrozenSignature, exclude: Container[str] | None = None
) -> ArrayExtent | None:
    """A free symbol that's a NAMED extent of an array arg (e.g. n_zlev is dim 2 of
    vn(nproma, n_zlev, nblks_e)). The binding asks this only for a symbol that is no
    module scalar: a module scalar is read from its module. ``exclude`` skips degenerate
    absent-optional args so the symbol falls to a PRESENT array's real extent."""
    exclude = exclude or set()
    for a in frozen.args:
        if a.kind is not FrozenArgKind.ARRAY:
            continue
        if a.sdfg_name in exclude:
            continue
        shape = tuple(str(s) for s in (a.shape or ()))
        if sym in shape:
            expr = a.from_struct_member or a.fortran_name
            if expr:
                return ArrayExtent(expr, shape.index(sym) + 1)
    return None


def _module_symbol_alias(sym: str) -> str:
    """Local rename for a module-sourced free symbol's import -- avoids a name
    clash with the wrapper's own local <sym> (passed by value to the SDFG)."""
    return f"{sym}__mod"


def _module_members(frozen: FrozenSignature, plan: FlattenPlan | None) -> dict[str, str]:
    """SDFG name -> struct member for every ``hlfir-flatten-global-scalar-reads``
    lift and every free symbol the bridge read off a module record's scalar member.
    The host entity, not the member, is what the binding imports; this map says
    which component to read off it."""
    members = dict(frozen.module_symbol_members)
    members.update({s.sdfg_name: s.member for s in (plan.synthetic_globals if plan is not None else ())})
    return members


def _module_value_expr(sym: str, members: dict[str, str]) -> str:
    """Fortran expression for a module-sourced symbol's caller-side value.  A
    lifted struct member reads through its host entity's import alias; every
    other module symbol IS its alias."""
    member = members.get(sym)
    return f"{_module_symbol_alias(sym)}%{member}" if member else _module_symbol_alias(sym)


def effective_module_sources(
    frozen: FrozenSignature, iface: OriginalInterface, plan: FlattenPlan | None = None
) -> dict[str, ModuleOrigin]:
    """Merge bridge-auto-detected module-global provenance (the primary source,
    FrozenSignature.module_symbol_origins) with the flatten plan's synthetic-global
    side table and hand-authored iface.module_symbol_sources, which wins on conflict
    (override/fallback).

    A lifted struct member's own mangled symbol decodes to a module entity that does
    not exist (``_QM<mod>E<entity>_<member>`` reads as a variable named
    ``<entity>_<member>``), so the side table's ``(module, entity)`` must displace the
    bridge's decode -- the ``%<member>`` step is applied by :func:`_module_value_expr`."""
    merged: dict[str, ModuleOrigin] = dict(frozen.module_symbol_origins)
    for s in plan.synthetic_globals if plan is not None else ():
        merged[s.sdfg_name] = ModuleOrigin(s.module, s.entity)
    merged.update(iface.module_symbol_sources)  # explicit override wins
    return merged


def _orphan_module_args(frozen: FrozenSignature, iface: OriginalInterface, plan: FlattenPlan) -> list[OrphanModuleArg]:
    """SDFG args that are neither an outer dummy, flat companion, nor extent/offset
    symbol -- Fortran module globals the kernel reads directly (ICON's nrdmax,
    i_am_accel_node, timer handles)."""
    sources = effective_module_sources(frozen, iface, plan)
    dummy = {a.name for a in iface.args}
    flat = {f for e in plan.entries for f in e.recipe.flat_names}
    out: list[OrphanModuleArg] = []
    for a in frozen.args:
        n = a.sdfg_name
        if n in dummy or n in flat:
            continue
        if _OFFSET_SYM_RE.match(n) or (a.kind is FrozenArgKind.SYMBOL):
            continue
        if _EXTENT_SYM_RE.match(n) and n not in sources:
            continue
        src = sources.get(n)
        if src is not None:
            out.append(OrphanModuleArg(a, src.module, src.entity))
    return out


def _aos_module_args(frozen: FrozenSignature) -> list:
    """SDFG args that are the SoA image of an array-of-structs component
    (identified by bridge-stamped aos_origin_struct). Two origins share this path:
    a MODULE-LEVEL global (aos_origin_mod set, needs a use-import) or a
    DUMMY-rooted nested member (aos_origin_mod empty, root already a wrapper arg).
    Restricted to ARRAY args -- a rank-0 member reaches the SDFG as a by-value free
    symbol and must not be re-declared here (duplicate-decl error)."""
    return [a for a in frozen.args if a.aos_origin_struct and a.rank > 0]


def _unsourced_array_args(frozen: FrozenSignature, iface: OriginalInterface, plan: FlattenPlan) -> list:
    """Array SDFG args with NO host source: not a dummy, flatten companion, module
    global, or AoS component -- data buffers of ABSENT inlined-callee optionals
    (QE's becphi_r). Need a shape-degenerate zero-filled local or c_loc() fails to compile."""
    declared = {f for entry in plan.entries for f in entry.recipe.flat_names}
    declared |= {a.sdfg_name for a, _m, _mem in _orphan_module_args(frozen, iface, plan)}
    declared |= {a.sdfg_name for a in _aos_module_args(frozen)}
    declared |= {a.name for a in iface.args}
    declared |= set(frozen.symbol_outputs)
    return [
        a
        for a in frozen.args
        if a.kind is FrozenArgKind.ARRAY and a.rank > 0 and a.sdfg_name not in declared and not a.aos_origin_struct
    ]


def _extra_local_symbols(frozen: FrozenSignature, iface: OriginalInterface, plan: FlattenPlan) -> list:
    """Symbols the SDFG call / binding-allocate shape-exprs reference that no
    existing decl path covers: (a) an unsourced SCALAR/symbol arg (absent
    inlined-callee optional's value slot), (b) a bare-identifier SHAPE symbol with
    no free-symbol/dummy source. Returns (name, fortran_type, rhs).

    An extent is never made up: it comes from its module or from the array it belongs
    to, or it is 1 for a placeholder buffer (an absent optional, or the own extent of a
    global the kernel allocates). Anything else raises ``ValueError``."""
    sources = effective_module_sources(frozen, iface, plan)
    synth_members = _module_members(frozen, plan)
    outer = {a.name for a in iface.args}
    flat = {f for e in plan.entries for f in e.recipe.flat_names}
    declared = set(frozen.free_symbols) | outer | flat
    # Names already covered by a wrapper-local/dummy decl elsewhere: array args,
    # orphan/aos SCALAR locals, the comm pgrid params.
    declared |= {a.sdfg_name for a in frozen.args if a.kind is FrozenArgKind.ARRAY}
    declared |= {a.sdfg_name for a, _m, _mem in _orphan_module_args(frozen, iface, plan)}
    declared |= {a.sdfg_name for a in _aos_module_args(frozen)}
    absent = {a.sdfg_name for a in _unsourced_array_args(frozen, iface, plan)}
    declared |= absent
    declared |= {_USER_COMM_SYMBOL_NAME, _USER_COMM_SIZE_SYMBOL_NAME}
    ident = re.compile(r"^[A-Za-z_]\w*$")

    def _module_rhs(name: str, dtype: str) -> str:
        alias = _module_value_expr(name, synth_members)
        return alias if dtype in LOGICAL_DTYPES else f"int({alias}, c_int)"

    dims: dict[str, list[FrozenArg]] = {}
    for a in frozen.args:
        for s in map(str, a.shape):
            if ident.match(s) and s not in declared:
                dims.setdefault(s, []).append(a)

    out: dict = {}
    # (a) unsourced scalar / symbol args
    for a in frozen.args:
        if a.kind in (FrozenArgKind.SCALAR, FrozenArgKind.SYMBOL) and a.sdfg_name not in declared | dims.keys():
            rhs = _module_rhs(a.sdfg_name, a.dtype) if a.sdfg_name in sources else _zero_literal(a.dtype)
            out[a.sdfg_name] = (fortran_c_type(a.dtype), rhs)
    # (b) bare-identifier shape symbols of any arg
    for name, arrays in dims.items():
        placeholder = all(a.sdfg_name in absent or (a.global_alloc_inside and _kernel_sized(a, frozen)) for a in arrays)
        if name in sources:
            rhs = _module_rhs(name, "int32")
        elif placeholder:
            rhs = "1"
        elif (intr := _sym_from_intrinsic(name, frozen)) is not None:
            rhs = f"int({intr.query.value}({intr.array}, dim={intr.dim}), c_int)"
        else:
            users = ", ".join(repr(a.sdfg_name) for a in arrays)
            raise ValueError(f"the binding of {frozen.entry} has no source for the extent {name!r} of {users}")
        out[name] = ("integer(c_int)", rhs)
    return [(n, ft, rhs) for n, (ft, rhs) in out.items()]


_POSITION_SYMBOL = re.compile(r"\b__sym_(\w+)\b")


def _allocation_dims(name: str, shape: tuple[str, ...] | list[str], rank: int) -> str:
    """Extents to allocate the wrapper's ``name`` with: its shape, or ``(1, ..)`` when the shape is unknown or names
    the array's own extent symbols ``<name>_d<i>``, which are read back off this very buffer after the allocate."""
    dims = [str(s) for s in shape]
    own = re.compile(r"\b" + re.escape(name) + r"_d\d+\b")
    if len(dims) != rank or not all(dims) or any(own.search(d) for d in dims):
        return ", ".join("1" for _ in range(rank))
    return ", ".join(dims)


def _kernel_sized(a: FrozenArg, frozen: FrozenSignature) -> bool:
    """Whether the kernel computes an extent of ``a``: it names something no argument of the call supplies, as its own
    ``<name>_d<i>`` or the ``<n>_local`` of an ``n`` the kernel assigns before the ALLOCATE."""
    signature = set(frozen.free_symbols) | {arg.sdfg_name for arg in frozen.args} | {"max", "min"}
    names = {n for extent in a.shape or () for n in re.findall(r"[A-Za-z_]\w*", str(extent))}
    own = re.compile(re.escape(a.sdfg_name) + r"_d\d+")
    return any(
        n not in signature
        and not n.startswith("__sym_")
        and (own.fullmatch(n) is not None or _sym_from_intrinsic(n, frozen) is None)
        for n in names
    )


def _position_symbols_as_elements(expr: str, frozen: FrozenSignature) -> str:
    """``expr`` with each position symbol ``__sym_<array>_<i1>_..._<in>`` (the SDFG's name for the constant-index
    element ``<array>(i1, ..., in)``) spelled as that element of the binding's local ``<array>``.

    A leading ``_`` is no Fortran identifier; the element reads the value the symbol was minted from. The longest
    array arg name of matching rank wins.
    """
    ranks = {a.sdfg_name: a.rank for a in frozen.args if a.kind is FrozenArgKind.ARRAY}

    def element(m: re.Match[str]) -> str:
        parts = m.group(1).split("_")
        for k in range(len(parts) - 1, 0, -1):
            array, indices = "_".join(parts[:k]), parts[k:]
            if ranks.get(array) == len(indices) and all(i.isdigit() for i in indices):
                return f"{array}({', '.join(indices)})"
        return m.group(0)

    return _POSITION_SYMBOL.sub(element, expr)


def _zero_literal(dtype: str) -> str:
    """Neutral fill literal for dtype -- .false. for LOGICAL (bare 0 warns as an
    INTEGER->LOGICAL extension), 0 otherwise (Fortran promotes it to real/complex)."""
    return ".false." if dtype in LOGICAL_DTYPES else "0"


def _present(expr: str, is_pointer: bool) -> str:
    """Definedness test for a POINTER (``associated``) vs ALLOCATABLE
    (``allocated``) -- using the wrong intrinsic is a hard Fortran type error."""
    return f"associated({expr})" if is_pointer else f"allocated({expr})"


def _symbol_outputs(frozen: FrozenSignature, iface: OriginalInterface) -> list[tuple[str, OriginalArg, str, bool]]:
    """``(<name>_out, the dummy, what it was read from, whether it is logical)`` for every written dummy, or scalar
    member of a record dummy, that is a symbol.
    """
    dummies = {a.name.lower(): a for a in iface.args}
    dtypes_by_name = {a.sdfg_name: a.dtype for a in frozen.args}
    return [
        (out, dummies[name.split("%")[0].lower()], name, fortran_c_type(dtypes_by_name[out]).startswith("logical"))
        for out, name in frozen.symbol_outputs.items()
        if out in dtypes_by_name
    ]


def _when_present(dummy: OriginalArg, lines: list[str], otherwise: Sequence[str] = ()) -> list[str]:
    """``lines`` guarded by ``present`` for an OPTIONAL ``dummy``."""
    if not dummy.optional:
        return lines
    absent = ["    else", *("  " + line for line in otherwise)] if otherwise else []
    return [f"    if (present({dummy.name})) then", *("  " + line for line in lines), *absent, "    end if"]


def live_entries(frozen: FrozenSignature, plan: FlattenPlan) -> list:
    """Flatten entries the kernel actually consumes. hlfir-flatten-structs emits
    one entry per describable struct member, including ones no SDFG arg/symbol
    reads (real ICON t_nh_diag: 668 entries vs 508 kernel args). Marshalling a
    dead member is not just waste: an UNDEFINED-association POINTER member (ICON
    Held-Suarez's t2m_bias) makes ASSOCIATED/c_loc UB and trips gfortran's
    internal_pack stack canary. Live iff a flat companion is a kernel arg or symbol."""
    live_names = {a.sdfg_name for a in frozen.args}
    return [e for e in plan.entries if any(f in live_names for f in e.recipe.flat_names)]


def _guarded_copy_out(lines: list[str], guard: str, recipe: FlattenRecipe) -> list[str]:
    """Wrap a non-aliased entry's copy-out in its presence guard; the ABSENT branch
    releases the degenerate scratch the guarded copy-in allocated."""
    if not guard:
        return lines
    out = [f"    if ({guard}) then"]
    out.extend("  " + ln for ln in lines)
    out.append("    else")
    out.extend(f"      deallocate({flat})" for flat in recipe.flat_names)
    out.append("    end if")
    return out


def _presence_scratch_name(dtype: str) -> str:
    """Wrapper-local length-1 target array an ABSENT member's flat POINTER remaps
    onto, so c_loc(<flat>) stays a defined reference."""
    return f"presence_scratch_{dtype}"


def _entry_presence_guard(iface: OriginalInterface, base: str) -> str:
    """associated(<base>)/allocated(<base>) when dotted path base (subscripted
    intermediates allowed) ends in a deferred-storage struct member; '' for a
    plain path. An unallocated member's descriptor is garbage -- c_loc/size on it
    smashes the stack via gfortran's internal_pack (ICON Held-Suarez's
    ddt_ua_*/ddt_va_* tendency pointers). Only the LEAF's storage class is tested;
    Fortran .and. has no guaranteed short-circuit, so a deferred ARRAY-of-records
    intermediate stays unguarded."""
    if "%" not in base:
        return ""
    # Only the ``%`` outside parentheses separate segments: a subscript may name a path (``lbound(s%recs, dim=1)``).
    parts = [""]
    depth = 0
    for char in base:
        depth += {"(": 1, ")": -1}.get(char, 0)
        if char == "%" and depth == 0:
            parts.append("")
        else:
            parts[-1] += char
    parts = [p.strip() for p in parts]
    root = parts[0].split("(")[0].strip().lower()
    arg = next((a for a in iface.args if a.name.lower() == root and a.struct_type), None)
    if arg is None:
        return ""
    st = iface.struct_types.get(arg.struct_type or "")
    for i, seg in enumerate(parts[1:]):
        if st is None:
            return ""
        mname = seg.split("(")[0].strip().lower()
        m = next((mm for mm in st.members if mm.name.lower() == mname), None)
        if m is None:
            # A pointer or allocatable record on the way: its presence guards everything read through it
            h = next((hh for hh in st.handles if hh.name.lower() == mname), None)
            return _present("%".join(parts[: i + 2]), h.alloc == "pointer") if h else ""
        if i == len(parts) - 2:
            return _present(base, m.alloc == "pointer") if m.alloc else ""
        st = iface.struct_types.get(m.struct_name) if m.struct_name else None
    return ""


def _recipe_presence_guard(iface: OriginalInterface, recipe: FlattenRecipe) -> str:
    """Presence guard for a flatten recipe's source member (from its first read
    expr, index placeholders stripped). aos_alloc recipes guard per-row internally."""
    if recipe.aos_alloc or not recipe.read_exprs:
        return ""
    return _entry_presence_guard(iface, strip_index_args(recipe.read_exprs[0]))


class AosLoopPieces(NamedTuple):
    loop_vars: list[str]
    cap_vars: list[str]
    member_rank: int
    accessor: str


def _aos_loop_pieces(a: FrozenArg) -> AosLoopPieces:
    """Per-outer-dim loop vars / per-member-dim cap-var names + host element
    accessor for an AoS-component arg. aos_outer_rank == N: N element-index loop
    vars are the SoA buffer's LEADING dims, matching the bridge's
    [element-dims..., member-dims...] layout. aos_outer_rank == 0 (scalar struct
    global): no loop, accessor is the bare struct%member."""
    base = a.sdfg_name
    member_rank = a.rank - a.aos_outer_rank
    if a.aos_outer_rank == 0:
        return AosLoopPieces([], [], member_rank, f"{a.aos_origin_struct}%{a.aos_member_path}")
    # Fortran identifiers must start with a letter (no leading ``_``).
    its = [f"aos_{base}_i{k}" for k in range(a.aos_outer_rank)]
    caps = [f"aos_{base}_c{j}" for j in range(member_rank)]
    # member_path is %-joined (k / x / a%b): becxx(i0)%k / p_diag%p_vn_dual(i0,i1,i2)%x
    # The loops and the buffer count from 1, a module's record array from its own lower bounds. A dummy's records are
    # refused unless they count from 1 too.
    subscripts = its
    if a.aos_origin_mod:
        subscripts = [f"lbound({a.aos_origin_struct}, {k + 1}) + {itv} - 1" for k, itv in enumerate(its)]
    elem = f"{a.aos_origin_struct}({', '.join(subscripts)})%{a.aos_member_path}"
    return AosLoopPieces(its, caps, member_rank, elem)


def _aos_member_is_static(a: FrozenArg) -> bool:
    """True when the AoS component is a fixed-shape VALUE member (every dim a
    compile-time literal) rather than ALLOCATABLE/POINTER. Unconditionally present,
    so the copy skips the per-element cap-max scan and presence guard."""
    member_dims = a.shape[a.aos_outer_rank :]
    return bool(member_dims) and all(str(d).isdigit() for d in member_dims)


def _aos_struct_present(a: FrozenArg) -> str:
    """Condition under which the struct of an AoS component can be read."""
    return ".true." if a.aos_struct_static else _present(a.aos_origin_struct, a.aos_struct_pointer)


def _render_aos_copy_in(a: FrozenArg) -> list[str]:
    """Allocate the SoA buffer (per-member-dim cap = max over elements) + pack the
    host AoS component in. Skips the data copy when global_alloc_inside (kernel
    allocates the component itself; host has no data yet)."""
    its, caps, mrank, elem = _aos_loop_pieces(a)
    if a.aos_outer_rank == 0:
        # SCALAR struct global member, POINTER/ALLOCATABLE, may be undefined on
        # entry. When defined, size the SoA companion from the LIVE member -- a
        # shape-degenerate buffer would under-allocate and the kernel's mesh-bounded
        # writes would smash the heap. When undefined, fall back to a degenerate
        # zero-filled buffer (valid c_loc storage of the right rank).
        member = f"{a.aos_origin_struct}%{a.aos_member_path}"
        zero = _zero_literal(a.dtype)
        out = [f"    ! ----- scalar-struct member: {a.sdfg_name} <- {member} -----"]
        if a.rank and _aos_member_is_static(a):
            # Fixed-shape VALUE member: unconditionally present, no guard needed
            # (allocated/associated are illegal on non-ALLOCATABLE/non-POINTER).
            static_dims = ", ".join(str(d) for d in a.shape[a.aos_outer_rank :])
            out.append(f"    allocate({a.sdfg_name}({static_dims})); {a.sdfg_name} = {member}")
        elif a.rank:
            mp = _present(member, a.aos_member_pointer)
            live_dims = ", ".join(f"size({member}, {k + 1})" for k in range(a.rank))
            degen_dims = ", ".join("1" for _ in range(a.rank))
            out.append(f"    if ({mp}) then")
            out.append(f"      allocate({a.sdfg_name}({live_dims})); {a.sdfg_name} = {member}")
            out.append("    else")
            if a.member_alloc_inside:
                # The kernel allocates it, so the buffer it would write into cannot be sized before the call.
                state = "associated" if a.aos_member_pointer else "allocated"
                out.append(f"      error stop '{member} is not {state}: the caller has to allocate it before the call'")
            else:
                out.append(f"      allocate({a.sdfg_name}({degen_dims})); {a.sdfg_name} = {zero}")
            out.append("    end if")
        else:
            out.append(f"    {a.sdfg_name} = {zero}")
        return out
    struct = a.aos_origin_struct
    sp = _aos_struct_present(a)
    zero = _zero_literal(a.dtype)
    # N nested element loops + matching closers; outer-dim allocate specs.
    do_open = [f"      do {itv} = 1, size({struct}, {k + 1})" for k, itv in enumerate(its)]
    do_close = ["      end do" for _ in its]
    outer_dims = ", ".join(f"size({struct}, {k + 1})" for k in range(len(its)))
    one_dims = ", ".join("1" for _ in its)
    idx = ", ".join(its)
    # The gather indexes a dummy's records from 1, as the kernel does: any other lower bound reads other records.
    check = []
    if not a.aos_origin_mod:
        check = [
            f"    if ({sp}) then",
            f"      if (any(lbound({struct}) /= 1)) then",
            f"        error stop '{struct}: a lower bound other than 1 is not supported'",
            "      end if",
            "    end if",
        ]
    if mrank == 0:
        # SCALAR member of a record array (plain value per element, not
        # allocatable): gather one value per element, no member guard needed.
        # Outer struct may itself be unallocated -> degenerate size-1 buffer.
        out = [
            *check,
            f"    ! ----- AoS->SoA gather (scalar member): {a.sdfg_name} <- {struct}(:)%{a.aos_member_path} -----",
        ]
        out.append(f"    if ({sp}) then")
        out.append(f"      allocate({a.sdfg_name}({outer_dims}))")
        out += do_open
        out.append(f"        {a.sdfg_name}({idx}) = {elem}")
        out += do_close
        out.append("    else")
        out.append(f"      allocate({a.sdfg_name}({one_dims})); {a.sdfg_name} = {zero}")
        out.append("    end if")
        return out
    if _aos_member_is_static(a):
        # Fixed-shape VALUE member: always present, literal extents -- skip the
        # cap-max scan. Buffer is [outer-dims..., literal-member-dims...].
        member_dims = list(a.shape[a.aos_outer_rank :])
        cap_dims = ", ".join(member_dims)
        slc = ", ".join(f"1:{d}" for d in member_dims)
        out = [
            *check,
            f"    ! ----- AoS->SoA copy-in (static value member): {a.sdfg_name} <- "
            f"{struct}(:)%{a.aos_member_path} -----",
        ]
        out.append(f"    if ({sp}) then")
        out.append(f"      allocate({a.sdfg_name}({outer_dims}, {cap_dims})); {a.sdfg_name} = {zero}")
        out += do_open
        out.append(f"        {a.sdfg_name}({idx}, {slc}) = {elem}")
        out += do_close
        out.append("    else")
        out.append(f"      allocate({a.sdfg_name}({one_dims}, {cap_dims})); {a.sdfg_name} = {zero}")
        out.append("    end if")
        return out
    # member_rank > 0: 2D+ ALLOCATABLE/POINTER component per element. Cap = max
    # member extent over elements; struct and component are both guarded.
    mp = _present(elem, a.aos_member_pointer)  # element's component defined?
    out = [*check, f"    ! ----- AoS->SoA copy-in: {a.sdfg_name} <- {struct}(:)%{a.aos_member_path} -----"]
    for c in caps:
        out.append(f"    {c} = 0")
    out.append(f"    if ({sp}) then")
    out += do_open
    if not a.global_alloc_inside:
        out.append(f"        if ({mp}) then")
        for j, c in enumerate(caps):
            out.append(f"          {c} = max({c}, size({elem}, {j + 1}))")
        # The member's offset symbols are one per array, and each record has its own bounds.
        out.append(f"          if (size({elem}) > 0 .and. any(lbound({elem}) /= 1)) then")
        out.append(
            f"            error stop '{struct}%{a.aos_member_path}: a lower bound other than 1 is not supported'"
        )
        out.append("          end if")
        out.append("        end if")
    out += do_close
    out.append("    end if")
    for c in caps:
        out.append(f"    if ({c} == 0) {c} = 1")
    cap_dims = ", ".join(caps)
    out.append(f"    if ({sp}) then")
    out.append(f"      allocate({a.sdfg_name}({outer_dims}, {cap_dims}))")
    out.append("    else")
    out.append(f"      allocate({a.sdfg_name}({one_dims}, {cap_dims}))")
    out.append("    end if")
    out.append(f"    {a.sdfg_name} = {zero}")
    if not a.global_alloc_inside:
        slc = ", ".join(f"1:size({elem}, {j + 1})" for j in range(mrank))
        out.append(f"    if ({sp}) then")
        out += do_open
        out.append(f"        if ({mp}) &")
        out.append(f"          {a.sdfg_name}({idx}, {slc}) = {elem}")
        out += do_close
        out.append("    end if")
    return out


def _render_aos_copy_out(a: FrozenArg) -> list[str]:
    """Pack the SoA buffer back into the host AoS component (only when the arg
    is WRITTEN), allocating each component first if the kernel created it."""
    its, _caps, mrank, elem = _aos_loop_pieces(a)
    if a.aos_outer_rank == 0:
        # Scalar-struct member: pack writes back when the host member is defined
        # (companion was sized from it in copy-in); undefined -> nothing to write.
        out = []
        member = f"{a.aos_origin_struct}%{a.aos_member_path}"
        if a.rank and _aos_member_is_static(a):
            # Fixed-shape VALUE member: unconditionally present, no guard needed. A scalar member travels as a
            # length-1 array; its element assigns to a scalar or to a one-element array member alike.
            value = f"{a.sdfg_name}(1)" if tuple(a.shape) == ("1",) else a.sdfg_name
            out.append(f"    {member} = {value}")
        elif a.rank:
            mp = _present(member, a.aos_member_pointer)
            out.append(f"    if ({mp}) {member} = {a.sdfg_name}")
        out.append(f"    deallocate({a.sdfg_name})")
        return out
    struct = a.aos_origin_struct
    sp = _aos_struct_present(a)
    do_open = [f"      do {itv} = 1, size({struct}, {k + 1})" for k, itv in enumerate(its)]
    do_close = ["      end do" for _ in its]
    idx = ", ".join(its)
    if mrank == 0:
        # Scalar member of a record array: scatter one value per element back.
        out = [f"    ! ----- SoA->AoS scatter (scalar member): {struct}(:)%{a.aos_member_path} <- {a.sdfg_name} -----"]
        out.append(f"    if ({sp}) then")
        out += do_open
        out.append(f"        {elem} = {a.sdfg_name}({idx})")
        out += do_close
        out.append("    end if")
        out.append(f"    deallocate({a.sdfg_name})")
        return out
    if _aos_member_is_static(a):
        # Fixed-shape VALUE member: always present -- scatter every element back.
        member_dims = list(a.shape[a.aos_outer_rank :])
        slc = ", ".join(f"1:{d}" for d in member_dims)
        out = [
            f"    ! ----- SoA->AoS copy-out (static value member): {struct}(:)%"
            f"{a.aos_member_path} <- {a.sdfg_name} -----"
        ]
        out.append(f"    if ({sp}) then")
        out += do_open
        out.append(f"        {elem} = {a.sdfg_name}({idx}, {slc})")
        out += do_close
        out.append("    end if")
        out.append(f"    deallocate({a.sdfg_name})")
        return out
    mp = _present(elem, a.aos_member_pointer)
    out = [f"    ! ----- SoA->AoS copy-out: {struct}(:)%{a.aos_member_path} <- {a.sdfg_name} -----"]
    out.append(f"    if ({sp}) then")
    out += do_open
    if a.global_alloc_inside:
        alloc_dims = ", ".join(f"size({a.sdfg_name}, {a.aos_outer_rank + j + 1})" for j in range(mrank))
        out.append(f"        if (.not. {mp}) allocate({elem}({alloc_dims}))")
    slc = ", ".join(f"1:size({elem}, {j + 1})" for j in range(mrank))
    out.append(f"        if ({mp}) &")
    out.append(f"          {elem} = {a.sdfg_name}({idx}, {slc})")
    out += do_close
    out.append("    end if")
    out.append(f"    deallocate({a.sdfg_name})")
    return out


class MemberSymbolSources(NamedTuple):
    sources: dict[str, str]
    member_paths: dict[str, str]


def _struct_member_symbol_sources(iface: OriginalInterface) -> MemberSymbolSources:
    """Map a struct dummy's member free-symbol to the Fortran expr that reads it.
    A symbolic-only member (loop bound / array extent) gets no FlattenEntry, so this
    rebuilds its name from the static struct_types layout. Bridge naming (``%``->``_``,
    FlattenStructs.cpp walkDesignateChain): scalar d%m -> d_m; array d%a extent dim i
    -> d_a_d<i> = size(d%a, dim=i+1); lbound -> offset_d_a_d<i>. Nested types recurse
    (d_inner_m <- d%inner%m). Returns (sources, member_paths); the latter backs
    _build_symbol_assigns' _allocated fold for nested struct-member pointers."""
    sources: dict[str, str] = {}
    member_paths: dict[str, str] = {}

    def walk(st: DerivedType, sym_prefix: str, access: str, through: tuple[str, ...] = ()) -> None:
        # Over the record's pointer or allocatable records: their scalars source symbols, each type once per path
        for h in st.handles:
            pointee = iface.struct_types.get(h.struct_name or "")
            if pointee is not None and pointee.name not in (*through, st.name):
                walk(pointee, f"{sym_prefix}_{h.name}", f"{access}%{h.name}", (*through, st.name))
        for m in st.members:
            msym = f"{sym_prefix}_{m.name}"
            macc = f"{access}%{m.name}"
            if m.struct_name:
                nested = iface.struct_types.get(m.struct_name)
                if nested is not None:
                    # Array-of-records member must be INDEXED to reach a single
                    # record before descending -- else it's a rank mismatch. Its
                    # first record, at the actual lower bounds.
                    first = ", ".join(f"lbound({macc}, dim={i + 1})" for i in range(m.rank))
                    # The path records this type too: a member record pointing back to it would recurse forever
                    walk(nested, msym, f"{macc}({first})" if m.rank > 0 else macc, (*through, st.name))
                continue
            member_paths[msym] = macc
            if m.rank == 0:
                sources[msym] = macc
                continue
            for i in range(m.rank):
                sources[f"{msym}_d{i}"] = f"size({macc}, dim={i + 1})"
                sources[f"offset_{msym}_d{i}"] = f"lbound({macc}, dim={i + 1})"

    for a in iface.args:
        if a.struct_type:
            st = iface.struct_types.get(a.struct_type)
            if st is not None:
                walk(st, a.name, a.name)
    return MemberSymbolSources(sources, member_paths)


def _record_lbound_sources(frozen: FrozenSignature, plan: FlattenPlan) -> dict[str, tuple[str, str]]:
    """``offset_<flat>_d<i>`` symbols the 1-based copy of a record component cannot source, as ``(rhs, guard)``."""
    sources: dict[str, tuple[str, str]] = {}
    for a in _aos_module_args(frozen):
        if not a.aos_origin_mod:
            continue
        guard = "" if a.aos_struct_static else _aos_struct_present(a)
        for k in range(a.aos_outer_rank):
            sources[f"offset_{a.sdfg_name}_d{k}"] = (f"lbound({a.aos_origin_struct}, dim={k + 1})", guard)
        # A member of a single record: the bounds are those of the member.
        if a.aos_outer_rank == 0 and not _aos_member_is_static(a):
            member = f"{a.aos_origin_struct}%{a.aos_member_path}"
            for k in range(a.rank):
                sources[f"offset_{a.sdfg_name}_d{k}"] = (
                    f"lbound({member}, dim={k + 1})",
                    _present(member, a.aos_member_pointer),
                )
    # The record dims of a copied dummy record array start at 1 (the copy-in stops otherwise). Without this entry the
    # member of the same name sources them.
    for entry in plan.entries:
        if entry.recipe.aliasable:
            continue
        for flat, read in zip(entry.recipe.flat_names, entry.recipe.read_exprs, strict=False):
            for k in range(sum(rank for _records, rank in record_arrays(read))):
                sources[f"offset_{flat}_d{k}"] = ("1", "")
    return sources


def _build_symbol_assigns(
    frozen: FrozenSignature, plan: FlattenPlan, outer_dummy_set: set, iface: OriginalInterface
) -> list[str]:
    """Emit one assignment per free SDFG symbol from the caller's actual storage:
    offset_<arr>_d<i> -> lbound, <arr>_d<i> -> extent/size. Flatten-plan expr
    preferred when available; falls back to lbound/size on the arg's own Fortran
    expr for plain assumed-shape / non-default lower-bound dummies."""
    _module_sources = effective_module_sources(frozen, iface, plan)
    _synth_members = _module_members(frozen, plan)
    # Struct-member free symbols with no FlattenEntry (used only as a loop bound /
    # extent, e.g. QE dfftt%ngm) -- sourced from the static struct_types layout.
    _struct_member_sources, _struct_member_paths = _struct_member_symbol_sources(iface)
    # Absent-optional args are degenerate (1,1,...) placeholders: a named blocking
    # symbol must NOT source from one, or every size(<arr>,dim) transient collapses.
    _unsourced_names = {a.sdfg_name for a in _unsourced_array_args(frozen, iface, plan)}
    # Nor from a kernel-allocated global: the wrapper allocates it FROM these symbols, so its size is circular (QE
    # vexx sized coulomb_fac(ngm, nqs, nks) by an unset nqs, then read nqs = 0 back off it).
    _extent_excluded = _unsourced_names | {a.sdfg_name for a in frozen.args if a.global_alloc_inside}
    arg_by_sdfg = {a.sdfg_name: a for a in frozen.args}
    # SCALAR outer dummies declared OPTIONAL: their <name>_present companion is
    # forwarded from the caller's present(<name>), not defaulted.
    outer_optional_set = {oa.name for oa, _fa in _optional_outer_dummies(frozen, iface)}
    # ARRAY optionals: size()/lbound() of an absent one reads an undefined descriptor,
    # so every symbol derived from one is guarded. Keyed by the Fortran name, which is
    # the expression those derivations read.
    optional_array_guards = {
        (fa.fortran_name or "").lower(): f"present({oa.name})"
        for oa, fa in _optional_outer_dummies(frozen, iface)
        if _optional_array_dummy(fa)
    }
    # Deferred-shape module globals: (host alias, presence guard) per array arg. The
    # kernel does not allocate them, so their bounds are the CALLER's -- read off the
    # use-import, not off the wrapper's own 1-based copy.
    module_array_hosts: dict = {}
    for a in frozen.args:
        deferred = a.module_origin_allocatable or a.module_origin_pointer
        if a.kind is FrozenArgKind.ARRAY and deferred and not a.global_alloc_inside:
            alias = _module_value_expr(a.sdfg_name, _synth_members)
            module_array_hosts[a.sdfg_name] = (alias, _present(alias, a.module_origin_pointer))
    record_lbounds = _record_lbound_sources(frozen, plan)
    # Cap symbols of aos_alloc recipes are populated by pack-in code before the
    # call -- skip here to avoid a stray TODO or duplicate assignment.
    aos_cap_syms = {
        entry.recipe.cap_symbol for entry in plan.entries if entry.recipe.aos_alloc and entry.recipe.cap_symbol
    }
    # <flat>_d<i> is the i-th extent of the flat companion <flat> -- must take
    # that entry's shape_exprs[i] (substring-scanning mis-binds on a multi-member struct).
    flat_shapes: dict = {}
    # A rank-0 entry whose flat companion IS the symbol name is a scalar struct
    # member lifted to a free symbol -- its value is the member itself, read via
    # read_exprs[0] with $i placeholders stripped.
    scalar_member: dict = {}
    # Whether the binding declares each flat's local as POINTER vs allocatable,
    # target (mirrors the struct-arg decl rule) -- selects associated vs allocated
    # for an _allocated fold, since the wrong intrinsic is a hard gfortran type
    # error. Args with no recipe (double-buffer lanes) default to POINTER.
    arg_is_pointer_local: dict = {}
    # Presence guard of each flat's SOURCE member ('' for plain members): extents
    # read the member's descriptor, undefined while absent -- guard, fall back to 0.
    flat_guard: dict = {}
    for entry in plan.entries:
        r = entry.recipe
        is_ptr_local = r.aliasable
        guard = _recipe_presence_guard(iface, r)
        for flat in r.flat_names:
            flat_shapes[flat] = r.shape_exprs
            arg_is_pointer_local[flat] = is_ptr_local
            flat_guard[flat] = guard
        if r.rank == 0 and len(r.flat_names) == 1 and r.read_exprs:
            scalar_member[r.flat_names[0]] = strip_index_args(r.read_exprs[0])
    arg_is_pointer_local |= {dummy.name: dummy.alloc == "pointer" for dummy in iface.args if dummy.alloc}
    # Flat companion -> leaf member path (``p_patch%cells%end_block``) for
    # lower-bound offsets. The static struct_types layout backs
    # _struct_member_sources, but a hand-authored interface may leave it
    # empty; the bridge's own plan always carries the member path in
    # read_exprs, so derive it here as the fallback source.
    flat_member_path: dict[str, str] = {}
    for entry in plan.entries:
        # Aliasable only: the flat c_f_pointer-aliases member storage, so the
        # SDFG indexes it in the member's frame and the offset must be the
        # member's lbound. Copy-path scratch is 1-based and self-consistent
        # with the flat lbound, so it keeps the historical behavior.
        if not entry.recipe.aliasable:
            continue
        for flat, read in zip(entry.recipe.flat_names, entry.recipe.read_exprs or (), strict=False):
            member = strip_index_args(read)
            if "$i" not in member and member != flat:
                flat_member_path.setdefault(flat, member)

    def _guarded_assign(sym: str, rhs: str, guard: str, absent: str = "0") -> list[str]:
        if not guard:
            return [f"    {sym} = int({rhs}, c_int)"]
        return [
            f"    if ({guard}) then",
            f"      {sym} = int({rhs}, c_int)",
            "    else",
            f"      {sym} = {absent}",
            "    end if",
        ]

    def _member_sym_guard(sym: str) -> str:
        # Maps offset_<flat>_d<i> / <flat>_d<i> / <flat> to its leaf member path.
        base = sym.removeprefix("offset_")
        m = _EXTENT_SYM_RE.match(base)
        if m and not _OFFSET_SYM_RE.match(base):
            base = m.group(1)
        path = _struct_member_paths.get(base)
        return _entry_presence_guard(iface, path) if path else ""

    out: list[str] = []
    for sym in frozen.free_symbols:
        if sym in outer_dummy_set:
            continue
        if sym in aos_cap_syms:
            continue
        if (host := _host_record_bound(sym, frozen)) is not None:
            out.extend(_guarded_assign(sym, host[0], host[1], absent=host[2]))
            continue
        m = _EXTENT_SYM_RE.match(sym)
        if m and not _OFFSET_SYM_RE.match(sym):
            flat, dim = m.group(1), int(m.group(2))
            shapes = flat_shapes.get(flat)
            if shapes is not None and dim < len(shapes):
                out.extend(_guarded_assign(sym, shapes[dim], flat_guard.get(flat, "")))
                continue
        if sym in scalar_member:
            out.extend(_guarded_assign(sym, scalar_member[sym], flat_guard.get(sym, "")))
            continue
        if sym in record_lbounds:
            rhs, guard = record_lbounds[sym]
            out.extend(_guarded_assign(sym, rhs, guard, absent="1"))
            continue
        # A struct-member's lower-bound offset must come from the MEMBER itself,
        # not the c_f_pointer flat companion (whose lbound is always 1): ICON's
        # refinement-control arrays (verts/cells/edges%{start,end}_{block,index})
        # allocate with non-default lower bounds, and offset 1 would read the
        # SDFG's arr[(idx)-offset] out of bounds at negative rl.
        if _OFFSET_SYM_RE.match(sym) and sym in _struct_member_sources:
            # Absent member -> neutral lower bound 1 (never evaluated on the absent branch).
            out.extend(_guarded_assign(sym, _struct_member_sources[sym], _member_sym_guard(sym), absent="1"))
            continue
        om = _OFFSET_SYM_RE.match(sym)
        if om and om.group(1) in flat_member_path:
            # Same member-path rule from the plan (hand-authored interfaces
            # lack struct_types): lbound of the MEMBER, never of the 1-based
            # c_f_pointer flat companion.
            member = flat_member_path[om.group(1)]
            out.extend(
                _guarded_assign(
                    sym, f"lbound({member}, dim={int(om.group(2)) + 1})", flat_guard.get(om.group(1), ""), absent="1"
                )
            )
            continue
        # A deferred-shape MODULE global's lower bound must come from the HOST
        # import, not the wrapper's copy: the copy is an allocatable assigned from
        # the alias, so its own lbound is always 1 while the SDFG indexes in the
        # host's frame (QE's eigts1(-nr:nr, nat), allocated by pw.x).
        off_m = _OFFSET_SYM_RE.match(sym)
        if off_m and off_m.group(1) in module_array_hosts:
            alias, guard = module_array_hosts[off_m.group(1)]
            out.extend(_guarded_assign(sym, f"lbound({alias}, dim={int(off_m.group(2)) + 1})", guard, absent="1"))
            continue
        # No flatten-plan size expr: derive directly via lbound/size (covers plain
        # assumed-shape / non-default-lower-bound dummies).
        intr = _sym_from_intrinsic(sym, frozen)
        if intr is not None:
            query, expr, dim = intr
            guard = optional_array_guards.get((expr or "").lower(), "")
            # Absent: extent 1 / lower bound 1, matching the degenerate local the
            # wrapper aliases the absent optional onto.
            out.extend(_guarded_assign(sym, f"{query.value}({expr}, dim={dim})", guard, absent="1"))
            continue
        # The allocation status of a whole module ALLOCATABLE the kernel only tests (QE's
        # ``ALLOCATED(comm_recv)``): its import alias names the entity itself.
        if sym in _module_sources and sym.endswith("_allocated") and sym not in _synth_members:
            out.append(f"    {sym} = int(merge(1, 0, allocated({_module_symbol_alias(sym)})), c_int)")
            continue
        # A module scalar the kernel reads is read from its module, never off an array that names it as an extent:
        # QE's becpsi%r(nkb, nbnd) is allocated (1, 1) on the k-point path, and nkb = size(becpsi%r, 1) = 1 sized
        # every nkb buffer of the kernel to one element.
        if sym in _module_sources:
            out.append(f"    {sym} = int({_module_value_expr(sym, _synth_members)}, c_int)")
            continue
        # A NAMED array extent of a symbol that is no module scalar: the SDFG sized its transients by this symbol,
        # so it must equal the actual allocation.
        ext = _sym_from_array_extent(sym, frozen, exclude=_extent_excluded)
        if ext is not None:
            expr, dim = ext
            guard = optional_array_guards.get((expr or "").lower(), "")
            out.extend(_guarded_assign(sym, f"size({expr}, dim={dim})", guard, absent="1"))
            continue
        # Presence of a deferred-storage MODULE global: ALLOCATED/ASSOCIATED(g) ->
        # g_allocated, PRESENT(g) -> g_present. Source from the REAL host so a
        # left-unallocated global takes the ABSENT branch -- the defensive copy-in's
        # degenerate buffer would otherwise look "present".
        pres_base = next((sym[: -len(suf)] for suf in ("_allocated", "_present") if sym.endswith(suf)), None)
        if pres_base is not None:
            fa = arg_by_sdfg.get(pres_base)
            if fa is not None and (fa.module_origin_allocatable or fa.module_origin_pointer):
                present = _present(_module_symbol_alias(pres_base), fa.module_origin_pointer)
                out.append(f"    {sym} = int(merge(1, 0, {present}), c_int)")
                continue
            # An AoS-materialised companion's own local is unconditionally
            # allocated (a test on it is meaningless) and is an ALLOCATABLE, so
            # associated(<local>) is a hard gfortran type error -- source presence
            # from the HOST member's real storage class instead.
            if (
                fa is not None
                and fa.aos_outer_rank > 0
                and sym.endswith("_allocated")
                and pres_base in _struct_member_paths
            ):
                present = _present(_struct_member_paths[pres_base], fa.aos_member_pointer)
                out.append(f"    {sym} = int(merge(1, 0, {present}), c_int)")
                continue
            # A member of a SCALAR module record (QE ``dfftp_exx % nsp``): its local is a copy, always allocated,
            # so test the host member itself.
            if (
                fa is not None
                and fa.aos_outer_rank == 0
                and fa.aos_origin_struct
                and fa.aos_member_path
                and sym.endswith("_allocated")
            ):
                present = _present(f"{fa.aos_origin_struct}%{fa.aos_member_path}", fa.aos_member_pointer)
                out.append(f"    {sym} = int(merge(1, 0, {present}), c_int)")
                continue
            # A STRUCT-MEMBER ASSOCIATED/ALLOCATED fold the kernel branches on
            # (ICON gates p_nh%prog(nnew)%w's output store on it). Every directly
            # aliased array is c_f_pointer'd to a POINTER local, so associated(base)
            # is true exactly when the caller provided the member -- leaving the
            # flag unset drops the output nondeterministically.
            if fa is not None and fa.kind is FrozenArgKind.ARRAY and sym.endswith("_allocated"):
                # A presence-GUARDED entry's flat is always bound (alias or
                # degenerate scratch), so associated(<flat>) is always true --
                # test the HOST member instead via its guard expression.
                host_guard = flat_guard.get(pres_base, "")
                present = host_guard or _present(pres_base, arg_is_pointer_local.get(pres_base, True))
                out.append(f"    {sym} = int(merge(1, 0, {present}), c_int)")
                continue
            # A NESTED struct-member POINTER/ALLOCATABLE the kernel branches on --
            # no flat array arg backs it (fa is None), but the static struct layout
            # knows the caller-side dotted path. Pointer default mirrors the
            # array-arg fold above.
            if sym.endswith("_allocated") and pres_base in _struct_member_paths:
                present = _present(_struct_member_paths[pres_base], True)
                out.append(f"    {sym} = int(merge(1, 0, {present}), c_int)")
                continue
        # An OPTIONAL-presence flag, registered by the bridge for every present(x) fold.
        if sym.endswith("_present"):
            base = sym[: -len("_present")]
            # The wrapper's OWN optional dummy: forward present(base) so a PROVIDED
            # optional reads as present, not the hardwired absent default.
            if base in outer_optional_set:
                out.append(f"    {sym} = int(merge(1, 0, present({base})), c_int)")
                continue
            # No provider, not a wrapper dummy: an inlined-callee optional (QE
            # becphi/becpsi, run_on_gpu). Fortran present() of an omitted optional
            # is .false. -> 0, matching the no-op call path.
            out.append(f"    {sym} = 0  ! optional absent (not forwarded by wrapper)")
            continue
        # A struct dummy's member used only symbolically: no plan entry, but the
        # static struct layout names it -- read straight from the caller's struct.
        if sym in _struct_member_sources:
            out.extend(_guarded_assign(sym, _struct_member_sources[sym], _member_sym_guard(sym)))
            continue
        # Any made-up value reaches a bound, a subset or an allocation (QE's qgm(ngms, nij) was allocated at an unset nij)
        raise ValueError(f"the binding of {frozen.entry} has no source for the free symbol {sym!r}")
    return out
