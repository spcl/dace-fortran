# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Registry for external **ISO_C_BINDING ``bind(c)``** function calls.

A registered external function's ``CALL`` in Fortran lowers (via
``builder.emit_library.emit_call``) to an :class:`ExternalCall`
``LibraryNode`` whose single expansion produces a side-effecting CPP
tasklet invoking the function's ``extern "C"`` symbol.  The library
node carries the call body and its connector layout; the linker
flags for the registered ``.so`` libraries are injected into
``compiler.linker.args`` (``-Wl,--no-as-needed <abs .so>
-Wl,-rpath,<dir>``) so the SDFG ``.so`` links the library directly
and resolves at load time with no ``LD_PRELOAD``.

**Contract: the target MUST present a ``bind(c, name=...)`` symbol**,
either natively or via a hand-written shim.  Fortran name mangling is
compiler-specific (``__<mod>_MOD_<name>`` / ``<mod>_mp_<name>`` / ...)
and a ``.mod`` is compiler-version binary metadata that is not
C-consumable, so a stable ``bind(c)`` symbol is the only portable way
to call a Fortran routine from the generated C++.  When only a
``.mod`` exists for a non-``bind(c)`` routine, write a thin
``bind(c)`` shim that ``USE``s the module and forwards, compile it
against that ``.mod``, and register the shim's name.

This module also exports :func:`keep_external`, a thin convenience
wrapper that surfaces the intent ("leave this procedure external;
do not inline its body").  It registers the same way -- the bridge
treats every entry uniformly.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import dace
import dace.library
import dace.properties
import dace.sdfg.dealias
import dace.sdfg.nodes
from dace import SDFGState
from dace.sdfg.nodes import LibraryNode
from dace.transformation.transformation import ExpandTransformation

from dace_fortran.bindings.flatten_plan import FlattenPlan, member_flat_names
from dace_fortran.bindings.frozen_signature import get_frozen_signature
from dace_fortran.dace_types import connectors, library_node

if TYPE_CHECKING:
    from dace_fortran.external_functions import ExternalFunction

#: SDFG dtype -> the C scalar type of an ``extern "C"`` declaration (array args take the pointer form
#: ``<ctype> *``).  The unsigned dtypes are LOGICAL(KIND=1/2/4/8) storage.
C_TYPES = {
    "float64": "double",
    "float32": "float",
    "int8": "int8_t",
    "int16": "int16_t",
    "int32": "int",
    "int64": "long long",
    "bool": "bool",
    "uint8": "uint8_t",
    "uint16": "uint16_t",
    "uint32": "uint32_t",
    "uint64": "uint64_t",
    # Layout-compatible with Fortran ``complex(c_double_complex)`` / ``complex(c_float_complex)``.
    "complex128": "dace::complex128",
    "complex64": "dace::complex64",
}

#: C type emitted for an ``Arg(kind=ArgKind.COMM)`` parameter.  Full
#: contract (opaque-retype, who calls ``MPI_Comm_f2c``) is on
#: ``Arg`` 's ``kind=COMM`` docstring.
_OPAQUE_COMM_DTYPE = "MPI_Comm"


class ArgKind(Enum):
    """Fortran-side shape of an external argument (see :class:`Arg`)."""

    ARRAY = "array"
    SCALAR = "scalar"
    AOS = "aos"
    COMM = "comm"


class CAbi(Enum):
    """How an external argument crosses the C ABI (see :class:`Arg`)."""

    VALUE = "value"
    POINTER = "pointer"
    AOS_STRUCT_PTR = "aos_struct_ptr"
    PER_MEMBER_SOA = "per_member_soa"


class Intent(Enum):
    """Whether the external reads, writes or both reads and writes an argument."""

    IN = "in"
    OUT = "out"
    INOUT = "inout"

    @property
    def reads(self) -> bool:
        return self is not Intent.OUT

    @property
    def writes(self) -> bool:
        return self is not Intent.IN


class ModuleSymbolForward(NamedTuple):
    """A Fortran module global forwarded across a library boundary (see
    :attr:`ExternalSignature.module_symbol_forward`)."""

    module: str
    member: str
    dtype: str
    rank: int


@dataclass(frozen=True, slots=True)
class Arg:
    """One argument of a registered external function.

    Two orthogonal axes describe the arg, deliberately decoupled per
    the external-call design (the user can have a Fortran derived
    type cross the C ABI either as a packed AoS struct pointer *or*
    as the per-member SoA slot list the bridge already produces, and
    both are valid -- they just route to different callees):

    :ivar kind: Fortran-side shape of the arg.

        * ``ARRAY`` -- a flat array dummy.  C ABI defaults to a
          pointer (``<ctype> *``).
        * ``SCALAR`` -- a scalar dummy.  C ABI defaults to by-value.
        * ``AOS`` -- a whole derived-type dummy that
          ``hlfir-marshal-external-structs`` expanded into per-member
          slots.  The :ivar:`c_abi` choice picks how those slots
          reach the external (see below).
        * ``COMM`` -- a C ``MPI_Comm`` handle.  ``c_abi`` is forced
          opaque-by-value; ``intent`` is forced ``IN``.  The
          SDFG-side container is retyped to
          ``dace.dtypes.opaque("MPI_Comm")`` so DaCe codegen emits
          the parameter as ``MPI_Comm`` directly -- the ``bind(c)``
          shim (or DaCe's MPI integration) is responsible for
          ``MPI_Comm_f2c`` so the external sees a C ``MPI_Comm``.

    :ivar c_abi: how the arg crosses the C ABI to the external.
        ``None`` (the default) picks the natural mapping for the
        arg's :ivar:`kind`:

        * ``VALUE`` -- pass-by-value (the natural default for
          ``kind=SCALAR``).
        * ``POINTER`` -- pass-by-pointer (the natural default for
          ``kind=ARRAY``).
        * ``AOS_STRUCT_PTR`` -- the natural default for
          ``kind=AOS``: emit_call locally re-packs the SoA flats
          into a stack AoS struct, passes ``&buf``, then unpacks out
          (the inline pack/unpack body that has shipped in this
          tree since v1).  ``intent`` drives the pack-in / unpack-out
          directions.  The C parameter is ``void *`` (the callee
          casts to its concrete struct).
        * ``PER_MEMBER_SOA`` -- for ``kind=AOS`` only.  The
          per-member SoA slots the marshal-expansion produced are
          forwarded *verbatim* to the external (no AoS buffer, no
          pack / unpack copy).  This is the shape a *sibling SDFG*
          built from the same Fortran source expects -- both sides
          already speak per-member SoA, so the AoS round-trip is dead
          work.  The C parameters expand to one pointer per leaf
          member, in marshal-expansion order.

    :ivar dtype: element dtype string -- a key of :data:`C_TYPES`
        (``'float64'`` / ``'int32'`` / ...).  Ignored when ``kind``
        is ``AOS`` or ``COMM``.
    :ivar intent: ``IN`` | ``OUT`` | ``INOUT``.  Defaults to
        ``INOUT`` -- an external function is opaque, so the safe
        conservative assumption is that it both reads and writes an
        array arg: a missed write is a correctness bug (the mutation
        is invisible to dataflow -> wrong results / illegal
        reordering / DCE), an over-declared read/write only costs
        optimisation.  Narrow to ``IN`` / ``OUT`` only when the
        true behaviour is known.  A by-value scalar is read-only
        regardless of this field (the callee gets a copy -- an ABI
        fact, not a choice); ``COMM`` is always read-only.
    """

    kind: ArgKind
    dtype: str = ""  # ignored when kind is COMM or AOS
    intent: Intent = Intent.INOUT
    c_abi: CAbi | None = None

    def resolved_c_abi(self) -> CAbi:
        """The :ivar:`c_abi` choice resolved to its concrete value
        with the per-:ivar:`kind` natural default applied."""
        if self.c_abi is not None:
            return self.c_abi
        return _DEFAULT_C_ABI[self.kind]

    def c_decl_type(self) -> str:
        """C parameter type for this arg's ``extern "C"`` declaration.

        For ``kind=AOS`` with ``c_abi=PER_MEMBER_SOA`` the decl
        expands to multiple parameters (one per leaf member); that
        expansion is per-call-site and lives in
        :func:`builder.emit_library.emit_call`.  This method returns
        only the *single-parameter* C-decl shape; ``per_member_soa``
        signals that to the caller with a sentinel.

        :raises ValueError: unsupported ``kind`` or ``dtype``.
        """
        if self.kind is ArgKind.COMM:
            return _OPAQUE_COMM_DTYPE
        if self.kind is ArgKind.AOS:
            abi = self.resolved_c_abi()
            if abi is CAbi.AOS_STRUCT_PTR:
                return "void *"  # address of the re-packed AoS buffer
            if abi is CAbi.PER_MEMBER_SOA:
                # The leaf-expanded decl is rendered by the caller
                # from the marshal-expansion groups; nothing
                # single-parameter to surface here.
                return ""
            raise ValueError(
                f"external Arg(kind=AOS): unsupported c_abi {abi}; expected AOS_STRUCT_PTR or PER_MEMBER_SOA"
            )
        base = C_TYPES.get(self.dtype)
        if base is None:
            raise ValueError(f"external Arg: unsupported dtype {self.dtype!r}; known: {sorted(C_TYPES)}")
        return f"{base} *" if self.kind is ArgKind.ARRAY else base


#: The natural C ABI of each argument kind.
_DEFAULT_C_ABI = {
    ArgKind.SCALAR: CAbi.VALUE,
    ArgKind.ARRAY: CAbi.POINTER,
    ArgKind.AOS: CAbi.AOS_STRUCT_PTR,
    ArgKind.COMM: CAbi.VALUE,
}


@dataclass(frozen=True, slots=True)
class ExternalSignature:
    """Signature of a registered external ``bind(c)`` function.

    :ivar c_name: the stable ``bind(c, name=...)`` symbol the SDFG
        calls (and that ``libraries`` must export).
    :ivar args: ordered positional arguments.
    :ivar libraries: shared libraries that export ``c_name``.  Each is
        linked into the SDFG ``.so`` (``-L<dir> -l:<name>``) with an
        automatic ``-Wl,-rpath,<dir>`` so it also resolves at load
        time -- the SDFG library is self-contained, no ``LD_PRELOAD``.
    :ivar stub: when true the call is DROPPED entirely (no library node) -- the
        procedure is still left external (body stripped) so its unlowerable
        internals never reach the bridge, but the call site becomes a no-op.
        Used to excise infrastructure a kernel pulls in only structurally
        (config / registry / metadata helpers with ``class(*)`` ``select_type``
        bodies) so the kernel can build; a real run needs a proper shim instead.
    """

    c_name: str
    args: tuple[Arg, ...] = field(default_factory=tuple)
    libraries: tuple[str, ...] = field(default_factory=tuple)
    stub: bool = False
    # Fortran module globals to forward into the callee's library
    # before each call.  Each entry is a :class:`ModuleSymbolForward`:
    #
    #   * ``module``  -- defining module (``"mo_parallel_config"``).
    #   * ``member``  -- member name within that module (``"nproma"``).
    #   * ``dtype``   -- SDFG dtype string (``"int32"`` / ``"bool"`` /
    #                    ``"float64"`` etc.).
    #   * ``rank``    -- 0 for a scalar, N for a rank-N fixed-shape
    #                    array (the array's declared extents are
    #                    spelled in the inner shim via a literal
    #                    shape list captured at shim-emit time).
    #
    # When non-empty, ``emit_call`` reads ``__<module>_MOD_<member>``
    # directly from the OUTER library's BSS (the bridge has the
    # outer's wrapper populate that copy from the caller's args via
    # the existing ``use <module>, only: ...`` import path) and
    # appends the values to the C ABI call AFTER every other arg.
    # The matching :func:`dace_fortran.bindings.emit_bind_c_shim`
    # accepts those same args in the same order and writes them to
    # the INNER library's ``use <module>`` import alias, so the
    # callee's ``velocity_tendencies_dace`` reads the same value the
    # outer's caller wrote.  See the velocity e2e ASan ODR-violation
    # diagnostic for the per-library Fortran-module-globals issue
    # this contract addresses.
    module_symbol_forward: tuple[ModuleSymbolForward, ...] = field(default_factory=tuple)
    # When true, ``emit_call`` prepends one ``int`` extent per
    # dynamic-shape dim ahead of every dynamic-shape leaf -- the C
    # ABI :func:`dace_fortran.bindings.emit_bind_c_shim` exports
    # ("dynamic-shape" = ``per_member_soa`` AoS member with ``nel ==
    # 0``, or ``kind=ARRAY`` whose connected SDFG array has any
    # symbolic shape entry).  Set this on every registration whose
    # callee was produced by ``build_fortran_library(...,
    # bind_c_shim=True)``: the shim needs the runtime extents to
    # build ``c_f_pointer`` aliases.  Default ``False`` matches the
    # pre-shim convention (the caller hand-authors a C external that
    # accepts raw pointers).
    dynamic_extents_abi: bool = False
    # Flat names of rank-0 struct members the CALLEE's ``bind_c_shim`` forwards
    # as a ``type(c_ptr), value`` POINTER (it dereferences them via
    # ``c_f_pointer``) rather than by value -- every rank-0 member that is NOT a
    # read-only flat-array-dummy extent (see
    # :func:`dace_fortran.bindings.bind_c_shim.scalar_pointer_members`, which
    # derives this from the callee interface).  ``emit_call`` passes the ADDRESS
    # of a scratch cell for each such member even when the CALLER holds it only
    # as an SDFG symbol (a promoted grid extent) -- otherwise the raw integer
    # value would be reinterpreted as a pointer.  The caller thus conforms to
    # the callee shim's per-member ABI (an SDFG-to-SDFG sibling-callee fact the
    # marshal cannot infer from the caller's own symbol view).  Empty for
    # hand-authored C externals.
    callee_ptr_scalar_members: frozenset = field(default_factory=frozenset)


class _RegistryState:
    """Process-wide external registry: the signatures plus the linker config they mutated."""

    __slots__ = ("orig_linker_args", "signatures")

    signatures: dict[str, ExternalSignature]
    #: Snapshot of ``compiler.linker.args`` before the first registration
    #: that contributes libraries -- restored by
    #: :func:`clear_external_registry` so the global config mutation does
    #: not leak past the registry's lifetime.
    orig_linker_args: str | None

    def __init__(self) -> None:
        self.signatures = {}
        self.orig_linker_args = None


_STATE = _RegistryState()


def _link_flags(libraries: tuple[str, ...]) -> list[str]:
    """Build the shared-linker flags for ``libraries``.

    For each registered ``.so`` the absolute path is passed verbatim
    (robust vs ``-l`` name guessing); the parent directories are
    collected (deduped) into ``-Wl,-rpath,<dir>`` entries so the SDFG
    ``.so`` resolves the symbols at load time with no
    ``LD_PRELOAD``.  ``-Wl,--no-as-needed`` precedes the libraries
    because shared-linker flags land *before* the SDFG objects on
    the link line and the default ``--as-needed`` would drop a
    library that no yet-seen object references.

    :param libraries: paths to the registered ``.so`` libraries.
    :returns: a flat list of linker tokens.
    """
    so_paths = [Path(lib).resolve() for lib in libraries]
    rpath_dirs = list(dict.fromkeys(p.parent for p in so_paths))
    return ["-Wl,--no-as-needed"] + [str(p) for p in so_paths] + [f"-Wl,-rpath,{d}" for d in rpath_dirs]


def _apply_linker_config() -> None:
    """Recompute ``compiler.linker.args`` = original + the dedup'd link
    flags of every registration's libraries.  This is the global,
    register/clear-scoped config mutation the chosen design accepts
    (verbatim shared-linker flags -- not the CMake-list ``DACE_LIBS``)."""
    import dace

    orig_args = _STATE.orig_linker_args
    if orig_args is None:
        orig_args = str(dace.Config.get("compiler", "linker", "args") or "")
        _STATE.orig_linker_args = orig_args
    flags: list[str] = []
    for sig in _STATE.signatures.values():
        flags += _link_flags(sig.libraries)
    merged = (orig_args + " " + " ".join(dict.fromkeys(flags))).strip()
    dace.Config.set("compiler", "linker", "args", value=merged)


def register_external(name: str, signature: ExternalSignature) -> None:
    """Register ``name`` (the Fortran call-site name) as an external
    ``bind(c)`` function with ``signature``.

    If ``signature.libraries`` is non-empty their link + rpath flags
    are merged into ``compiler.linker.args`` so the SDFG ``.so`` links
    and resolves the symbol with no ``LD_PRELOAD`` (restore with
    :func:`clear_external_registry`).

    :param name: name as it appears at the Fortran ``CALL`` site
        (for a ``bind(c, name=foo)`` interface this is ``foo``).
    :param signature: its :class:`ExternalSignature`.
    """
    _STATE.signatures[name] = signature
    # A replaced signature may have contributed flags: recompute once any library was ever linked
    if signature.libraries or _STATE.orig_linker_args is not None:
        _apply_linker_config()


def keep_external(
    name: str,
    *,
    c_name: str | None = None,
    args: tuple[Arg, ...] = (),
    libraries: tuple[str, ...] = (),
    stub: bool = False,
    dynamic_extents_abi: bool = False,
    module_symbol_forward: tuple[ModuleSymbolForward, ...] = (),
    callee_ptr_scalar_members: frozenset = frozenset(),
) -> None:
    """Mark ``name`` to be left external -- the bridge emits an
    :class:`ExternalCall` library node for every ``CALL name(...)``
    instead of inlining ``name`` 's body.

    Functionally a convenience wrapper around :func:`register_external`:
    same registry, same lookup, same library-link injection.  The
    distinct name surfaces the intent ("don't lower this callee into a
    kernel; emit it as an opaque call") and lets callers omit
    ``ExternalSignature`` boilerplate at the call site.

    :param name: name as it appears at the Fortran ``CALL`` site.
    :param c_name: ``bind(c, name=...)`` symbol the C call invokes;
        defaults to ``name`` when omitted (the common case where the
        Fortran name is also the ``extern "C"`` symbol).
    :param args: the ``bind(c)`` parameter list -- same shape as
        :class:`ExternalSignature.args`.
    :param libraries: shared libraries that export ``c_name`` -- merged
        into ``compiler.linker.args`` so the SDFG ``.so`` resolves the
        symbol at load time with no ``LD_PRELOAD``.

    For procedures whose Fortran body still lives in the bridge's
    source bundle, also strip the body (or USE-import only the
    interface) so flang does not inline ``name`` ahead of dispatch.

    :param stub: drop the call entirely (no library node) while still leaving
        the procedure external -- excise infrastructure a kernel pulls in only
        structurally (helpers whose unlowerable bodies would otherwise block
        the build).  A real run needs a proper shim instead.
    :param dynamic_extents_abi: when ``True``, every dynamic-shape leaf
        crosses the C ABI with one ``int`` extent per dim prepended to
        the pointer.  Set this when the callee was produced by
        ``build_fortran_library(..., bind_c_shim=True)`` -- the shim's
        ``c_f_pointer`` aliases need the runtime extents (see
        :attr:`ExternalSignature.dynamic_extents_abi`).
    :param module_symbol_forward: Fortran module globals to forward
        across the library boundary.  Each entry is a
        :class:`ModuleSymbolForward` ``(module, member, dtype, rank)`` -- see
        :attr:`ExternalSignature.module_symbol_forward` for the
        rationale (per-library Fortran-module-globals issue exposed
        by the velocity dycore + external e2e ASan diagnostic).
    :param callee_ptr_scalar_members: flat names of rank-0 struct members
        the callee's ``bind_c_shim`` takes as a ``type(c_ptr), value``
        pointer -- pass
        ``bind_c_shim.scalar_pointer_members(callee_iface)`` when wiring an
        SDFG-to-SDFG sibling callee so ``emit_call`` passes each such member's
        ADDRESS (not its value) even when the caller holds it as a symbol (see
        :attr:`ExternalSignature.callee_ptr_scalar_members`).
    """
    register_external(
        name,
        ExternalSignature(
            c_name=c_name or name,
            args=tuple(args),
            libraries=tuple(libraries),
            stub=stub,
            dynamic_extents_abi=dynamic_extents_abi,
            module_symbol_forward=tuple(ModuleSymbolForward(*f) for f in module_symbol_forward),
            callee_ptr_scalar_members=frozenset(callee_ptr_scalar_members),
        ),
    )


def apply_external_functions(
    external_functions: Iterable[ExternalFunction] = (), do_not_emit: Iterable[str] = ()
) -> None:
    """Register the bridge half of the unified external-function policy.

    This is the bridge-side mirror of the inliner's
    :func:`dace_fortran.fparser_inliner.inline_to_ast` /
    :func:`dace_fortran.preprocess.merge_used_modules` ``external_functions`` /
    ``do_not_emit`` parameters -- ONE policy, declared once per target, drives
    both halves: the inliner stubs each named procedure's body (so its
    unlowerable internals never enter the TU) and this populates the registry
    that ``builder.emit_library.emit_call`` reads to lower the surviving call:

    * each :class:`~dace_fortran.external_functions.ExternalFunction` becomes an
      **emitted** external -- a ``CALL`` lowers to an :class:`ExternalCall`
      library node bound to ``f.symbol`` (its ``c_function`` or ``name``), with
      ``f.library`` linked in.  The argument order/identity comes from the HLFIR
      call site (``args=()`` -> ``emit_call`` derives a conservative plan), so a
      minimal ``ExternalFunction(name, c_function, library)`` is enough.  Rich
      ABIs (AoS structs, ``MPI_Comm``, dynamic extents, intent narrowing) still
      register an authored :class:`ExternalSignature` via :func:`keep_external`.
    * each ``do_not_emit`` name becomes an **ignored** external -- ``stub=True``,
      so the call is dropped (no node).  ``ignore`` is a subset of don't-inline.

    Validation (no duplicate names, no name in both lists) runs first via
    :func:`dace_fortran.external_functions.validate`, so an inconsistent policy
    is rejected before any registration mutates the registry.

    :param external_functions: procedures to emit as external calls.
    :param do_not_emit: procedure names whose calls are dropped entirely.
    """
    from dace_fortran.external_functions import validate

    external_functions = list(external_functions)
    do_not_emit = list(do_not_emit)
    validate(external_functions, do_not_emit)
    for f in external_functions:
        keep_external(f.name, c_name=f.symbol, libraries=(f.library,) if f.library else ())
    for name in do_not_emit:
        keep_external(name, stub=True)


def lookup_external(name: str) -> ExternalSignature | None:
    """Return the registered signature for ``name``, or ``None``."""
    return _STATE.signatures.get(name)


def require_external(name: str) -> ExternalSignature:
    """Return the registered signature for name; KeyError when it is not registered."""
    return _STATE.signatures[name]


def registered_names() -> list[str]:
    """Names registered as external (``keep_external`` / ``register_external``).

    The builder passes these to ``HLFIRModule.externalize_symbols`` so a
    registered callee whose Fortran body is in the (merged) translation unit
    stays an external declaration through ``hlfir-inline-all`` instead of being
    inlined ahead of the ``ExternalCall`` lowering.

    :returns: the registry keys (Fortran call-site names).
    """
    return list(_STATE.signatures)


def positional_arguments(callee_sdfg: dace.SDFG) -> list[str]:
    """Every argument of the callee in Fortran call order, the order of ``ExternalCall.arguments`` and of its ``_aI``
    connectors: each dummy of the entry's interface, a flattened derived-type dummy as its flat leaves in
    flatten-plan order.  A dummy the callee SDFG does not use is listed too."""
    plan_raw = callee_sdfg.__dict__.get("_flatten_plan_raw")  # sidecar set by SDFGBuilder.build()
    iface_raw = callee_sdfg.__dict__.get("_fortran_interface_raw")
    if plan_raw is None or iface_raw is None:
        raise ValueError(
            f"inline_external: {callee_sdfg.name!r} carries no Fortran interface or flatten plan "
            "(build it via SDFGBuilder), so its call order is unknown"
        )
    leaves: dict[str, list[str]] = {}
    for entry in FlattenPlan.from_dict(plan_raw).entries:
        leaves.setdefault(entry.outer_expr.split("%")[0].lower(), []).extend(entry.recipe.flat_names)
    return [leaf for arg in iface_raw["args"] for leaf in leaves.get(arg["name"].lower(), [arg["name"]])]


def returned_dummies(callee_sdfg: dace.SDFG) -> dict[str, str]:
    """``__return_<i>`` array of the callee -> the dummy, or flat record leaf, whose new value it returns.

    :raises ValueError: an array returns something else, a module variable, which no argument of the call receives.
    """
    frozen = get_frozen_signature(callee_sdfg)
    dummies: dict[str, str] = {}
    if frozen is not None:
        flats = member_flat_names(FlattenPlan.from_dict(callee_sdfg.__dict__["_flatten_plan_raw"]))
        dummies = {array: flats.get(name, name) for array, name in frozen.symbol_outputs.items()}
    others = sorted(a for a in callee_sdfg.arrays if a.startswith("__return") and a not in dummies)
    if others:
        names = {a.sdfg_name: a.fortran_name for a in (frozen.args if frozen else ())}
        raise ValueError(
            f"inline_external: {callee_sdfg.name!r} returns {[names.get(a, a) for a in others]}, a written module "
            "variable or other value that no argument of the call receives, which is unsupported"
        )
    return dummies


def promote_to_symbol(sdfg: dace.SDFG, state: SDFGState, edge: Any, dtype: Any) -> str:
    """A new symbol holding the caller's scalar that ``edge`` reads, assigned on the way into ``state``."""
    data = edge.data.data
    desc = sdfg.arrays[data]
    if state.in_degree(edge.src) != 0 or desc.total_size != 1:
        raise ValueError(
            f"inline_external: {data!r} sizes the callee, so it has to be a scalar that is set before the state "
            f"{state.label!r} of the call"
        )
    symbol = sdfg.add_symbol(f"inlined_{data}", dtype, find_new_name=True)
    value = data if isinstance(desc, dace.data.Scalar) else f"{data}[0]"
    state.parent_graph.add_state_before(state, f"{symbol}_assign", assignments={symbol: value})
    return symbol


def inline_external(sdfg: dace.SDFG, name: str, callee_sdfg: dace.SDFG) -> int:
    """Swap every ``ExternalCall`` node for ``name`` in ``sdfg`` with a NestedSDFG of a copy of ``callee_sdfg``,
    no shim or ``.mod`` needed.  Both must come from the same ``hlfir-flatten-structs`` pipeline on the same merged
    source, so the call's I-th argument is the callee's I-th of :func:`positional_arguments`.  A callee symbol that
    is a dummy takes the actual argument of the call, any other keeps its name.

    :param sdfg: The caller SDFG that holds the ExternalCall(s).
    :param name: The Fortran procedure name (matches ``ExternalCall.c_name``
        after the registry's ``c_name or name`` defaulting).
    :param callee_sdfg: The callee's pre-built SDFG.
    :returns: The number of ExternalCall sites replaced.
    :raises ValueError: the call and the callee differ in their arguments, or an actual argument cannot be bound.
    """

    sig = lookup_external(name)
    if sig is None:
        raise ValueError(f"inline_external: {name!r} is not registered as an external")
    target_c_name = sig.c_name
    replaced = 0
    # Walk every state for ExternalCall nodes; we mutate as we go but
    # collect first so the walk isn't disturbed.
    targets = []
    for state in sdfg.states():
        for node in list(state.nodes()):
            if isinstance(node, ExternalCall) and node.c_name == target_c_name:
                targets.append((state, node))
    if not targets:
        return 0
    frozen = get_frozen_signature(callee_sdfg)
    # A dummy with a reserved name (``im``, ``in``) has another name in the SDFG.
    sdfg_names = {a.fortran_name: a.sdfg_name for a in frozen.args} if frozen else {}
    callee_args = [sdfg_names.get(a, a) for a in positional_arguments(callee_sdfg)]
    returned = {array: sdfg_names.get(a, a) for array, a in returned_dummies(callee_sdfg).items()}
    callee_symbols = {str(s) for s in callee_sdfg.free_symbols}
    replaced = 0
    for state, node in targets:
        if len(node.arguments) != len(callee_args):
            raise ValueError(
                f"inline_external: the call to {name!r} in {state.label!r} passes {len(node.arguments)} arguments, "
                f"but {callee_sdfg.name!r} takes {len(callee_args)}: {callee_args}"
            )
        edges = list(state.in_edges(node)) + list(state.out_edges(node))
        # ExternalCall connectors are ``_aI`` (in) and ``_aI_o`` (out).
        incoming = {int(e.dst_conn[2:]): e for e in state.in_edges(node)}
        outgoing = {int(e.src_conn[2:].removesuffix("_o")): e for e in state.out_edges(node)}
        in_map: dict = {}
        out_map: dict = {}
        # Module variables and extents of assumed shapes, which no argument of the call stands for.
        symbol_mapping = {s: s for s in callee_symbols - set(callee_args) if s in sdfg.symbols or s in sdfg.arrays}
        for index, (dummy, actual) in enumerate(zip(callee_args, node.arguments, strict=True)):
            read, written = incoming.get(index), outgoing.get(index)
            if dummy in callee_sdfg.arrays:
                if read is None and written is None:
                    raise ValueError(
                        f"inline_external: {name!r} takes {dummy!r} as data, but the call passes {actual!r}, which "
                        "is a symbol or a constant of the caller"
                    )
                if read is not None:
                    in_map[dummy] = read
                if written is not None:
                    out_map[dummy] = written
            elif dummy in callee_symbols:
                symbol_mapping[dummy] = (
                    actual if read is None else promote_to_symbol(sdfg, state, read, callee_sdfg.symbols[dummy])
                )
        for array, dummy in returned.items():
            index = callee_args.index(dummy)
            if index not in outgoing:
                raise ValueError(
                    f"inline_external: {name!r} assigns {dummy!r}, but the call passes {node.arguments[index]!r}, "
                    "which cannot receive the new value"
                )
            out_map[array] = outgoing[index]
        inner = copy.deepcopy(callee_sdfg)  # each call site restates it in its own containers
        nested = state.add_nested_sdfg(
            inner,
            inputs=connectors(in_map),
            outputs=connectors(out_map),
            symbol_mapping=symbol_mapping,
            name=f"{name}_inlined_{replaced}",
        )
        for conn, e in in_map.items():
            state.add_memlet_path(e.src, nested, dst_conn=conn, memlet=e.data)
        for conn, e in out_map.items():
            state.add_memlet_path(nested, e.dst, src_conn=conn, memlet=e.data)
        for e in edges:
            state.remove_edge(e)
        state.remove_node(node)
        # A scalar that became a symbol, or a dummy the callee does not use, leaves its access node behind.
        for end in dict.fromkeys(end for e in edges for end in (e.src, e.dst) if end is not node):
            if state.degree(end) == 0:
                state.remove_node(end)
        # An explicit-shape dummy may be shorter than its actual: the connector becomes a view of the caller's array.
        dace.sdfg.dealias.integrate_nested_sdfg(inner)
        replaced += 1
    return replaced


def clear_external_registry() -> None:
    """Drop all registrations and restore ``compiler.linker.args`` to
    its pre-registration value (test isolation / no global leak)."""
    _STATE.signatures.clear()
    if _STATE.orig_linker_args is not None:
        import dace

        dace.Config.set("compiler", "linker", "args", value=_STATE.orig_linker_args)
        _STATE.orig_linker_args = None


@dace.library.expansion
class ExpandExternalCallPure(ExpandTransformation):
    """Lower :class:`ExternalCall` to a side-effecting CPP tasklet.

    The expansion appends the ``extern "C"`` declaration to the
    parent SDFG's global code (duplicate identical declarations are
    legal C++) and returns a tasklet that wraps the C call -- the
    library node's connectors are inherited verbatim, so the
    surrounding dataflow is unchanged.
    """

    environments: ClassVar[list[type]] = []

    @staticmethod
    def expansion(
        node: LibraryNode, parent_state: SDFGState, parent_sdfg: dace.SDFG, *args: Any, **kwargs: Any
    ) -> dace.nodes.Tasklet:
        assert isinstance(node, ExternalCall)
        if node.c_decl:
            parent_sdfg.append_global_code(node.c_decl)
        return dace.sdfg.nodes.Tasklet(
            node.label,
            dict(node.in_connectors),
            dict(node.out_connectors),
            node.body,
            language=dace.dtypes.Language.CPP,
            side_effects=True,
        )


@library_node
class ExternalCall(dace.sdfg.nodes.LibraryNode):
    """SDFG library node calling a separately-compiled external
    ``bind(c)`` function.

    The node carries the ``extern "C"`` declaration and the call
    statement as properties; its :class:`ExpandExternalCallPure`
    expansion lowers it to a side-effecting CPP tasklet at code-gen
    time.  Array-arg connectors are pointers (read / written per
    ``intent``) and the corresponding edges are whole-array memlets
    against the same data container -- the C call writes through the
    out-connector pointer (which aliases the same storage as the in
    pointer) so the dataflow sees both the read dependency and the
    write-back.
    """

    implementations = {"pure": ExpandExternalCallPure}
    default_implementation = "pure"

    #: ``bind(c, name=...)`` symbol the C call invokes.
    c_name = dace.properties.Property(dtype=str, default="")
    #: ``extern "C" void <c_name>(...);`` -- appended to SDFG global code.
    c_decl = dace.properties.Property(dtype=str, default="")
    #: The CPP statement(s) the expanded tasklet runs (the call line).
    body = dace.properties.Property(dtype=str, default="")
    #: The Fortran call's actual arguments in call order, a derived-type one as its members: ``_aI`` is the I-th.
    arguments = dace.properties.ListProperty(element_type=str, default=[])
    #: SDFG symbol names the ``body`` forwards to the callee (dynamic-member
    #: extents + lower bounds).  Reported through :attr:`free_symbols` so a
    #: PASS-THROUGH array's ``offset_<arr>_d<i>`` / ``<arr>_d<i>`` -- referenced
    #: ONLY in the call string, never in an outer index -- is not dropped by the
    #: unused-symbol prune, which would leave the emitted call referencing an
    #: undeclared symbol.
    symbol_deps = dace.properties.ListProperty(element_type=str, default=[])

    def __init__(
        self,
        name: str,
        *,
        c_name: str = "",
        c_decl: str = "",
        body: str = "",
        symbol_deps: Iterable[str] | None = None,
        arguments: Iterable[str] | None = None,
        inputs: Collection[str] | Mapping[str, Any] | None = None,
        outputs: Collection[str] | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, inputs=inputs or set(), outputs=outputs or set(), **kwargs)
        self.c_name = c_name
        self.c_decl = c_decl
        self.body = body
        self.symbol_deps = list(symbol_deps or [])
        self.arguments = list(arguments or [])

    @property
    def free_symbols(self) -> set:
        fsyms = super().free_symbols
        fsyms.update(str(dep) for dep in self.symbol_deps)  # dace types the Property as ``list[type[str]]``
        return fsyms

    def validate(self, sdfg: dace.SDFG, state: SDFGState) -> None:
        """Reject the node if the C body does not actually call ``c_name``
        or leaves a connector unreferenced.

        The body is verbatim C: at minimum a call ``<c_name>(<args>);``, or
        (for an array-of-structs argument) that call wrapped by a local
        ``struct`` buffer pack / unpack.  The corruption to guard against is a
        renamed / stale call identifier binding the wrong external, so require
        a call to ``c_name`` to be present.  (Connector use is not required per
        connector: an ``inout`` array's read connector intentionally aliases
        its write connector, and only the writable one appears in the body.)"""
        if not re.search(r"\b" + re.escape(self.c_name) + r"\s*\(", self.body):
            raise ValueError(f"ExternalCall {self.label!r}: body {self.body!r} does not call {self.c_name!r}")
