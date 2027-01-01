# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Registry for external **ISO_C_BINDING ``bind(c)``** function calls.

A ``CALL`` of a registered function lowers (``builder.emit_library.emit_call``) to an :class:`ExternalCall` library
node, expanded to a side-effecting CPP tasklet.  The registered ``.so`` libraries are merged into
``compiler.linker.args``, so the SDFG library resolves them at load time with no ``LD_PRELOAD``.

**The target MUST present a ``bind(c, name=...)`` symbol**: Fortran name mangling and ``.mod`` files are
compiler-specific, so for a non-``bind(c)`` routine write a thin ``bind(c)`` shim and register its name.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, NamedTuple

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
from dace_fortran.external_functions import ExternalFunction, validate_registry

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

    The Fortran shape (``kind``) and the C ABI (``c_abi``) are separate axes: a derived type can cross as a packed
    struct pointer or as the per-member SoA slots the bridge already produces.

    :ivar kind: Fortran-side shape of the arg.

        * ``ARRAY`` -- a flat array dummy, by default a ``<ctype> *``.
        * ``SCALAR`` -- a scalar dummy, by default by-value.
        * ``AOS`` -- a whole derived-type dummy that ``hlfir-marshal-external-structs`` expanded into per-member
          slots.
        * ``COMM`` -- a C ``MPI_Comm`` handle, by value and read-only.  The SDFG container is retyped to
          ``dace.dtypes.opaque("MPI_Comm")``, and the ``bind(c)`` shim (or DaCe's MPI integration) does the
          ``MPI_Comm_f2c``.

    :ivar c_abi: how the arg crosses to the external; ``None`` takes the natural mapping of ``kind``.

        * ``VALUE``, ``POINTER`` -- the defaults of ``SCALAR`` and ``ARRAY``.
        * ``AOS_STRUCT_PTR`` -- default of ``AOS``: ``emit_call`` re-packs the flats into a stack struct, passes
          ``&buf`` as ``void *`` and unpacks, in the directions ``intent`` gives.
        * ``PER_MEMBER_SOA`` -- ``AOS`` only: the per-member slots are forwarded verbatim, one pointer per leaf
          member in marshal-expansion order, which is what a sibling SDFG built from the same source expects.

    :ivar dtype: element dtype, a key of :data:`C_TYPES`; ignored for ``AOS`` and ``COMM``.
    :ivar intent: defaults to ``INOUT``: the callee is opaque, a missed write is a wrong result and an over-declared
        access only costs optimisation.  A by-value scalar is read-only regardless.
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
        """C parameter type for this arg's ``extern "C"`` declaration.  Empty for ``PER_MEMBER_SOA``, whose
        per-leaf parameters ``emit_call`` renders per call site.

        :raises ValueError: unsupported ``kind`` or ``dtype``.
        """
        if self.kind is ArgKind.COMM:
            return _OPAQUE_COMM_DTYPE
        if self.kind is ArgKind.AOS:
            abi = self.resolved_c_abi()
            if abi is CAbi.AOS_STRUCT_PTR:
                return "void *"  # address of the re-packed AoS buffer
            if abi is CAbi.PER_MEMBER_SOA:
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
    # Fortran module globals to forward into the callee's library before each call (``rank`` 0 or a fixed-shape
    # array).  Each library has its own copy of a module's variables, so ``emit_call`` reads the outer
    # ``__<module>_MOD_<member>`` and appends it after every other C argument, and
    # :func:`dace_fortran.bindings.emit_bind_c_shim` writes it to the inner copy.
    module_symbol_forward: tuple[ModuleSymbolForward, ...] = field(default_factory=tuple)
    # ``emit_call`` prepends one ``int`` extent per dynamic-shape dim ahead of every dynamic-shape leaf.  Set for a
    # callee built by ``build_fortran_library(..., bind_c_shim=True)``, whose ``c_f_pointer`` aliases need them.
    dynamic_extents_abi: bool = False
    # Flat names of rank-0 struct members the callee's ``bind_c_shim`` takes as ``type(c_ptr), value``
    # (:func:`dace_fortran.bindings.bind_c_shim.scalar_pointer_members`): ``emit_call`` passes a scratch cell's address
    # even when the caller holds the member as a symbol.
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
    """Shared-linker tokens for ``libraries``: absolute ``.so`` paths and one rpath per directory.  They land before
    the SDFG objects on the link line, so ``--no-as-needed`` keeps the default from dropping them.

    :param libraries: paths to the registered ``.so`` libraries.
    """
    so_paths = [Path(lib).resolve() for lib in libraries]
    rpath_dirs = list(dict.fromkeys(p.parent for p in so_paths))
    return ["-Wl,--no-as-needed"] + [str(p) for p in so_paths] + [f"-Wl,-rpath,{d}" for d in rpath_dirs]


def _apply_linker_config() -> None:
    """Set ``compiler.linker.args`` to its original value plus the link flags of every registration."""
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
    """Leave ``name`` external: every ``CALL name(...)`` becomes an :class:`ExternalCall` node instead of being
    inlined.  :func:`register_external` without the :class:`ExternalSignature` boilerplate.  Where the Fortran body is
    in the bridge's sources, also strip it so flang does not inline it first.

    :param name: name at the Fortran ``CALL`` site.
    :param c_name: ``bind(c)`` symbol, defaults to ``name``.
    :param args: the ``bind(c)`` parameter list.
    :param libraries: shared libraries that export the symbol.
    :param stub: drop the call entirely (see :class:`ExternalSignature`).
    :param dynamic_extents_abi: see :attr:`ExternalSignature.dynamic_extents_abi`.
    :param module_symbol_forward: ``(module, member, dtype, rank)`` tuples, see
        :attr:`ExternalSignature.module_symbol_forward`.
    :param callee_ptr_scalar_members: see :attr:`ExternalSignature.callee_ptr_scalar_members`.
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
    """Register the bridge half of the external-function policy the inliner
    (:func:`dace_fortran.fparser_inliner.inline_to_ast`) gets the same two lists for: it stubs each named body, this
    registers how the surviving calls lower.

    Each :class:`~dace_fortran.external_functions.ExternalFunction` is emitted as a call to ``f.symbol`` linked against
    ``f.library``, with arguments taken from the HLFIR call site (richer ABIs use :func:`keep_external`).  Each
    ``do_not_emit`` call is dropped.  The policy is validated before anything is registered.

    :param external_functions: procedures to emit as external calls.
    :param do_not_emit: procedure names whose calls are dropped.
    """
    external_functions = list(external_functions)
    do_not_emit = list(do_not_emit)
    validate_registry(external_functions, do_not_emit)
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
    # Collected first: the replacement mutates the states.
    targets = [
        (state, node)
        for state in sdfg.states()
        for node in state.nodes()
        if isinstance(node, ExternalCall) and node.c_name == sig.c_name
    ]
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
        dace.Config.set("compiler", "linker", "args", value=_STATE.orig_linker_args)
        _STATE.orig_linker_args = None


@dace.library.expansion
class ExpandExternalCallPure(ExpandTransformation):
    """Lower :class:`ExternalCall` to a side-effecting CPP tasklet.

    The ``extern "C"`` declaration goes to the parent SDFG's global code (identical duplicates are legal C++) and the
    tasklet inherits the node's connectors.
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
    """SDFG library node calling a separately-compiled external ``bind(c)`` function.

    Array connectors are pointers, wired with whole-array memlets on the same container: the C call writes through the
    out connector, which aliases the in pointer, so dataflow sees the read and the write-back.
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
        """Reject a body without a call to ``c_name``: a stale identifier would bind the wrong external.  Connector
        use is not checked, an ``inout`` array's read connector aliases its write connector."""
        if not re.search(r"\b" + re.escape(self.c_name) + r"\s*\(", self.body):
            raise ValueError(f"ExternalCall {self.label!r}: body {self.body!r} does not call {self.c_name!r}")
