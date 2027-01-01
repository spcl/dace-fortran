# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``SDFGBuilder`` walks the HLFIR AST of the C++ bridge and builds a DaCe SDFG.

A write to a symbol becomes an interstate assignment, every other write a tasklet in the current state, and loops
and conditionals open fresh regions with a nested ``Ctx``. The sibling modules hold the emitters.

Every read of a std::vector attribute (``ast_node.children``, ``var.shape_symbols``) copies it, so hot paths cache
it in a local.
"""

from __future__ import annotations

import ast
import gc
import weakref
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple, cast

import numpy as np
from dace import SDFG, InterstateEdge, Memlet, SDFGState, config, data, dtypes
from dace.data import Array, Scalar
from dace.frontend.python import astutils
from dace.sdfg.state import ControlFlowRegion, LoopRegion
from dace.sdfg.utils import specialize_symbols
from dace.subsets import Subset

from dace_fortran.array_placement import (
    assign_invariant_extents_once,
    extent_at_call,
    size_arrays_where_allocated,
)
from dace_fortran.bindings.frozen_signature import (
    HOST_STORAGE,
    FrozenArg,
    FrozenArgKind,
    FrozenSignature,
    ModuleOrigin,
    attach_to_sdfg,
    dtype_string,
)
from dace_fortran.bridge_types import HlfirModule
from dace_fortran.build_bridge import hb
from dace_fortran.builder.auto_dim_symbols import AutoDimSDFG
from dace_fortran.builder.context import Ctx
from dace_fortran.builder.descriptors import (
    add_descriptors,
    sdfg_name,
)
from dace_fortran.builder.diagnostics import (
    collect_needed_symbols,
    diagnose_unresolved_access_nodes,
    diagnose_unresolved_free_symbols,
)
from dace_fortran.builder.emit_cfg import (
    emit_assign,
    emit_cond,
    emit_declare_transient,
    emit_guard,
    emit_lbound_guard,
    emit_loop,
    emit_symbol_init,
    emit_while,
)
from dace_fortran.builder.emit_library import (
    emit_blas,
    emit_break,
    emit_call,
    emit_copy,
    emit_fft,
    emit_fft_interpolate,
    emit_io,
    emit_lapack,
    emit_libcall,
    emit_memset,
    emit_mpi,
    emit_reduce,
    emit_return,
    emit_unsupported_libcall,
)
from dace_fortran.builder.emit_tasklet import emit_scalar_assign
from dace_fortran.builder.hoist_conditional_sizing import hoist_conditional_sizing
from dace_fortran.builder.loop_local_arrays import place_loop_local_arrays_on_stack
from dace_fortran.builder.names import DACE_NAME_PREFIX, RESERVED_DACE_NAMES, python_keyword_of
from dace_fortran.builder.post_gen import run_post_gen_passes
from dace_fortran.builder.prune_unused_arrays import prune_unused_arrays
from dace_fortran.builder.records import NodeLike, SyntheticVar, VarLike, global_is_baked_constant
from dace_fortran.builder.statement_order import enforce_statement_order
from dace_fortran.builder.view_interstate_reads import stage_view_reads_off_interstate_edges
from dace_fortran.builder.zero_init import written_data, zero_init_unwritten_transients
from dace_fortran.entry_names import split_qualified_entry
from dace_fortran.symbol_writeback import (
    assignable_member,
    assigned_symbols,
    output_name,
    record_member_targets,
    store_entry_values,
    write_back_assigned_symbols,
)

# Bridge pass pipelines.  Order matters  --  see ``README.md``.  The two halves are split where the multi-file
# pipeline checks that inlining left no unresolved call.
_INLINING_PASSES = (
    # Erase stubbed (do_not_emit) calls FIRST: an opaque use blocks later rewrites (a dbg_print holding a copy-in temp
    # made hlfir-fold-copy-in-out bail, silently dropping writes).
    "hlfir-drop-stub-calls,"
    # ALLOCATE(x, SOURCE=y) reaches us as Fortran-runtime calls the bridge does not model, which left x
    # unsized and without y's values; rewrite it to the allocmem + ``x = y`` form a plain ALLOCATE takes.
    "hlfir-lower-allocate-source,"
    # Erase unused dispatch-table bindings, so symbol-dce can drop the polymorphic procedures behind them.
    "hlfir-prune-unreachable,"
    # Drop unreachable functions before any lowering: a merged USE closure carries modules the bridge cannot lower.
    "symbol-dce,"
    # Lower fir.select_case before inline-all, which segfaults inlining it.
    "lower-fir-select-case,"
    # LLVM 23 emits fir.logical_and/or and fir.eqv/neqv; rewrite them to the 21/22 shape the bridge reads.
    "lower-fir-logical-ops,"
    # LLVM 23 emits a section's extent clamp as arith.maxsi already; the bridge's readers below need the select.
    "lower-arith-minmax,"
    # LLVM 23 nullifies allocatable/pointer components through fir.coordinate_of stores; erase them (21/22 shape).
    "erase-component-null-init,"
    # Structurize callees before inlining: splicing a multi-block callee (early RETURN) into ``fir.if`` /
    # ``fir.do_loop`` corrupts the region.
    "lift-cf-to-scf,"
    # Delete errore / finish calls before inlining: their STOP branch stays multi-block and crashes
    # ``mlir::inlineCall``. See ``passes/StripErrorHelpers.cpp``.
    "hlfir-strip-error-helpers,"
    # Delete stdout / stderr I/O before inlining. File-bound chains stay for ``recognizeIoCall``. See
    # ``passes/StripRuntimeIo.cpp``.
    "hlfir-strip-runtime-io,"
    "hlfir-inline-all,"
    # Fold string compares and delete character calls, after inline-all so a callee's flag compare sees the literal.
    "hlfir-strip-character-runtime,"
    # Unwrap ``hlfir.eval_in_mem``, which inlined array-valued returns leave behind and the bridge cannot read.
    "hlfir-unwrap-eval-in-mem,"
    # Erase element alias declares of inlined elementals before flatten-structs.
    "hlfir-fold-element-aliases,"
    # Materialise copy-in temps of noncontiguous slice arguments, after inline-all.
    "hlfir-expand-vector-subscript-gather,"
    # Its scatter sibling: ``d(cols) = source`` becomes an explicit DO loop.
    "hlfir-expand-vector-subscript-scatter,"
    # Drop private callee bodies once inlined  --  otherwise their
    # declares leak into extract_vars as stray scalars.
    "symbol-dce,"
    # Devirtualise ``fir.dispatch`` / ``fir.select_type``, the rest is rejected next.
    "fir-polymorphic-op,"
    "hlfir-reject-polymorphism,"
)
_LOWERING_PASSES = (
    # List the DEALLOCATEs of the caller's storage for the bindings to refuse, before any pass drops one.
    "hlfir-record-caller-deallocations,"
    # Turn sequence-association adapters into section designates, after inline-all and before flatten-structs.
    "hlfir-rewrite-sequence-association,"
    # Fold copy_in / copy_out around a dummy bound to a view actual, after sequence association and before
    # mark-bounds-remap-views.
    "hlfir-fold-copy-in-out,"
    # Lift allocatable array-of-records members to top-level companions, before flatten-structs.
    "hlfir-lift-alloc-array-of-records,"
    # Lift arrays of pointer-only records (Graupel ``q(N)``) to flat transients, which flatten-structs would reject.
    "hlfir-lift-aos-pointer-records,"
    # Split alloc-array-of-records dummies before marshal-external-structs, so its member designates land on the new
    # dummies. Unroll the double-buffer time-level toggle (ICON ``nvar``) before the split, which rejects a reassigned
    # toggle.
    "hlfir-eliminate-double-buffer-toggle,"
    "hlfir-split-aor-dummies,"
    # Expand struct arguments of ``keep_external`` calls to members, before flatten-structs.
    "hlfir-marshal-external-structs,"
    # Erase guards that dereference a never-allocated record member (already UB in Fortran), before flatten-structs
    # mints unbindable companions.
    "hlfir-prune-never-allocated-member-deref,"
    # Count the subscripts of an inlined array of records from the bounds of its actual, which its members keep.
    "hlfir-rebase-inlined-record-dummies,"
    "hlfir-flatten-structs,"
    # After flatten-structs and before preserve-mutable-globals, which must see the globals minted here.
    "hlfir-flatten-global-scalar-reads,"
    # Mark bounds-remap pointer assignments before rewrite-pointer-assigns, which cannot express a rank reshape.
    # ``descriptors.py`` emits the View.
    "hlfir-mark-bounds-remap-views,"
    # Rewrite ``ptr => target`` to the target's storage (strict no aliasing, warns), after flatten-structs.
    "hlfir-rewrite-pointer-assigns,"
    "hlfir-propagate-shapes,"
    # SSA-version a reassigned scalar used as an array extent, else both allocations bind the mutable one. After
    # inlining.
    "hlfir-version-shape-scalars,"
    # Lift inline reductions (``max(x, MAXVAL(s))``) into temps, which a tasklet expression cannot render.
    "hlfir-lift-reduction-operands,"
    "hlfir-default-intent,"
    # Lift cf.br / cf.cond_br loops into scf.while so extract_ast can walk them.
    "lift-cf-to-scf,"
    # Copy a scalar that bounds a declared array and is written afterwards. After default-intent, which keeps a
    # written dummy's entry value in the dummy itself.
    "hlfir-snapshot-declared-bounds,"
    # Count the subscripts of an inlined dummy from the bounds of its actual. After the snapshot, which keeps the bounds
    # it reads at their value on entry.
    "hlfir-rebase-inlined-dummies,"
    # Clear the initialiser of globals the IR never writes, else sccp bakes it over the caller's value. After
    # inline-all, before sccp.
    "hlfir-preserve-mutable-globals,"
    # Fold ``fir.box_rank`` so ``SELECT RANK`` keeps one branch. After inline-all, before canonicalize.
    "hlfir-fold-assumed-rank-queries,"
    # Promote single-constant-store scalars to SSA so SCCP can fold the branches they control.
    "hlfir-fold-constant-scalars,"
    # Final fold. LLVM 23's canonicalize forms ``arith.maxsi``, which lower-arith-minmax undoes.
    "sccp,canonicalize,cse,lower-arith-minmax"
)

DEFAULT_PIPELINE = _INLINING_PASSES + _LOWERING_PASSES
# Several files parsed into one module: the same passes, failing on a call that no file defines.
MULTI_FILE_PIPELINE = _INLINING_PASSES + "hlfir-verify-no-unresolved-calls," + _LOWERING_PASSES


def reject_unlowered_expressions(sdfg: SDFG) -> None:
    """Refuse an SDFG still carrying the bridge's ``?`` placeholder, naming the edge: it would otherwise surface as an
    opaque ``SyntaxError`` or ship a wrong subset.
    """
    leaks = []
    for sd in sdfg.all_sdfgs_recursive():
        for state in sd.states():
            for edge in state.edges():
                subsets = (str(edge.data.subset), str(edge.data.other_subset))
                if any("?" in s for s in subsets):
                    leaks.append(f"{sd.name}/{state.label}: memlet {edge.data.data} [{', '.join(subsets)}]")
        for isedge in sd.all_interstate_edges():
            for target, expr in isedge.data.assignments.items():
                if "?" in str(expr):
                    leaks.append(f"{sd.name}: interstate assignment {target} = {expr}")
            if "?" in str(isedge.data.condition.as_string):
                leaks.append(f"{sd.name}: interstate condition {isedge.data.condition.as_string}")
    if leaks:
        raise RuntimeError(
            "bridge emitted unlowered '?' placeholders into the SDFG ("
            + str(len(leaks))
            + " site(s)); the Fortran construct behind each is not supported yet:\n  "
            + "\n  ".join(leaks[:20])
        )


def reject_loop_iterator_assignments(sdfg: SDFG) -> None:
    """Refuse an interstate assignment to a ``LoopRegion``'s own iterator inside it, which races with its update."""
    sites = []
    for sd in sdfg.all_sdfgs_recursive():
        for loop in sd.all_control_flow_regions():
            if not isinstance(loop, LoopRegion) or not loop.loop_variable:
                continue
            for edge in loop.all_interstate_edges():
                if loop.loop_variable in edge.data.assignments:
                    sites.append(f"{sd.name}/{loop.label}: {edge.src.label} -> {edge.dst.label}")
    if sites:
        raise RuntimeError("an interstate edge assigns the iterator of its own LoopRegion:\n  " + "\n  ".join(sites))


def _resolve_alias(target: str, aliases: dict[str, str]) -> str:
    """``target`` with every alias it names replaced by that alias's target, until no alias is left (or a cycle
    returns an expression already seen)."""
    seen: set[str] = set()
    while target not in seen:
        seen.add(target)
        replacer = astutils.ASTFindReplace(dict(aliases))
        tree = replacer.visit(ast.parse(target))
        if not replacer.replace_count:
            break
        target = ast.unparse(tree)
    return target


def collapse_symbol_aliases(sdfg: SDFG, aliases: dict[str, str], *, keep_target_dtype: bool) -> None:
    """Rename every alias onto its target in one walk (a walk per alias dominated large builds) and drop the alias from
    ``sdfg.symbols``. Targets resolve through other aliases first.

    :param keep_target_dtype: restore each target's dtype, which ``replace`` widens to the alias's and so desyncs the
    generated interface.
    """
    present = set(sdfg.symbols) | set(sdfg.arrays) | {str(s) for s in sdfg.free_symbols}
    composed: dict[str, str] = {}
    for alias, target in aliases.items():
        if alias in present and (resolved := _resolve_alias(target, aliases)) != alias:
            composed[alias] = resolved
    target_dtypes = {t: sdfg.symbols[t] for t in composed.values() if t in sdfg.symbols} if keep_target_dtype else {}
    sdfg.replace_dict(composed)
    for alias in composed:
        if alias in sdfg.symbols:
            sdfg.remove_symbol(alias)
    for name, dtype in target_dtypes.items():
        if name in sdfg.symbols:
            sdfg.remove_symbol(name)
        sdfg.add_symbol(name, dtype)


def initial_values(v: VarLike) -> Any:
    """The initial data of ``v`` per element, as a flat array; the bridge sends a complex element as (re, im)."""
    if v.const_ints:  # integer(8): a double cannot hold every value
        return np.asarray(v.const_ints, dtype=np.int64)
    data = np.asarray(v.const_data, dtype=np.float64)
    return data[::2] + 1j * data[1::2] if v.dtype.startswith("complex") else data


def initial_value_text(value: Any) -> str:
    """``value`` of :func:`initial_values` as tasklet source."""
    return repr(complex(value)) if value.dtype.kind == "c" else repr(float(value))


def _rename_reserved_collisions(sdfg: SDFG) -> dict:
    """Rename arrays and symbols colliding with reserved names to ``program_<name>``. Returns ``{fortran_name:
    dace_name}`` for the binding emitter.
    """
    renames = {}
    for name in list(sdfg.arrays.keys()) + list(sdfg.symbols.keys()):
        if name in RESERVED_DACE_NAMES:
            renames[name] = DACE_NAME_PREFIX + name
    for old, new in renames.items():
        sdfg.replace(old, new)
    return renames


class PositionElement(NamedTuple):
    array: str
    indices: tuple[int, ...]


def _position_symbol_element(name: str, sdfg: SDFG) -> PositionElement | None:
    """The array element a position symbol ``__sym_<array>_<i1>_..._<in>`` names (1-based indices, one per
    dimension of ``array``), or ``None``; the longest array name ``sdfg`` declares wins."""
    if not name.startswith("__sym_"):
        return None
    parts = name[len("__sym_") :].split("_")
    for k in range(len(parts) - 1, 0, -1):
        array, indices = "_".join(parts[:k]), parts[k:]
        if array in sdfg.arrays and all(i.isdigit() for i in indices) and len(indices) == len(sdfg.arrays[array].shape):
            return PositionElement(array, tuple(int(i) for i in indices))
    return None


def demangle_fortran_proc(sym: str) -> str:
    """Procedure name from a flang-mangled func symbol, the part after the last ``P``. Identifiers are lowercase, so the
    upper-case markers are unambiguous.
    """
    if not sym.startswith("_Q"):
        return sym
    p = sym.rfind("P")
    return sym[p + 1 :] if p > 1 else sym


def module_of_fortran_sym(sym: str) -> str | None:
    """Module name of a ``_QM<mod>[P|F]<proc>`` symbol, else ``None``."""
    if not sym.startswith("_QM"):
        return None
    body = sym[3:]
    for i, ch in enumerate(body):
        if ch in ("P", "F"):
            return body[:i].lower() if i > 0 else None
    return None


def _resolve_entry_symbol(module: HlfirModule, entry: str) -> str:
    """Resolve ``entry`` (``proc`` or ``module::proc``) to the flang-mangled func symbol."""
    # ``module::proc`` -> (module, proc); a bare name leaves the module
    # unconstrained.  flang lower-cases Fortran identifiers.
    want_mod_opt, want_proc = split_qualified_entry(entry)
    funcs = list(module.list_functions())
    matches = [
        s
        for s in funcs
        if demangle_fortran_proc(s) == want_proc and (want_mod_opt is None or module_of_fortran_sym(s) == want_mod_opt)
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise RuntimeError(
            f"entry '{entry}': no Fortran procedure of that name in the module; "
            f"available: {sorted({demangle_fortran_proc(s) for s in funcs})}"
        )
    raise RuntimeError(
        f"entry '{entry}' is ambiguous -- {len(matches)} procedures match ({matches}); qualify it as module::proc"
    )


class SDFGBuilder:
    """Walks the HLFIR AST and emits a DaCe SDFG: ``SDFGBuilder("code.hlfir").build()``.

    ``variables`` is the bridge's full list, split into ``arrays`` (rank > 0), ``symbols`` (scalars used in shapes,
    bounds or conditions) and ``scalars`` (the rest).
    """

    __slots__ = (
        "_fortran_interface_raw",
        "_id_counter",
        "_output_entry_values",
        "_symbol_dummy_outputs",
        "_symbol_member_paths",
        "_unreturned_writes",
        "_value_symbol_provenance",
        "access_caches",
        "arrays",
        "ast",
        "complex_component_aliases",
        "dace_name_map",
        "entry",
        "extent_aliases",
        "fortran_source",
        "module",
        "mpi_posts",
        "object_alias_defs",
        "object_alias_flat_members",
        "object_aliases",
        "offset_values",
        "scalars",
        "symbols",
        "value_symbols",
        "variables",
        "write_set",
    )

    module: HlfirModule
    entry: str | None
    #: Fortran source text the HLFIR was lowered from (pointer-alias scan); ``''`` when unknown.
    fortran_source: str
    _fortran_interface_raw: Any
    #: ``<name>_out`` argument -> the entry dummy whose new value it returns.
    _symbol_dummy_outputs: dict[str, str]
    _symbol_member_paths: dict[str, str]
    _unreturned_writes: list[str]
    #: Returned array -> what it holds at entry: a symbol, or ``0`` for an INTENT(OUT) dummy.
    _output_entry_values: dict[str, str]
    variables: list[Any]
    value_symbols: list[Any]
    ast: list[Any]
    #: Names the routine may store into; ``None`` until ``routine_write_set`` computes it.
    write_set: set[str] | None
    arrays: dict[str, VarLike]
    symbols: dict[str, VarLike]
    scalars: dict[str, VarLike]
    complex_component_aliases: dict[str, VarLike]
    offset_values: dict[str, int | str | None]
    #: Buffers of the ``MPI_Isend`` / ``Irecv`` emitted so far.
    mpi_posts: list[str]
    extent_aliases: dict[str, str]
    object_aliases: dict[str, str]
    object_alias_defs: set[str]
    object_alias_flat_members: dict[str, str]
    dace_name_map: dict[str, str]
    _value_symbol_provenance: dict[str, tuple[str, str]]
    _id_counter: int
    #: Per-state ``{name: live AccessNode}`` cache behind ``access.acc`` (absent key = state not touched yet).
    access_caches: weakref.WeakKeyDictionary[Any, dict[str, Any]]

    def init_emit_state(self) -> None:
        """Reset the per-build emitter state to its empty defaults."""
        self.fortran_source = ""
        self.value_symbols = []
        self.write_set = None
        self.complex_component_aliases = {}
        self.offset_values = {}
        self.mpi_posts = []
        self.extent_aliases = {}
        self.object_aliases = {}
        self.object_alias_defs = set()
        self.object_alias_flat_members = {}
        self.dace_name_map = {}
        self._value_symbol_provenance = {}
        self._id_counter = 0
        self.access_caches = weakref.WeakKeyDictionary()

    def __init__(
        self,
        hlfir_path: str,
        pipeline: str = DEFAULT_PIPELINE,
        entry: str | None = None,
        character_values: Mapping[str, str] | None = None,
    ) -> None:
        """Parse HLFIR, run the pipeline and classify variables.

        With ``entry`` set, other functions become private so symbol-dce drops them after inlining, else their dummy
        declares leak into ``extract_vars``.

        ``character_values`` states the ``CHARACTER`` dummies the entry tests, e.g. ``{"flag": "c"}``: character data is
        not modelled, so only those arms are computed.
        """
        self.module = hb.HLFIRModule()
        if not self.module.parse_file(hlfir_path):
            raise RuntimeError(f"Cannot parse {hlfir_path}")

        if entry is not None:
            entry = _resolve_entry_symbol(self.module, entry)
            self.module.set_entry_symbol(entry)
        # Cache the (resolved, mangled) entry name so ``sdfg_name`` can name
        # the SDFG (and therefore the generated ``.so``) after the actual
        # procedure.
        self.entry = entry

        # Snapshot the dummy list before flatten-structs destroys it, for ``OriginalInterface``.
        self._fortran_interface_raw = self.module.get_fortran_interface(entry or "")

        # Keep registered externals as declarations, so inline-all does not pull their bodies in.
        from dace_fortran.external import CAbi, registered_names, require_external

        ext_names = registered_names()
        if ext_names:
            self.module.externalize_symbols(ext_names)
            # Tell the marshal pass which externals need struct args expanded. Stubs are excluded: their calls are
            # dropped, and an unmarshallable member would fail the pass.
            emit_names = [n for n in ext_names if not require_external(n).stub]
            self.module.set_external_symbols(emit_names)
            # A call is no write of an argument the external only reads.
            self.module.set_external_read_only(
                {
                    n: [not a.intent.writes or a.resolved_c_abi() is CAbi.VALUE for a in require_external(n).args]
                    for n in emit_names
                }
            )
            # Stub names, so hlfir-drop-stub-calls erases those calls first.
            self.module.set_stub_symbols([n for n in ext_names if require_external(n).stub])

        if character_values:
            self.module.set_character_values({name.lower(): value for name, value in character_values.items()})

        # Passes run before extraction so assumed-shape dummies get real names.
        if pipeline:
            self.module.run_passes(pipeline)

        self._classify()

    @classmethod
    def from_files(cls, hlfir_paths: Sequence[str], *, entry: str, pipeline: str = MULTI_FILE_PIPELINE) -> SDFGBuilder:
        """Parse and merge several HLFIR files, keep ``entry`` as the only public function, check that every call
        resolves, then run the pipeline.

        :param hlfir_paths: HLFIR files. The first is the base, the rest are merged in (``parse_files`` dedups symbols).
        :param entry: Fortran name (``kernel`` / ``mod::sub``) of the subroutine to build.
        :param pipeline: pass pipeline to run before extraction.
        """
        obj = cls.__new__(cls)
        # Multi-file builds name the SDFG from the variables' mangled names, not from ``entry``.
        obj.entry = None
        obj.module = hb.HLFIRModule()
        if not obj.module.parse_files(list(hlfir_paths)):
            raise RuntimeError(f"Cannot parse one of {hlfir_paths}")
        entry = _resolve_entry_symbol(obj.module, entry)
        obj.module.set_entry_symbol(entry)
        # Pre-flatten interface snapshot (see ``__init__``).
        obj._fortran_interface_raw = obj.module.get_fortran_interface(entry or "")
        if pipeline:
            obj.module.run_passes(pipeline)
        remaining = obj.module.list_functions()
        if entry not in remaining:
            raise RuntimeError(f"entry '{entry}' dropped by pipeline; remaining: {remaining}")
        obj._classify()
        return obj

    def _classify(self) -> None:
        """Shared post-parse extraction: variables + AST + role split."""
        # Suspend the cyclic GC while extraction mints tens of thousands of acyclic objects: its rescans are O(n^2) (QE
        # ``h_psi`` 793 s to 318 s).
        self.init_emit_state()
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            self.variables = self.module.get_variables()
            # Element values promoted to symbols while resolving extents. Read right after ``get_variables``, which
            # fills them.
            self.value_symbols = self.module.get_value_symbols()
            self.ast = self.module.get_ast()
        finally:
            if gc_was_enabled:
                gc.enable()
        # ``view_alias`` arrays go in ``arrays`` too. A name in both an array and a scalar role (an inlined helper's
        # scalar dummy matching an entry array) goes to ARRAY, else ``emit_tasklet`` wires both.
        array_names = {v.fortran_name for v in self.variables if v.role in ("array", "view_alias", "section_alias")}
        symbol_names = {v.fortran_name for v in self.variables if v.role == "symbol"}
        # Present and absent copies of an inlined optional share a name: the alias carries the data and wins.
        self.arrays = {}
        for v in self.variables:
            if v.role not in ("array", "view_alias", "section_alias"):
                continue
            existing = self.arrays.get(v.fortran_name)
            if existing is not None and existing.role != "array" and v.role == "array":
                continue
            self.arrays[v.fortran_name] = v
        self.symbols = {
            v.fortran_name: v for v in self.variables if v.role == "symbol" and v.fortran_name not in array_names
        }
        self.scalars = {
            v.fortran_name: v
            for v in self.variables
            if v.role == "scalar" and v.fortran_name not in array_names and v.fortran_name not in symbol_names
        }
        # The role dicts must be disjoint, else validation fails much later with an opaque edge error.
        _array_keys = set(self.arrays)
        _symbol_keys = set(self.symbols)
        _scalar_keys = set(self.scalars)
        _ax = _array_keys & _scalar_keys
        _ay = _array_keys & _symbol_keys
        _xy = _scalar_keys & _symbol_keys
        if _ax or _ay or _xy:
            collisions = sorted(_ax | _ay | _xy)
            raise RuntimeError(
                f"variable name collision across role-keyed dicts: {collisions[:5]}.  "
                "A VarInfo's Fortran short name appears in more than one of "
                "builder.arrays / builder.scalars / builder.symbols after the "
                "array-wins de-collision -- means Pass-0 disambiguation in "
                "extract_vars.cpp didn't catch a same-name shadow (typically "
                "an inlined-callee scalar dummy whose name matches an outer "
                "array).  Fix in the disambiguation pass; downstream code "
                "assumes the three dicts are disjoint."
            )
        # A ``REAL(2, N)`` view of COMPLEX storage (QE ``qg``) is no valid DaCe View. It goes in a side dict
        # (``VarInfo.role`` is read-only) and accesses become ``re`` / ``im`` of the source.
        _by_name = {v.fortran_name: v for v in self.variables}
        for _nm, _v in self.arrays.items():
            if _v.role != "view_alias":
                continue
            _src = _by_name.get(_v.view_source or "")
            if _src is None:
                continue
            # Float view of a complex source with a leading ``2`` dim. Its rank need not be the source's plus one, it
            # may alias a slice.
            _shp = [str(s) for s in _v.shape_symbols]
            if (
                str(_v.dtype).startswith(("float", "real"))
                and str(_src.dtype).startswith("complex")
                and _shp
                and _shp[0] == "2"
            ):
                self.complex_component_aliases[_nm] = _v
        # Per-axis offsets for ``offset_<arr>_d<i>``: int, symbol name, or ``None`` (stays free).
        # Extent aliases: ``<arr>_d<i>`` symbols equal to a declared extent, renamed after emission.
        # Whole-object pointer rebinds, filled by ``descriptors.scan_object_aliases``.

    def build(self) -> AutoDimSDFG:
        """Build the SDFG, specialise the offset symbols and attach a frozen signature, which ``codegen.generate_code``
        checks against later drift.
        """
        # DaCe's default lineinfo walks the Python stack on every node, a sixth of a large build, for nothing useful.
        with config.set_temporary("compiler", "lineinfo", value="none"):
            return self._emit_sdfg()

    def _emit_sdfg(self) -> AutoDimSDFG:
        """:meth:`build` with DaCe's line-info inspection off."""
        self._id_counter = 0
        self.mpi_posts = []
        # Every extent stays a required input, and ``AutoDimSDFG`` fills what a direct caller omits.
        sdfg = AutoDimSDFG(sdfg_name(self))
        add_descriptors(self, sdfg)
        # Attach PARAMETER / literal data as constants, else the reads hit uninitialised transients.
        self._register_constants(sdfg)
        # Views need no copy staging, ``acc`` links them on first access.
        ctx = Ctx(sdfg, self)
        # Stamp element value-symbols first, at program entry: later seeds, allocations and shapes use them.
        self._seed_value_symbols(ctx, sdfg)
        # Seed initialised globals the kernel writes.
        self._seed_written_inits(ctx, sdfg)
        self.emit_nodes(ctx, self.ast, sdfg)
        ctx.flush(self)
        # Its memlets name the offsets and the arrays as the builder does, so it runs before both are renamed below.
        stage_view_reads_off_interstate_edges(self, sdfg)
        # Rename identifiers colliding with sympy attributes. ``dace_name_map`` keeps the Fortran names on the Python
        # side.
        self.dace_name_map = _rename_reserved_collisions(sdfg)
        self.dace_name_map |= {
            fortran_name: v.fortran_name for v in self.variables if (fortran_name := python_keyword_of(v.fortran_name))
        }
        # Substitute the offsets: constants become literals (transformations match integer constants), aliases are
        # renamed to their source symbol.
        const_offsets: dict[str, int] = {}
        alias_offsets: dict[str, str] = {}
        for k, v in self.offset_values.items():
            if v is None:
                continue
            if isinstance(v, str):
                alias_offsets[k] = self.dace_name_map.get(v, v)
            else:
                const_offsets[k] = v
        # Keep the inferred offsets inspectable after their symbols are gone.
        sdfg._fortran_offset_values = dict(const_offsets)
        # Check for ``?`` before ``specialize_symbols``, which would fail on it with a bare ``SyntaxError``.
        reject_unlowered_expressions(sdfg)
        # ``specialize_symbols`` also strips nested ``symbol_mapping`` entries, which ``replace_dict`` does not.
        specialize_args: dict[str, float | int | str] = dict(const_offsets)
        specialize_symbols(sdfg, specialize_args)
        # Symbol aliases of offsets.
        collapse_symbol_aliases(sdfg, alias_offsets, keep_target_dtype=False)
        # Extent aliases.
        collapse_symbol_aliases(sdfg, self.extent_aliases, keep_target_dtype=True)
        # The collapses can leave ``klon = klon`` assignments, which a later ``replace_dict`` turns into rejected
        # Symbol keys.
        for e in sdfg.all_interstate_edges():
            for k in [k for k, v in e.data.assignments.items() if str(k) == str(v)]:
                del e.data.assignments[k]
        # An extent the kernel's ALLOCATE assigns starts at 0, Fortran's unallocated array, so a path skipping it does
        # not read it unset.
        assigned = {str(k) for e in sdfg.all_interstate_edges() for k in e.data.assignments}
        # Not ``arglist()``: it raises on a free symbol nobody declared, which validation must reject by name below.
        incoming = {str(s) for s in sdfg.free_symbols} | {k for k, v in sdfg.arrays.items() if not v.transient}
        allocated_extents = sorted(
            f"{name}_d{dim}"
            for name, desc in sdfg.arrays.items()
            for dim, extent in enumerate(desc.shape)
            if str(extent) == f"{name}_d{dim}"
            and str(extent) in assigned
            and (desc.transient or str(extent) not in incoming)  # a used array's shape symbols always count as free
        )
        if allocated_extents:
            sdfg.add_state_before(
                cast(SDFGState, sdfg.start_block),
                "allocated_extents_at_entry",
                is_start_block=True,
                assignments=dict.fromkeys(allocated_extents, "0"),
            )
        self._add_written_symbol_outputs(sdfg)
        # Pin statement order while node ids still are the emission order.
        enforce_statement_order(sdfg)
        # Before the signature snapshot, which must see the cleaned-up signature.
        run_post_gen_passes(sdfg)
        # Prune unreferenced SoA companions, keeping the FlattenPlan's ``flat_names``.
        _plan_raw = self.module.get_flatten_plan() or {}
        _binding_keep = {
            f for e in (_plan_raw.get("entries") or []) for f in (e.get("recipe", {}).get("flat_names") or [])
        }
        # Entry dummies are the caller ABI and module globals are imported by the binding: both stay. The rest is dead.
        _binding_keep |= {
            self.dace_name_map.get(a["name"], a["name"]) for a in (self._fortran_interface_raw or {}).get("args") or []
        }
        _binding_keep |= {
            self.dace_name_map.get(v.fortran_name, v.fortran_name)
            for v in self.variables
            if v.module_origin_mod or v.aos_origin_mod
        }
        prune_unused_arrays(sdfg, binding_names=_binding_keep)
        # Before the two passes below, so the frozen signature sees the final CFG.
        hoist_conditional_sizing(sdfg)
        self._define_local_symbols_at_entry(sdfg)
        self._store_output_entry_values(sdfg)
        self._attach_frozen_signature(sdfg)
        # For the binding emitter, which builds the plan against the final ``sdfg.name``.
        sdfg._fortran_interface_raw = self._fortran_interface_raw
        sdfg._flatten_plan_raw = self.module.get_flatten_plan()
        # Check on the final graph that no write changes what a value-symbol froze.
        self._check_value_symbols_constant(sdfg)
        # Zero-init transients that are read but never written (module-global default state).
        zero_init_unwritten_transients(sdfg, self._value_symbol_provenance)
        reject_unlowered_expressions(sdfg)
        # Arrays private to one loop live on the stack (a VLA when their size is symbolic).
        place_loop_local_arrays_on_stack(sdfg)
        reject_loop_iterator_assignments(sdfg)
        assign_invariant_extents_once(sdfg)
        size_arrays_where_allocated(sdfg)
        # Validate exactly what is returned, once: on a large kernel this takes minutes.
        sdfg.validate()
        return sdfg

    def _add_written_symbol_outputs(self, sdfg: AutoDimSDFG) -> None:
        """Return each module variable, entry dummy or scalar record member that is a symbol and is assigned, in a
        ``__return_<i>`` array: DaCe allocates the one a caller does not pass, also for a loaded SDFG.  Its Fortran
        name is ``<name>_out``, under which the bindings tie it to what it was read from.
        """
        # An INTENT(IN) or VALUE dummy (both "in" here) is never the caller's to change.
        interface = (self._fortran_interface_raw or {}).get("args") or []
        dummies = {self.dace_name_map.get(a["name"], a["name"]): a for a in interface}
        assigned = assigned_symbols(sdfg)
        taken = {str(name).lower() for name in (*sdfg.arrays, *sdfg.symbols, *(a["name"] for a in interface))}
        taken |= {v.fortran_name.lower() for v in self.variables}
        intents = {a["name"].lower(): a["intent"] for a in interface}
        members = record_member_targets(self.module.get_flatten_plan(), intents)
        members = {self.dace_name_map.get(flat, flat): read for flat, read in members.items()}
        outputs: dict[str, str] = {}
        self._symbol_dummy_outputs = {}
        self._symbol_member_paths = {}
        self._unreturned_writes = []
        self._output_entry_values = {}
        for name, v in list(self.symbols.items()):
            dummy = dummies.get(name)
            member = None if dummy else members.get(name)
            # A scalar member of a single module record.
            of_module = bool(v.aos_origin_mod and v.aos_origin_struct and v.aos_member_path) and v.aos_outer_rank == 0
            if dummy:
                written = dummy["intent"] != "in"
            else:
                written = member is not None or bool(v.is_written and (v.module_origin_mod or of_module))
            if not (written and v.rank == 0 and name in assigned):
                continue
            if member is not None and not assignable_member(member):
                self._unreturned_writes.append(
                    f"the kernel writes the record member read as {member!r}, which the bindings cannot assign to, "
                    "which is unsupported"
                )
                continue
            out = output_name(name, taken)
            taken.add(out.lower())
            array = f"__return_{len(outputs)}"
            sdfg.add_array(array, (1,), sdfg.symbols[name])
            record = SyntheticVar(
                fortran_name=out,
                intent="inout",
                dtype=v.dtype,
                rank=1,
                role="array",
                is_written=True,
                shape_symbols=["1"],
                lower_bounds=["1"],
                module_origin_mod="" if dummy else v.module_origin_mod or (v.aos_origin_mod if of_module else ""),
                module_origin_name="" if dummy else v.module_origin_name or (v.aos_origin_struct if of_module else ""),
            )
            self.arrays[array] = record
            self.variables.append(record)
            outputs[name] = array
            if of_module:
                self._symbol_member_paths[array] = v.aos_member_path
            # An INTENT(OUT) dummy has no entry value.
            self._output_entry_values[array] = "0" if dummy and dummy["intent"] == "out" else name
            if dummy:
                self._symbol_dummy_outputs[array] = dummy["name"]
            elif member is not None:
                self._symbol_dummy_outputs[array] = member
        write_back_assigned_symbols(sdfg, outputs)

    def _store_output_entry_values(self, sdfg: AutoDimSDFG) -> None:
        """Give each ``__return_<i>`` array the value on entry, for the paths that assign nothing.  A symbol the
        caller does not pass has none, and reading it here would make it an argument.
        """
        passed = {str(s) for s in sdfg.used_symbols(all_symbols=False)}
        values = {array: v for array, v in self._output_entry_values.items() if v == "0" or v in passed}
        store_entry_values(sdfg, values)

    def _register_constants(self, sdfg: SDFG) -> None:
        """Attach the constant-pool data (``const_data``) to the SDFG. The bridge ships it as double, narrowed here to
        the descriptor's dtype.
        """
        for v in self.variables:
            if not v.const_data:
                continue
            # A global the kernel writes cannot be ``constexpr``, ``_seed_written_inits`` seeds it instead.
            if v.is_written:
                continue
            # Bake only what the caller cannot bind, as ``hlfir-preserve-mutable-globals`` does (PARAMETERs and
            # function-scope SAVE initialisers). Other initialised globals are kwargs.
            if not global_is_baked_constant(v):
                continue
            if v.fortran_name not in sdfg.arrays:
                continue
            desc = sdfg.arrays[v.fortran_name]
            np_dtype = desc.dtype.as_numpy_dtype()
            arr = initial_values(v).astype(np_dtype)
            # A rank-0 constant must be a Python scalar, DaCe cannot emit an array for it.
            if isinstance(desc, Scalar) or v.rank == 0:
                if arr.size != 1:
                    continue
                # Floats stay numpy scalars to keep their precision.
                val = arr.reshape(())[()]
                is_real = np.issubdtype(arr.dtype, np.inexact)
                sdfg.add_constant(v.fortran_name, val if is_real else val.item(), desc)
                continue
            if arr.dtype.kind == "c":  # DaCe writes a constant array's elements as Python literals
                raise NotImplementedError(f"COMPLEX initial data of array {v.fortran_name} is not lowered")
            # The flat init is the array's Fortran storage order; DaCe re-lays the
            # logical value out by the descriptor's strides, so unflatten column-major.
            shape = tuple(int(d) for d in desc.shape)
            if arr.size == int(np.prod(shape)):
                arr = arr.reshape(shape, order="F")
            sdfg.add_constant(v.fortran_name, arr, desc)

    def _seed_written_inits(self, ctx: Ctx, sdfg: SDFG) -> None:
        """Seed written globals that carry an initialiser: a tasklet for a scalar, an interstate assignment for a
        symbol, per-element tasklets for an array.
        """
        scalar_inits, symbol_inits, array_inits = [], [], []
        seeded: set[str] = set()
        for v in self.variables:
            # Every declare of a global (one per function that names it) contributes a VarInfo
            if not (v.is_written and v.const_data) or v.fortran_name in seeded:
                continue
            seeded.add(v.fortran_name)
            if v.rank == 0:
                val = initial_values(v)[0]
                is_int = v.dtype.startswith(("int", "uint")) or v.dtype == "bool"
                expr = str(round(val)) if is_int else initial_value_text(val)
                if v.fortran_name in self.symbols:
                    symbol_inits.append((v.fortran_name, expr))
                elif v.fortran_name in self.scalars:
                    scalar_inits.append((v.fortran_name, expr))
            elif v.fortran_name in sdfg.arrays and not isinstance(sdfg.arrays[v.fortran_name], Scalar):
                array_inits.append(v)
        if not scalar_inits and not symbol_inits and not array_inits:
            return
        ctx.pending.extend(scalar_inits)
        ctx.flush_and_ensure(self, sdfg)  # emit scalar seeds into the entry state
        for v in array_inits:
            desc = sdfg.arrays[v.fortran_name]
            shape = tuple(int(d) for d in desc.shape)
            arr = initial_values(v)
            if arr.size != int(np.prod(shape)):
                continue
            # A writable transient, not a kwarg. Column-major, like ``_register_constants``.
            desc.transient = True
            arr = arr.reshape(shape, order="F")
            is_int = v.dtype.startswith(("int", "uint")) or v.dtype == "bool"
            acc = ctx.cur.add_write(v.fortran_name)
            for idx in np.ndindex(*shape):
                val = arr[idx]
                expr = str(round(val)) if is_int else initial_value_text(val)
                t = ctx.cur.add_tasklet(
                    f"init_{v.fortran_name}_{'_'.join(map(str, idx))}", {}, {"_o": None}, f"_o = {expr}"
                )
                ctx.cur.add_edge(t, "_o", acc, None, Memlet(f"{v.fortran_name}[{', '.join(map(str, idx))}]"))
        nxt = sdfg.add_state(f"s_{self.nid()}")
        edge = InterstateEdge(assignments=dict(symbol_inits)) if symbol_inits else InterstateEdge()
        sdfg.add_edge(ctx.cur, nxt, edge)
        ctx.cur = nxt

    def _seed_value_symbols(self, ctx: Ctx, sdfg: SDFG) -> None:
        """Assign each element value-symbol (``__sym_<arr>_<idx>``) from its element read on the first interstate edge
        out of an empty start state, ahead of every allocation that may use it.
        """
        self._value_symbol_provenance = {}
        seeds: dict[str, str | ast.AST] = {}
        for vs in self.value_symbols:
            sym, arr, idx = vs.symbol, vs.array, vs.index_expr
            if arr not in sdfg.arrays:
                continue  # array not on the SDFG surface (trimmed)
            if sym not in sdfg.symbols:
                sdfg.add_symbol(sym, dtypes.int64)
            # Fortran element read.  A multi-index element (``mat(i, j)`` -> ``idx = "i,j"``) is
            # split per dimension: ``mat[(i) - offset_mat_d0, (j) - offset_mat_d1]``.
            dims = ", ".join(f"({p.strip()}) - offset_{arr}_d{d}" for d, p in enumerate(idx.split(",")))
            seeds[sym] = f"{arr}[{dims}]"
            self._value_symbol_provenance[sym] = (arr, idx)
        # A constant-index element as an extent (``orbital(1 : ngk(1), :)`` -> ``__sym_ngk_1``) is named like the
        # position symbols an expression read seeds, but no expression may read it: seed every one an extent names.
        for v in self.arrays.values():
            for sym in v.shape_symbols:
                element = _position_symbol_element(sym, sdfg)
                if element is None or sym in seeds:
                    continue
                if sym not in sdfg.symbols:
                    sdfg.add_symbol(sym, dtypes.int64)
                subscript = ", ".join(f"{i} - offset_{element.array}_d{d}" for d, i in enumerate(element.indices))
                seeds[sym] = f"{element.array}[{subscript}]"
                self._value_symbol_provenance[sym] = (element.array, ",".join(map(str, element.indices)))
        if not seeds:
            return
        ctx.flush(self, sdfg)
        ctx.ensure(sdfg)
        # ``ctx.cur`` is the new start state.
        assert ctx.cur.is_empty(), (
            "value-symbol seeding must own the first interstate edge from an "
            "empty start state; found a non-empty start block"
        )
        dst = sdfg.add_state(f"value_symbol_seed_{self.nid()}")
        sdfg.add_edge(ctx.cur, dst, InterstateEdge(assignments=seeds))
        ctx.cur = dst

    def _offset_text(self, name: str) -> str:
        """What stands for the offset symbol ``name`` once the offsets are substituted: its constant, or the symbol its
        alias chain ends in.
        """
        while isinstance(value := self.offset_values.get(name), str):
            name = value
        return self.dace_name_map.get(name, name) if value is None else str(value)

    def _check_value_symbols_constant(self, sdfg: SDFG) -> None:
        """Guard element value-symbols against going stale.

        A symbol of an automatic-array extent is frozen at entry, as Fortran does. One that also indexes data (a section
        bound, ``orbital(1 : ngk(1), :)``) re-reads its element on the incoming edge of each such state. If it sizes
        storage too and its source is written, the two would disagree.

        :raises ValueError: a value-symbol indexes data, sizes storage, AND its backing array is written.
        """
        prov = self._value_symbol_provenance
        if not prov:
            return
        written = written_data(sdfg.states())
        # Value-symbols that appear in a memlet subset -- a live data-access index,
        # not a frozen extent.  (Extents ride descriptor shapes, checked nowhere here.)
        subset_syms: dict[str, list] = {}
        for state in sdfg.states():
            for e in state.edges():
                for sub in (e.data.subset, e.data.other_subset):
                    if isinstance(sub, Subset):
                        for s in sub.free_symbols:
                            subset_syms.setdefault(str(s), []).append(state)
        storage_syms = {
            str(s) for desc in sdfg.arrays.values() if not isinstance(desc, data.View) for s in desc.free_symbols
        }
        for sym, (arr, idx) in prov.items():
            if arr not in written or sym not in subset_syms:
                continue
            if sym not in storage_syms:
                lower = [self._offset_text(f"offset_{arr}_d{d}") for d in range(idx.count(",") + 1)]
                dims = ", ".join(f"({p.strip()}) - {lb}" for p, lb in zip(idx.split(","), lower, strict=True))
                for state in dict.fromkeys(subset_syms[sym]):
                    region = state.parent_graph
                    region.add_state_before(
                        state, assignments={sym: f"{arr}[{dims}]"}, is_start_block=region.start_block is state
                    )
                continue
            raise ValueError(
                f"array-element value '{arr}({idx})' (symbol '{sym}') is used as a "
                f"data-access index, but '{arr}' is written in the SDFG -- the "
                f"entry snapshot would capture a stale value.  A data-access index "
                f"into a mutable array must use the per-site '<arr>_at<n>' promotion, "
                f"not a shape value-symbol."
            )

    def _define_local_symbols_at_entry(self, sdfg: SDFG) -> None:
        """Assign 0 at entry to local symbols that are still free (assigned on some paths only, QE ``nij``), else the
        SDFG takes them as arguments the caller cannot know.
        """
        assigned = {k for e in sdfg.all_interstate_edges() for k in e.data.assignments}

        known = {v.fortran_name for v in self.variables}

        def fortran_local(name: str) -> bool:
            v = self.symbols.get(name)
            # A presence flag the bridge adds for ``x`` (``x_allocated``, ``x_present``) is the binding's to source.
            companion = any(name.endswith(suf) and name[: -len(suf)] in known for suf in ("_allocated", "_present"))
            return (
                not companion
                and v is not None
                and not v.intent
                and not v.module_origin_mod
                and "F" in (v.mangled_name or "").removeprefix("_Q")
            )

        # A symbol of no Fortran variable is the builder's own (a remap view's ``<view>_total_extent_d0``):
        # local when the kernel assigns it, an extent the binding sources otherwise.
        local = [
            name
            for name in sorted(map(str, sdfg.free_symbols))
            if fortran_local(name) or (name in assigned and name not in self.symbols)
        ]
        if local:
            # dace annotates ``add_state_before``'s anchor as an SDFGState; any control-flow block works.
            sdfg.add_state_before(
                cast("SDFGState", sdfg.start_block),
                "define_local_symbols",
                is_start_block=True,
                assignments=dict.fromkeys(local, "0"),
            )

    def _attach_frozen_signature(self, sdfg: SDFG) -> None:
        """Pin a ``FrozenSignature`` of ``sdfg.arglist()`` and free symbols on the SDFG. ``kind`` follows the SDFG
        descriptor: a scalar output is a length-1 ``Array`` there.
        """
        # Module-global provenance by Fortran name, merged by the binding generator with hand-written overrides.
        origin_by_name = {
            v.fortran_name: ModuleOrigin(v.module_origin_mod, v.module_origin_name)
            for v in self.variables
            if v.fortran_name and v.module_origin_mod and v.module_origin_name
        }
        module_symbol_origins: dict[str, ModuleOrigin] = {}

        args_list = []
        # SDFG name back to Fortran name.
        dace_to_user = {v: k for k, v in self.dace_name_map.items()}
        # ``needed`` lists symbols used at some site, unlike ``free_symbols`` with its unused-transient shapes.
        # Unregistered access nodes are diagnosed first, else collecting it raises ``KeyError``.
        diagnose_unresolved_access_nodes(sdfg)
        needed_syms = collect_needed_symbols(sdfg)
        diagnose_unresolved_free_symbols(sdfg, needed_syms)
        # Placeholders keep ``arglist()`` from raising on unused free symbols. Removed below.
        leaked_syms = [
            k
            for k in sdfg.free_symbols
            if k not in sdfg.symbols and k not in sdfg.arrays and not k.startswith("__dace") and k not in needed_syms
        ]
        for k in leaked_syms:
            sdfg.add_symbol(k, dtypes.int64)
        try:
            arglist_items = list(sdfg.arglist().items())
        finally:
            for k in leaked_syms:
                if k in sdfg.symbols:
                    sdfg.remove_symbol(k)
        free_at_call = {str(s) for s in sdfg.free_symbols}
        for sdfg_name_, desc in arglist_items:
            if sdfg_name_ in leaked_syms:
                continue  # leaked-but-unused; not a real argument
            # The builder knows a name that the bridge renamed only by its new name.
            user_key = sdfg_name_ if python_keyword_of(sdfg_name_) else dace_to_user.get(sdfg_name_, sdfg_name_)
            v = self.arrays.get(user_key) or self.symbols.get(user_key) or self.scalars.get(user_key)
            if sdfg_name_ in ("dace_user_comm", "dace_user_comm_size"):
                # Process-grid symbols are sourced by the bindings' init path from the communicator.
                continue
            if isinstance(desc.dtype, dtypes.opaque) and desc.dtype.ctype == "MPI_Comm":
                # A communicator ``emit_mpi`` retyped to ``opaque(MPI_Comm)``: the binding applies ``MPI_Comm_f2c``.
                kind = FrozenArgKind.MPI_COMM
            elif user_key in self.symbols:
                kind = FrozenArgKind.SYMBOL
            elif isinstance(desc, Scalar):
                kind = FrozenArgKind.SCALAR
            elif isinstance(desc, Array):
                kind = FrozenArgKind.ARRAY
            else:
                kind = FrozenArgKind.SCALAR
            dtype_str = dtype_string(desc)
            shape = tuple(str(s) for s in desc.shape)
            if v is not None and v.global_alloc_inside:  # the binding sizes the array before the kernel runs
                own = {f"{sdfg_name_}_d{dim}" for dim in range(len(shape))}
                shape = tuple(extent_at_call(sdfg, s, free_at_call) if s in own else s for s in shape)
            # A non-transient on ``Default`` is the caller's host memory: record that.
            storage_obj = desc.storage
            storage_str = HOST_STORAGE if storage_obj == dtypes.StorageType.Default else storage_obj.name
            origin = origin_by_name.get(user_key) or (origin_by_name.get(v.fortran_name) if v is not None else None)
            if origin is not None:
                module_symbol_origins[sdfg_name_] = origin
            record = v if v is not None else SyntheticVar(fortran_name=user_key)
            args_list.append(
                FrozenArg(
                    fortran_name=python_keyword_of(record.fortran_name) or record.fortran_name,
                    sdfg_name=sdfg_name_,
                    kind=kind,
                    dtype=dtype_str,
                    rank=len(shape) if kind is FrozenArgKind.ARRAY else 0,
                    shape=shape,
                    intent=record.intent,
                    is_written=bool(record.is_written),
                    storage=storage_str,
                    aos_origin_mod=record.aos_origin_mod,
                    aos_origin_struct=record.aos_origin_struct,
                    aos_member_path=record.aos_member_path,
                    aos_outer_rank=int(record.aos_outer_rank),
                    global_alloc_inside=bool(record.global_alloc_inside),
                    member_alloc_inside=bool(record.member_alloc_inside),
                    aos_struct_static=bool(record.aos_struct_static),
                    aos_struct_pointer=bool(record.aos_struct_pointer),
                    aos_member_pointer=bool(record.aos_member_pointer),
                    unbindable_reason=record.unbindable_reason,
                    alloc_lower_bounds=tuple(record.alloc_lower_bounds),
                    module_origin_allocatable=bool(record.module_origin_allocatable),
                    module_origin_pointer=bool(record.module_origin_pointer),
                )
            )
        # Module scalars lifted to symbols have no SDFG argument, so the loop above missed them.
        free_syms = tuple(sorted(free_at_call.difference(leaked_syms)))
        # A scalar member of a scalar module record used only as a bound or extent (QE ``v(dffts%nnr)``) is
        # read off the host record.
        record_members = {
            v.fortran_name: v
            for v in self.variables
            if v.aos_origin_mod and v.aos_origin_struct and v.aos_member_path and v.aos_outer_rank == 0 and v.rank == 0
        }
        module_symbol_members: dict[str, str] = {}
        for s in free_syms:
            if s not in module_symbol_origins and s in origin_by_name:
                module_symbol_origins[s] = origin_by_name[s]
            elif s not in module_symbol_origins and s in record_members:
                v = record_members[s]
                module_symbol_origins[s] = ModuleOrigin(v.aos_origin_mod, v.aos_origin_struct)
                module_symbol_members[s] = v.aos_member_path
        # Globals baked or seeded from an initialiser are neither arguments nor free symbols. The binding may still
        # override them with the host value.
        name_map = self.dace_name_map
        for name, origin in origin_by_name.items():
            module_symbol_origins.setdefault(name_map.get(name) or name, origin)
        argument_names = {a.fortran_name for a in args_list}
        module_symbol_members.update(self._symbol_member_paths)
        fs = FrozenSignature(
            entry=sdfg.name,
            mangled=next((v.mangled_name for v in self.arrays.values() if v.mangled_name), sdfg.name),
            args=tuple(args_list),
            free_symbols=free_syms,
            module_symbol_origins=module_symbol_origins,
            module_symbol_members=module_symbol_members,
            symbol_outputs=self._symbol_dummy_outputs,
            unbindable_locals=(
                *self.module.get_caller_deallocations(),
                *(
                    v.unbindable_reason
                    for v in self.variables
                    if v.unbindable_reason
                    and (python_keyword_of(v.fortran_name) or v.fortran_name) not in argument_names
                ),
                *self._unreturned_writes,
            ),
            host_record_arrays=tuple(ModuleOrigin(*pair) for pair in self.module.get_host_record_arrays()),
        )
        attach_to_sdfg(sdfg, fs)

    def nid(self) -> int:
        """Unique integer across all ``Ctx``, for loop variable names."""
        i = self._id_counter
        self._id_counter += 1
        return i

    _EMIT_DISPATCH: dict[str, Callable[[SDFGBuilder, Ctx, NodeLike, ControlFlowRegion], None]] = {
        "assign": emit_assign,
        "loop": emit_loop,
        "while": emit_while,
        "conditional": emit_cond,
        "guard": emit_guard,
        "lbound_guard": emit_lbound_guard,
        "reduce": emit_reduce,
        "copy": emit_copy,
        "memset": emit_memset,
        "libcall": emit_libcall,
        "mpicall": emit_mpi,
        "iocall": emit_io,
        "fftcall": emit_fft,
        "blascall": emit_blas,
        "lapackcall": emit_lapack,
        "fft_interpolate": emit_fft_interpolate,
        "unsupported_libcall": emit_unsupported_libcall,
        "call": emit_call,
        "break": emit_break,
        "return": emit_return,
        "declare_transient": emit_declare_transient,
        "symbol_init": emit_symbol_init,
    }

    def emit_nodes(self, ctx: Ctx, nodes: Sequence[NodeLike], region: ControlFlowRegion) -> None:
        """Recursive dispatcher  --  maps each ASTNode.kind to its emitter."""
        for n in nodes:
            fn = self._EMIT_DISPATCH.get(n.kind)
            if fn is not None:
                fn(self, ctx, n, region)
            # ``call``: only a callee registered via ``dace_fortran.external`` is accepted.

    # Scalar-assign is called from Ctx.flush; keep it as a method on the
    # builder for that caller's convenience.
    def emit_scalar_assign(self, state: SDFGState, target: str, value: str) -> None:
        """Emit ``target = value`` as a scalar assignment in ``state``
        (method form so ``Ctx.flush`` can call it on the builder)."""
        emit_scalar_assign(self, state, target, value)
