# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Whole-SDFG optimization recipes for Fortran frontend output.

``optimize`` is the end-to-end parallelization pipeline (see the body of
:func:`optimize` for the exact order):

    specialize -> len1-to-scalar -> short-loop-unroll -> constant-tables -> unique-loop-iterators -> scalar-fission
      -> simplify -> state-fusion-extended -> demote-non-structural-symbols -> scalar-fission
      -> order-free-reductions -> loop2map -> parallelize-under-constraint -> state-fusion-extended
      -> move-if-into-map -> inline-sdfg -> propagate-memlets -> mapfusion -> prune-connectors
      -> inline-sdfg -> map-collapse -> mapfusion -> bind-omp-thread-count -> make-transients-persistent

``scalar_fission`` runs unconditionally, BEFORE simplify (it splits scalar-carried loop bodies so
the loop can map downstream): LoopToMap needs it in general, not just CloudSC. ``specialize``
runs FIRST and bakes the known compile-time constants (CloudSC: nclv, ncldqi, ...), so the
short-loop unroll sees literal trip counts and the shape and branch folding downstream have
literals to work on. ``len1_to_scalar`` runs with ``preserve_abi``, so the rest of the pipeline
sees a plain scalar instead of a one-element buffer while the SDFG signature keeps its array form. The builder already runs it on frontend output; repeating it here
covers an SDFG that reached ``optimize`` some other way, and the pass is idempotent.
``mapfusion`` is ``FullMapFusion`` (vertical +
horizontal fusion run together to a fixed point), applied a second time after ``map-collapse``
since a freshly-collapsed nest can expose fusions the first pass missed. ``bind-omp-thread-count``
defines the team-size symbol of thread-strided persistent maps at SDFG entry, when the SDFG uses it.
"""

import ast
import copy
from collections.abc import Collection, Iterator, Mapping
from typing import Any, NamedTuple, Union, cast

import numpy as np
from dace import SDFG, Memlet, data, dtypes, subsets, symbolic
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, LoopRegion, SDFGState
from dace.sdfg.utils import specialize_scalars, specialize_symbols
from dace.transformation.dataflow.map_collapse import MapCollapse
from dace.transformation.dataflow.prune_connectors import PruneConnectors
from dace.transformation.dataflow.wcr_conversion import AugAssignToWCR
from dace.transformation.interstate.loop_to_map import LoopRefusal, LoopToMap
from dace.transformation.interstate.move_if_into_map import MoveIfIntoMap
from dace.transformation.interstate.sdfg_nesting import InlineSDFG
from dace.transformation.interstate.state_fusion_with_happens_before import StateFusionExtended
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.canonicalize.annotate_loop_kinds import refusal_reason
from dace.transformation.passes.constant_tables import read_constant_tables
from dace.transformation.passes.full_map_fusion import FullMapFusion
from dace.transformation.passes.length_one_array_scalar_conversion import ConvertLengthOneArraysToScalars
from dace.transformation.passes.parallelization.contracts.versioning import VersionUnderConstraintPremises
from dace.transformation.passes.scalar_fission import ScalarFission
from dace.transformation.passes.unique_loop_iterators import UniqueLoopIterators

from dace_fortran.array_placement import check_array_placement
from dace_fortran.demote_symbols import DemoteNonStructuralSymbols, enclosing_loops, promote_scalars
from dace_fortran.loop_unroll import ShortLoopUnroll
from dace_fortran.omp_threads import BindOmpThreadCount
from dace_fortran.persistent_transients import MakeTransientsPersistent

#: Labels of the states ``ConvertLengthOneArraysToScalars`` adds to copy staged signature arrays in and out.
STAGING_STATE_PREFIXES = ("stage_copyin", "stage_copyout")


def convert_length_one_arrays_preserving_abi(sdfg: SDFG) -> None:
    """Scalarize length-one arrays, preserving inputs on conditional-output paths.

    DaCe stages a written-only signature array through an uninitialized scalar and an unconditional copy-out. If the
    only write is conditional, the not-taken path therefore overwrites the caller with that scalar's initial value.
    A copy-in for every staged output is valid for unconditional writes too, and keeps the original argument on paths
    that do not write it.
    """
    ConvertLengthOneArraysToScalars(recursive=True, preserve_abi=True).apply_pass(sdfg, {})
    # DaCe uniquifies staging labels across repeated staging batches (``stage_copyout_0``) and a nested
    # SDFG may arrive already staged, so match by prefix in every graph, not by exact label at the top.
    copyin_prefix, copyout_prefix = STAGING_STATE_PREFIXES
    for graph in list(sdfg.all_sdfgs_recursive()):
        copyins = [s for s in graph.nodes() if isinstance(s, SDFGState) and s.label.startswith(copyin_prefix)]
        copyin = copyins[0] if copyins else None
        staged_in = {
            (e.src.data, e.dst.data)
            for state in copyins
            for e in state.edges()
            if isinstance(e.src, nodes.AccessNode) and isinstance(e.dst, nodes.AccessNode)
        }
        copyouts = [s for s in graph.nodes() if isinstance(s, SDFGState) and s.label.startswith(copyout_prefix)]
        for copyout in copyouts:
            for edge in list(copyout.edges()):
                if edge.data is None or edge.data.is_empty():
                    continue
                if not (isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode)):
                    continue
                src_desc = graph.arrays.get(edge.src.data)
                dst_desc = graph.arrays.get(edge.dst.data)
                if not (
                    isinstance(src_desc, data.Scalar)
                    and isinstance(dst_desc, data.Array)
                    and tuple(dst_desc.shape) == (1,)
                ):
                    continue
                array_name, scalar_name = edge.dst.data, edge.src.data
                if (array_name, scalar_name) in staged_in:
                    continue
                if copyin is None:
                    # dace annotates ``add_state_before``'s anchor as an SDFGState; any control-flow block works.
                    copyin = graph.add_state_before(
                        cast("SDFGState", graph.start_block), "stage_copyin", is_start_block=True
                    )
                copyin.add_nedge(
                    copyin.add_read(array_name), copyin.add_write(scalar_name), Memlet(data=array_name, subset="0")
                )
                staged_in.add((array_name, scalar_name))


Const = Union[float, int, str]


def declare_small_dimensions(sdfg: SDFG, dims: Mapping[str, Collection[int]]) -> set[str]:
    """Declare ``SMALL`` the extent symbol ``<array>_d<k>`` of each named array dimension (0-based ``k``).

    An assumed-shape argument carries its own extents, so nothing in the SDFG ties ICON's block dimension
    (``p_prog_w(nproma, nlevp1, nblks_c)``) to the block count: the caller names it. DaCe's GPU offload then keeps a map
    whose parameter indexes such a dimension on the host, around kernels over the columns and levels.

    :param sdfg: the SDFG built from Fortran, in place.
    :param dims: array name to the 0-based dimensions that index blocks.
    :return: the symbols declared ``SMALL``.
    :raise KeyError: if an array or its extent symbol is not in ``sdfg``.
    """
    declared = set()
    for array, positions in dims.items():
        shape = sdfg.arrays[array].shape
        for position in positions:
            name = str(shape[position])
            sdfg.set_symbol_scale(name, symbolic.Scale.SMALL)
            declared.add(name)
    return declared


def accepted_call_args(sdfg: SDFG) -> set[str]:
    """Names ``sdfg`` can be called with: its arglist plus its free symbols."""
    return set(sdfg.arglist()) | {str(s) for s in sdfg.free_symbols}


def abi_proxy_transients(sdfg: SDFG) -> set[str]:
    """Transients that exist only as the copy-in/copy-out shadow of a NON-transient.

    ``ConvertLengthOneArraysToScalars(preserve_abi=True)`` keeps the signature array and stages it
    through a fresh transient scalar, so that scalar's value leaves the SDFG through the copy-out --
    it is an ABI proxy, externally visible, and must be treated like the non-transient it stands for.
    Derived from the staging edges themselves rather than the ``scal_`` name the pass happens to mint,
    and keyed on that pass's OWN state-label constant so a rename there cannot silently unhook this.
    """
    proxies: set[str] = set()
    for state in sdfg.states():
        if not state.label.startswith(STAGING_STATE_PREFIXES):
            continue
        for edge in state.edges():
            if not (isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode)):
                continue
            src, dst = sdfg.arrays[edge.src.data], sdfg.arrays[edge.dst.data]
            if src.transient != dst.transient:
                proxies.add(edge.src.data if src.transient else edge.dst.data)
    return proxies


def fission_scalars(sdfg: SDFG) -> dict[str, set[str]]:
    """Run ``ScalarFission`` on ``sdfg``, leaving ABI-proxy transients whole.

    Fissioning a proxy splits its value over several shadows while the copy-out still reads exactly
    one of them, so a kernel write landing in another shadow is silently lost to the caller. The
    proxies are hidden behind the pass's OWN non-transient gate for the duration of the run --
    genuine internal transients (``difcoef`` and friends) still fission.

    ``ScalarFission`` depends on the ``ScalarWriteShadowScopes`` analysis; a bare ``apply_pass`` gets
    an empty ``pipeline_results`` and KeyErrors, so a ``Pipeline`` resolves ``depends_on()`` first.
    """
    proxies = abi_proxy_transients(sdfg)
    for name in proxies:
        sdfg.arrays[name].transient = False
    try:
        return (Pipeline([ScalarFission()]).apply_pass(sdfg, {}) or {}).get("ScalarFission") or {}
    finally:
        for name in proxies:
            sdfg.arrays[name].transient = True


#: Updates whose parallel combination gives the same bits in any order, so forming them keeps ``optimize`` bit-exact;
#: a floating-point sum would round differently.
ORDER_FREE_UPDATES = frozenset({"max", "min", "or", "and"})
#: Updates exact in any order on integers only (a counter such as ICON's ``clip_count = clip_count + 1``).
ORDER_FREE_INTEGER_UPDATES = frozenset({"+", "|", "&", "^"})


def _is_integer(sdfg: SDFG, name: str) -> bool:
    """Whether container ``name`` holds integers (Fortran ``LOGICAL`` included, stored as an integer)."""
    return np.issubdtype(sdfg.arrays[name].dtype.type, np.integer)


#: The reduction a boolean constant store is equivalent to: ``x = True`` is ``x = x or True``.
_IDEMPOTENT_STORE_WCR = {"or": "lambda a, b: a or b", "and": "lambda a, b: a and b"}


class OrderFreeUpdate(NamedTuple):
    """A tasklet ``out = out <operator> e`` (or a constant store equivalent to one); ``read`` is its read of ``out``."""

    state: SDFGState
    tasklet: nodes.Tasklet
    out: MultiConnectorEdge[Memlet]
    operator: str
    read: MultiConnectorEdge[Memlet] | None


def carrying_loop_of(state: SDFGState, written: set[str]) -> LoopRegion | None:
    """The outermost iterated loop around ``state`` whose iterator is not among ``written``."""
    candidates = [loop for loop in enclosing_loops(state) if loop.loop_variable and loop.loop_variable not in written]
    return candidates[-1] if candidates else None


def written_symbols(state: SDFGState, out: MultiConnectorEdge[Memlet]) -> set[str]:
    written = out.data.get_dst_subset(out, state)
    return {str(s) for s in written.free_symbols} if isinstance(written, subsets.Subset) else set()


def _idempotent_store(sdfg: SDFG, state: SDFGState, tasklet: nodes.Tasklet, out: MultiConnectorEdge[Memlet]) -> str:
    """The operator a boolean constant store, ``out = True`` or ``out = False``, amounts to when an enclosing loop
    writes the same element from every iteration; empty otherwise."""
    code = tasklet.code.code
    statement = code[0] if isinstance(code, list) and len(code) == 1 else None
    if not isinstance(statement, ast.Assign) or not isinstance(statement.value, ast.Constant):
        return ""
    value = statement.value.value
    name = out.dst.data
    if not isinstance(value, bool) or not (sdfg.arrays[name].dtype == dtypes.bool_ or _is_integer(sdfg, name)):
        return ""
    if carrying_loop_of(state, written_symbols(state, out)) is None:
        return ""
    return "or" if value else "and"


def order_free_updates(sdfg: SDFG) -> Iterator[OrderFreeUpdate]:
    """Every update of ``sdfg`` that :data:`ORDER_FREE_UPDATES` covers, judged alone."""
    for state in sdfg.states():
        for tasklet in [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]:
            if tasklet.language is not dtypes.Language.Python or state.entry_node(tasklet) is not None:
                continue
            outs = state.out_edges(tasklet)
            if len(outs) != 1 or not isinstance(outs[0].dst, nodes.AccessNode) or outs[0].data.wcr:
                continue
            out = outs[0]
            if state.in_degree(tasklet) == 0:
                operator = _idempotent_store(sdfg, state, tasklet, out)
                if operator:
                    yield OrderFreeUpdate(state, tasklet, out, operator, None)
                continue
            update = AugAssignToWCR.python_update(tasklet, state.in_edges(tasklet), out)
            if update is None or not (
                update[0] in ORDER_FREE_UPDATES
                or (update[0] in ORDER_FREE_INTEGER_UPDATES and _is_integer(sdfg, out.dst.data))
            ):
                continue
            if isinstance(update[1].src, nodes.AccessNode) and update[1].src.data == out.dst.data:
                yield OrderFreeUpdate(state, tasklet, out, update[0], update[1])


def plainly_written(loop: LoopRegion, name: str, updaters: set[nodes.Tasklet]) -> bool:
    """Whether a write other than an update of ``updaters`` reaches container ``name`` in ``loop``."""
    return any(
        node.data == name and any(edge.src not in updaters for edge in state.in_edges(node))
        for state in loop.states()
        for node in state.data_nodes()
    )


def carrying_loop(update: OrderFreeUpdate, updaters: set[nodes.Tasklet]) -> LoopRegion | None:
    """The outermost loop around ``update`` that combines its partial values: its iterator does not select the element,
    and no loop up to it holds a plain write, which restarts the value in every iteration of that loop."""
    name, written = update.out.dst.data, written_symbols(update.state, update.out)
    carrying = None
    for loop in enclosing_loops(update.state):
        if plainly_written(loop, name, updaters):
            break
        if loop.loop_variable and loop.loop_variable not in written:
            carrying = loop
    return carrying


def used_besides(loop: LoopRegion, name: str, updates: list[OrderFreeUpdate]) -> bool:
    """Whether anything but ``updates`` touches container ``name`` in ``loop``, control flow included."""
    if name in loop.used_symbols(all_symbols=True):
        return True
    writers = {update.tasklet for update in updates}
    reads = {(update.tasklet, update.read.dst_conn) for update in updates if update.read is not None}
    for state in loop.states():
        for node in state.data_nodes():
            if node.data == name and (
                any(edge.src not in writers for edge in state.in_edges(node))
                or any((edge.dst, edge.dst_conn) not in reads for edge in state.out_edges(node))
            ):
                return True
    return False


def racing_updates(sdfg: SDFG) -> set[nodes.Tasklet]:
    """The updates a reduction would race on, so they stay plain writes.

    A reduction holds only if the loop combines one operator and nothing observes the partial value: LoopToMap takes
    a read of a WCR-written element, and opposite operators on it, as private to the iteration.
    """
    updates = list(order_free_updates(sdfg))
    updaters: dict[str, set[nodes.Tasklet]] = {}
    for update in updates:
        updaters.setdefault(update.out.dst.data, set()).add(update.tasklet)
    groups: dict[tuple[LoopRegion, str], list[OrderFreeUpdate]] = {}
    for update in updates:
        name = update.out.dst.data
        loop = carrying_loop(update, updaters[name])
        if loop is not None:
            groups.setdefault((loop, name), []).append(update)
    return {
        update.tasklet
        for (loop, name), group in groups.items()
        if len({update.operator for update in group}) > 1 or used_besides(loop, name, group)
        for update in group
    }


def order_free_reductions(sdfg: SDFG) -> int:
    """Turn every update ``LoopToMap`` would see as a loop-carried write into the reduction it is.

    * ``x = max(x, e)`` / ``min`` / ``x = x or e`` / ``and`` becomes a WCR write (``AugAssignToWCR``);
    * a boolean constant store to an element no enclosing loop's iterator selects (Fortran's
      ``levmask(jb, jk) = .TRUE.`` inside the ``jc`` loop) becomes the OR / AND reduction it is equivalent to.

    Only :data:`ORDER_FREE_UPDATES`, and :data:`ORDER_FREE_INTEGER_UPDATES` on integers, are formed, so the parallel
    result is bit-identical; an update in :func:`racing_updates` stays a plain write. Returns the updates
    rewritten.
    """
    rewritten = 0
    xform = AugAssignToWCR()
    for sd in sdfg.all_sdfgs_recursive():
        racing = racing_updates(sd)
        changed = True
        while changed:
            changed = False
            for update in order_free_updates(sd):
                state, tasklet, out = update.state, update.tasklet, update.out
                if tasklet in racing:
                    continue
                if update.read is None:
                    out.data.wcr = _IDEMPOTENT_STORE_WCR[update.operator]
                    rewritten += 1
                    continue
                xform.setup_match(
                    sd,
                    sd.cfg_id,
                    sd.node_id(state) if state.parent_graph is sd else -1,
                    # Bound by node OBJECT, not by node id: ``PatternNode`` resolves a non-int value as-is.
                    cast(
                        dict[Any, int],
                        {
                            AugAssignToWCR.input: update.read.src,
                            AugAssignToWCR.tasklet: tasklet,
                            AugAssignToWCR.output: out.dst,
                        },
                    ),
                    0,
                    override=True,
                )
                if not xform.can_be_applied(state, 0, sd):
                    continue
                xform.apply(state, sd)
                rewritten += 1
                changed = True  # the apply may fission ``state``: sweep again
                break
    return rewritten


def loops_to_maps(sdfg: SDFG) -> int:
    """Apply ``LoopToMap`` until no loop accepts it, asking each loop once per round, outer loops first.

    ``apply_transformations_repeated`` asks every refused loop again after each application. With dace-extended 1.2.0 one
    refusal of CloudSC's block loop takes over a minute, and the pipeline test did not finish in 74 minutes.

    shortcut: drop for ``apply_transformations_repeated`` once dace-extended 1.2.1 makes a refusal cheap.

    :return: the number of loops that became maps.
    """
    lifted, changed = 0, True
    while changed:
        changed = False
        loops = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
        present = set(loops)
        for loop in loops:
            # Lifting an outer loop can replace the loops inside it: the next round asks the new ones
            if loop not in present or not LoopToMap.can_be_applied_to(loop.sdfg, loop=cast(Any, loop)):
                continue
            with symbolic.serialization_symbol_dtypes(dict(loop.sdfg.symbols), inherit=True):
                LoopToMap.apply_to(loop.sdfg, loop=cast(Any, loop), verify=False, annotate=False, save=False)
            present = {r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)}
            lifted, changed = lifted + 1, True
    return lifted


def verify_numerics(reference: SDFG, optimized: SDFG, inputs: dict[str, Any]) -> None:
    """Run both SDFGs on the same inputs and require BIT-IDENTICAL results.

    The pipeline reorders statements and forms maps but never reassociates arithmetic, so anything
    short of bit-identical is a bug, not rounding -- same bar the e2e lanes hold (``max_diff == 0``).

    Every argument is compared, not just a declared output set: these kernels write through their
    arguments, so an in-place output is indistinguishable from an input by signature alone.

    :param reference: the pre-optimization SDFG.
    :param optimized: the post-optimization SDFG.
    :param inputs: concrete call arguments; each SDFG gets its own copy, since they mutate in place.
                   Names either SDFG does not accept are dropped from its call: specializing bakes
                   constants out of the signature, so the two signatures need not agree.
    :raises AssertionError: if any argument differs after the two runs.
    """
    # The two SDFGs share a name, and the build folder is keyed on it -- compiling both would put
    # them in one directory and the second would clobber the first.
    reference = copy.deepcopy(reference)
    cast(Any, reference).name = f"{reference.name}_preopt"  # dace declares SDFG.name as a Property

    def fresh() -> dict[str, Any]:
        return {
            k: (v.copy(order="F" if v.flags.f_contiguous else "C") if isinstance(v, np.ndarray) else v)
            for k, v in inputs.items()
        }

    ref_accepts, opt_accepts = accepted_call_args(reference), accepted_call_args(optimized)
    ref_args, opt_args = fresh(), fresh()
    reference(**{k: v for k, v in ref_args.items() if k in ref_accepts})
    optimized(**{k: v for k, v in opt_args.items() if k in opt_accepts})

    mismatched = []
    # Only names BOTH sides were handed are evidence: one the optimized SDFG never received is
    # untouched by construction and would read as a spurious mismatch.
    for name in sorted(ref_accepts & opt_accepts):
        ref_val = ref_args.get(name)
        if not isinstance(ref_val, np.ndarray):
            continue
        opt_val = opt_args[name]
        if np.array_equal(ref_val, opt_val, equal_nan=np.issubdtype(ref_val.dtype, np.inexact)):
            continue
        if np.issubdtype(ref_val.dtype, np.number):
            delta = np.nanmax(np.abs(ref_val.astype(np.float64) - opt_val.astype(np.float64)))
            mismatched.append(f"{name}: max|d|={delta:.6e}")
        else:
            mismatched.append(f"{name}: differs")
    if mismatched:
        raise AssertionError("optimize() changed the numerics (must be bit-exact):\n  " + "\n  ".join(mismatched))


def optimize(
    sdfg: SDFG,
    *,
    symbols: dict[str, Const] | None = None,
    scalars: dict[str, Const] | None = None,
    fixed_symbols: Collection[str] = (),
    unroll_limit: int = 8,
    validate: bool = True,
    verify_inputs: dict[str, Any] | None = None,
) -> SDFG:
    """Run the parallelization pipeline in place and return ``sdfg``.

    :param sdfg: the SDFG to optimize (mutated in place).
    :param symbols: free symbols to bake to constants (batched, one recursive walk).
    :param scalars: scalar data containers to bake to constants (batched).
    :param fixed_symbols: free symbols with one value for every call of the compiled SDFG, so transients sized by
                          them may be allocated once in ``__dace_init``. Any other free symbol keeps a per-call size.
    :param unroll_limit: fully unroll constant-trip loops at or below this many iterations.
    :param validate: validate the SDFG after each structural stage. STRUCTURAL only -- it says
                     nothing about whether the transformations preserved values.
    :param verify_inputs: call arguments to check numerics with once the pipeline is done. The
                          pre-optimization SDFG is snapshotted and both are run on these inputs,
                          requiring bit-identical results (:func:`verify_numerics`). Costs a
                          deepcopy plus a second compile and run, so it is opt-in. Arguments must
                          be supplied by the caller rather than generated here: these kernels index
                          through connectivity arrays, so random integers read out of bounds.
    """
    reference = copy.deepcopy(sdfg) if verify_inputs is not None else None

    if symbols:
        specialize_symbols(sdfg, symbols)
    if scalars:
        specialize_scalars(sdfg, scalars)

    convert_length_one_arrays_preserving_abi(sdfg)

    ShortLoopUnroll(unroll_limit).apply_pass(sdfg, {})
    # An unrolled copy reads its element of a PARAMETER table (graupel: iqx = qx_ind(ix)). As a number, simplify writes
    # it into the subsets, and LoopToMap matches the reads of sink(iqx) with its stores instead of trying proofs.
    read_constant_tables(sdfg)
    # Keeps Fortran counted-DO exit values where read after the loop;
    # shared iterator names otherwise make LoopToMap refuse merged siblings.
    UniqueLoopIterators().apply_pass(sdfg, {})
    fission_scalars(sdfg)

    undefined = promote_scalars(sdfg)
    sdfg.simplify(validate=validate)
    sdfg.apply_transformations_repeated(StateFusionExtended, validate=validate)

    # After the last simplify, whose scalar-to-symbol promotion would undo it: a counter or guard that bounds no loop
    # and indexes no array becomes a scalar again, so the update below can turn into a reduction.
    DemoteNonStructuralSymbols(undefined).apply_pass(sdfg, {})
    # A demoted symbol is one name for every loop that assigned it; split it per write scope again, as the symbol
    # was private to each iteration, or LoopToMap sees one container shared by all those loops.
    fission_scalars(sdfg)
    order_free_reductions(sdfg)
    loops_to_maps(sdfg)
    if validate:
        sdfg.validate()
    # A loop LoopToMap refused only for a branch on a loop-invariant condition (CloudSC: IF (LAERICESED .AND.
    # JM == NCLDQI) around the jl loop) becomes two versions: a map when the condition is false, the loop otherwise.
    VersionUnderConstraintPremises().apply_pass(sdfg, {})
    sdfg.apply_transformations_repeated(StateFusionExtended, validate=validate)
    # LoopToMap nests every loop body; pushing guards into the inner maps and inlining the bodies leaves map nests
    # that MapCollapse below turns into one multi-dimensional map (VT: nproma x nlev kernels).
    sdfg.apply_transformations_repeated(MoveIfIntoMap, validate=validate)
    sdfg.apply_transformations_repeated(InlineSDFG, validate=validate)
    # Inlining leaves the map memlets covering whole arrays; fusion needs them narrowed to what each map touches.
    propagate_memlets_sdfg(sdfg)
    # FullMapFusion: MapFusionVertical + MapFusionHorizontal run together to a fixed point, not just
    # vertical -- horizontal fuses maps that only share an input, no producer/consumer edge.
    FullMapFusion(validate=validate).apply_pass(sdfg, {})
    # A fused producer leaves its consumer's input connector unused, which blocks inlining the body for MapCollapse.
    sdfg.apply_transformations_repeated(PruneConnectors, validate=validate)
    sdfg.apply_transformations_repeated(InlineSDFG, validate=validate)
    sdfg.apply_transformations_repeated(MapCollapse, validate=validate)
    # A freshly-collapsed nest can expose a fusion the pass above missed.
    FullMapFusion(validate=validate).apply_pass(sdfg, {})

    # In this order: the bound thread count is assigned in the body, which ``__dace_init`` cannot read.
    BindOmpThreadCount().apply_pass(sdfg, {})
    MakeTransientsPersistent(fixed_symbols).apply_pass(sdfg, {})

    if validate:
        sdfg.validate()
    # Fusion and unrolling change where arrays are allocated, so what ``build`` checked is checked again.
    check_array_placement(sdfg)
    if verify_inputs is not None and reference is not None:
        verify_numerics(reference, sdfg, verify_inputs)
    return sdfg


def num_maps(sdfg: SDFG) -> int:
    """Map entries on the parallel path of ``sdfg``, nested SDFGs included -- the parallelization yardstick.  The maps
    in a fallback version (:func:`is_fallback`) are copies of maps in its parallel version."""
    return sum(1 for n, g in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) and not in_fallback(g))


def num_loops(sdfg: SDFG) -> int:
    """Loops anywhere in ``sdfg``, nested SDFGs included -- what the pipeline left sequential."""
    return sum(1 for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion))


def is_fallback(loop: LoopRegion) -> bool:
    """Whether ``loop`` is the in-order version of a loop run-time versioning parallelized: the sole block of the
    else arm of a conditional whose other arms run it without a loop at their top (a map)."""
    region = loop.parent_graph
    conditional = region.parent_graph if region is not None else None
    if not isinstance(conditional, ConditionalBlock) or len(region.nodes()) != 1:
        return False
    arms = conditional.branches
    if not any(condition is None and arm is region for condition, arm in arms) or len(arms) < 2:
        return False
    return all(not any(isinstance(b, LoopRegion) for b in arm.nodes()) for _, arm in arms if arm is not region)


def in_fallback(block: ControlFlowBlock) -> bool:
    """Whether ``block`` is or lies in a fallback version, also one around the SDFG it is nested in."""
    outer: ControlFlowBlock | None = block
    while outer is not None:
        if isinstance(outer, LoopRegion) and is_fallback(outer):
            return True
        outer = outer.parent if isinstance(outer, SDFG) else outer.parent_graph
    return False


def loops_in_order(sdfg: SDFG) -> list[LoopRegion]:
    """The loops ``sdfg`` runs in order on its parallel path: every loop, but for the fallback versions (and the loops
    inside them) whose parallel version runs whenever its check holds."""
    regions = sdfg.all_control_flow_regions(recursive=True)
    return [region for region in regions if isinstance(region, LoopRegion) and not in_fallback(region)]


def sequential_loops(sdfg: SDFG) -> int:
    """The number of :func:`loops_in_order`."""
    return len(loops_in_order(sdfg))


def describe_loop(loop: LoopRegion) -> str:
    """``loop`` with its condition and why ``LoopToMap`` refuses it, on one line."""
    refusal = refusal_reason(loop)
    why = refusal.message if isinstance(refusal, LoopRefusal) else refusal or "LoopToMap accepts it now"
    return f"{loop.sdfg.name}/{loop.label} (while {loop.loop_condition.as_string}): {why}"


def parallelization_rate(sdfg: SDFG, loops_before: int, sequential: int = 0) -> float:
    """The share of the loops that can run in parallel which do, in [0, 1].

    :param sdfg: the optimized SDFG.
    :param loops_before: :func:`num_loops` of the SDFG before the pipeline.
    :param sequential: loops that must stay sequential, such as one carrying a flux from level to level.
    """
    parallelizable = loops_before - sequential
    return 1.0 if parallelizable <= 0 else (loops_before - sequential_loops(sdfg)) / parallelizable


def assert_parallelized(sdfg: SDFG, *, loops_before: int, max_maps: int, sequential: int = 0) -> None:
    """Fail unless every parallelizable loop became a map and at most ``max_maps`` maps remain.

    The rate and a bound, not exact counts: a better pipeline fuses maps, and that must not read as a regression. A
    loop versioned at run time counts as parallelized: its in-order fallback (:func:`is_fallback`) is not a loop left.
    The error names every loop left and why it was refused.
    """
    rate = parallelization_rate(sdfg, loops_before, sequential)
    maps, loops = num_maps(sdfg), loops_in_order(sdfg)
    if rate < 1.0 or maps > max_maps:
        left = "".join(f"\n  {describe_loop(loop)}" for loop in loops)
        raise AssertionError(
            f"{rate:.1%} parallelized ({len(loops)} of {loops_before} loops left, {sequential} expected), "
            f"{maps} maps with a bound of {max_maps}{left}"
        )
