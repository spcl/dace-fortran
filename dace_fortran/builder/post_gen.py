# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Post-generation cleanup passes that take a fresh bridge SDFG to its canonical shape."""

from __future__ import annotations

from typing import TYPE_CHECKING

from dace.properties import CodeBlock

if TYPE_CHECKING:
    from dace import SDFG

    from dace_fortran.builder import SDFGBuilder


def run_post_gen_passes(builder: SDFGBuilder, sdfg: SDFG) -> None:
    """Run the post-generation cleanup passes that take a freshly-
    emitted bridge SDFG to its canonical shape.  See Stage 4b in
    ``dace_fortran/README.md`` for the pipeline.

    Currently:
        * ``UniqueLoopIterators`` -- rewrites every ``LoopRegion``'s
          loop variable to a globally-unique ``_loop_it_<N>`` symbol
          and propagates the rename through the body.  Where a block
          after the loop reads the iterator, the pass assigns it the
          Fortran exit value (one stride past the last attained value).
        * ``ConvertLengthOneArraysToScalars`` -- leaves no length-1
          ``Array`` behind.  Local 1-element transients fold in
          place; signature length-1 arrays are STAGED into transient
          scalars under ``preserve_abi`` so the body computes on
          plain scalars while the caller contract is untouched.
    """
    from dace.transformation.passes import ConvertLengthOneArraysToScalars
    from dace.transformation.passes.prune_symbols import RemoveUnusedSymbols
    from dace.transformation.passes.unique_loop_iterators import UniqueLoopIterators

    from dace_fortran.builder.scalar_shape_symbol_cleanup import RemoveScalarFortranShapeSymbols
    from dace_fortran.builder.view_interstate_reads import stage_view_reads_off_interstate_edges
    from dace_fortran.integer_power_exponents import IntegerizePowerExponents

    # Empty-region cleanup: any ControlFlowRegion (LoopRegion,
    # ConditionalBlock branch, the top-level SDFG, etc.) that
    # ended up with zero internal blocks gets a single empty
    # state added.  Validation requires every CFG region to
    # have a defined start block; an empty region triggers
    # "Ambiguous starting block".  Such empties arise legitimately
    # from Fortran source  --  a ``do i = 1, N; <only-stripped-by-
    # flatten>; end do`` whose body became a no-op after
    # AoS+allocatable flattening, an empty IF branch, etc.
    # The empty state is semantically equivalent to the source
    # construct (a loop iterating over a no-op body is still
    # a no-op overall).
    for region in list(sdfg.all_control_flow_regions()):
        if len(list(region.nodes())) == 0:
            region.add_state("empty_body", is_start_block=True)

    stage_view_reads_off_interstate_edges(builder, sdfg)

    UniqueLoopIterators().apply_pass(sdfg, {})

    # ``UniqueLoopIterators`` renames each ``LoopRegion``'s loop variable to
    # a unique ``_loop_it_<N>``.  When the ORIGINAL name (an inlined
    # helper's ``blockno`` iterating ``subset%start_block..end_block``) was
    # shared by SIBLING loops in DISJOINT ``ConditionalBlock`` branches
    # (``nonlinear_coriolis_3d_fast_scalar``'s two ``IF (.NOT.
    # l_anticipated_vorticity) / ELSE IF`` block loops,
    # ``smooth_oncells_2d``'s ``IF (has_missvalue)`` loop), the post-value
    # assignment is SKIPPED for every one of them -- each sibling reads the
    # name but sits in a non-own, non-downstream branch, so
    # ``_post_value_needed`` classifies it as an external param.  After both
    # rename to ``_loop_it_<N>`` the old name is left DECLARED in
    # ``sdfg.symbols`` yet referenced NOWHERE -- a phantom free symbol the
    # bindings layer can't source (``block_builders`` emits an unresolved
    # ``<helper>_blockno`` TODO).  Prune every now-unused symbol.
    # ``RemoveUnusedSymbols`` keeps any name still referenced by a
    # descriptor shape / offset, memlet, tasklet, loop condition, or
    # interstate edge (all genuine binding parameters, incl. a real Mode-1
    # per-block index that IS read in an inlined body), so only true
    # orphans are dropped.  ``recursive`` defaults to True on the pass.
    RemoveUnusedSymbols().apply_pass(sdfg, {})
    # ``preserve_abi``: a signature length-1 array is STAGED into a transient scalar
    # (copy-in start state, copy-out sink state) rather than rewritten, so the body
    # computes on plain scalars while ``intent(out)`` / ``inout`` callers keep binding
    # a 1-element buffer.  Local transients still fold in place, same name.
    ConvertLengthOneArraysToScalars(recursive=True, preserve_abi=True).apply_pass(sdfg, {})

    # A ``Scalar`` has no shape / offset, so the bridge's synthesised
    # ``<s>_d<i>`` / ``offset_<s>_d<i>`` symbols for it are dead; under
    # the current DaCe core a stray free symbol becomes a required
    # call argument, so drop them.
    RemoveScalarFortranShapeSymbols(recursive=True).apply_pass(sdfg, {})

    # Retype integer-valued float ``**`` exponents to ``int`` so
    # codegen uses repeated-multiply ``ipow`` (bit-matching the
    # Fortran reference) rather than libm ``pow``.
    IntegerizePowerExponents().apply_pass(sdfg, {})

    # Code-block length-1 Array deref.  A logical scalar the bridge keeps
    # as a length-1 ``Array`` (intent(inout)/out -- e.g. the module
    # globals ``kunit`` / ``npool`` the kernel updates -- or a complex
    # intent(in)) is a POINTER in C, so a CODE-BLOCK reference must read
    # ``name[0]``.  ``emit_assign`` / ``array_read_to_dace_expr`` already
    # deref the assignment RHS strings they build, but interstate-edge
    # CONDITIONS (``if_cond_NNN = ...``) and any other bridge-built
    # code-block expression are repaired uniformly here -- per-SDFG so the
    # descriptor lookup is scoped correctly.  Idempotent (skips
    # already-subscripted refs / non-SDFG names), so re-running over
    # already-deref'd edges is a no-op.
    from dace.sdfg.state import ConditionalBlock, LoopRegion

    from dace_fortran.builder.access import deref_len1_array_scalars

    def _deref_cb(scope_sdfg: SDFG, cb: CodeBlock | None) -> CodeBlock | None:
        """Deref a CodeBlock in place; return the (possibly new) block."""
        if cb is None or not cb.as_string:
            return cb
        new = deref_len1_array_scalars(scope_sdfg, cb.as_string)
        return CodeBlock(new) if new != cb.as_string else cb

    for nsdfg in list(sdfg.all_sdfgs_recursive()):
        for e in nsdfg.all_interstate_edges():
            ie = e.data
            for k in list(ie.assignments.keys()):
                ie.assignments[k] = deref_len1_array_scalars(nsdfg, str(ie.assignments[k]))
            ie.condition = _deref_cb(nsdfg, ie.condition)
        # Conditions / bounds on structured control flow (LoopRegion
        # condition + init/update, ConditionalBlock branch guards) are NOT
        # interstate edges, so repair them here too.
        for region in nsdfg.all_control_flow_regions():
            if isinstance(region, LoopRegion):
                region.loop_condition = _deref_cb(nsdfg, region.loop_condition)
                if region.init_statement is not None:
                    region.init_statement = _deref_cb(nsdfg, region.init_statement)
                if region.update_statement is not None:
                    region.update_statement = _deref_cb(nsdfg, region.update_statement)
            elif isinstance(region, ConditionalBlock):
                for idx, (cond, body) in enumerate(list(region.branches)):
                    new_cond = _deref_cb(nsdfg, cond)
                    if new_cond is not cond:
                        region.branches[idx] = (new_cond, body)
