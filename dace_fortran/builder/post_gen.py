# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Post-generation cleanup passes that take a fresh bridge SDFG to its canonical shape."""

from __future__ import annotations

from typing import TYPE_CHECKING

from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.prune_symbols import RemoveUnusedSymbols
from dace.transformation.passes.unique_loop_iterators import UniqueLoopIterators

from dace_fortran.builder.access import deref_len1_array_scalars
from dace_fortran.builder.scalar_shape_symbol_cleanup import RemoveScalarFortranShapeSymbols
from dace_fortran.builder.view_interstate_reads import stage_view_reads_off_interstate_edges
from dace_fortran.integer_power_exponents import IntegerizePowerExponents
from dace_fortran.pipelines import convert_length_one_arrays_preserving_abi

if TYPE_CHECKING:
    from dace import SDFG

    from dace_fortran.builder import SDFGBuilder


def run_post_gen_passes(builder: SDFGBuilder, sdfg: SDFG) -> None:
    """Run the post-generation cleanup passes on a freshly emitted bridge SDFG: ``UniqueLoopIterators``, then
    ``ConvertLengthOneArraysToScalars``, then the fix-ups they make necessary.
    """
    # Validation needs a start block in every region, and a Fortran body that flattening emptied leaves none.
    for region in list(sdfg.all_control_flow_regions()):
        if len(list(region.nodes())) == 0:
            region.add_state("empty_body", is_start_block=True)

    stage_view_reads_off_interstate_edges(builder, sdfg)

    UniqueLoopIterators().apply_pass(sdfg, {})

    # ``UniqueLoopIterators`` can leave an old iterator name declared but unreferenced (sibling loops in disjoint
    # branches), a phantom free symbol the bindings cannot source. ``RemoveUnusedSymbols`` drops only true orphans.
    RemoveUnusedSymbols().apply_pass(sdfg, {})
    # ``preserve_abi`` stages a signature length-1 array through a transient scalar, so ``intent(out)`` / ``inout``
    # callers still bind a 1-element buffer.
    convert_length_one_arrays_preserving_abi(sdfg)

    # A ``Scalar`` has no shape or offset, and a stray ``<s>_d<i>`` / ``offset_<s>_d<i>`` symbol would become a required
    # argument.
    RemoveScalarFortranShapeSymbols(recursive=True).apply_pass(sdfg, {})

    # Integer-valued float ``**`` exponents become ``int``, so codegen uses ``ipow`` and matches Fortran bit for bit.
    IntegerizePowerExponents().apply_pass(sdfg, {})

    # A scalar kept as a length-1 ``Array`` is a pointer in C, so code blocks (interstate conditions) must read
    # ``name[0]``. Done per SDFG for the right descriptor scope, and idempotent.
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
