# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: the bindings indexed a module's record array from 1, in the gather, the scatter and the offset symbol."""

import pytest

from dace_fortran.bindings.block_builders import _build_symbol_assigns, _render_aos_copy_in, _render_aos_copy_out
from dace_fortran.bindings.flatten_plan import FlattenPlan
from dace_fortran.bindings.fortran_interface import OriginalInterface
from dace_fortran.bindings.frozen_signature import FrozenArg, FrozenArgKind, FrozenSignature


def _module_field(**extra) -> FrozenArg:
    return FrozenArg(
        fortran_name="g_a",
        sdfg_name="g_a",
        kind=FrozenArgKind.ARRAY,
        dtype="float64",
        rank=1,
        shape=("g_a_d0",),
        is_written=True,
        aos_origin_mod="m",
        aos_origin_struct="g",
        aos_member_path="a",
        aos_outer_rank=1,
        **extra,
    )


# Reproducer (never remove): record array g(-1:1) read as g(1:3), bindings/block_builders.py
@pytest.mark.parametrize("render", [_render_aos_copy_in, _render_aos_copy_out], ids=["copy_in", "copy_out"])
def test_module_record_array_is_indexed_from_its_own_lower_bound(render):
    assert "g(lbound(g, 1) + aos_g_a_i0 - 1)%a" in "\n".join(render(_module_field()))


# Reproducer (never remove): offset of an allocatable g(-1:1) read from the 1-based buffer, bindings/block_builders.py
def test_module_record_array_offset_is_the_lower_bound_of_the_record_array():
    frozen = FrozenSignature(entry="k", mangled="_QMmPk", args=(_module_field(),), free_symbols=("offset_g_a_d0",))
    iface = OriginalInterface(entry="k", args=())
    text = "\n".join(_build_symbol_assigns(frozen, FlattenPlan(entries=()), set(), iface))
    assert "offset_g_a_d0 = int(lbound(g, dim=1), c_int)" in text


# Reproducer (never remove): allocated() of a static record array does not compile, bindings/block_builders.py
def test_static_module_record_array_has_no_presence_test():
    text = "\n".join(_render_aos_copy_in(_module_field(aos_struct_static=True)))
    assert "allocated(g)" not in text
    assert "if (.true.) then" in text
