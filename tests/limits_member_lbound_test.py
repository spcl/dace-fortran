# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: the bindings read members and records from index 1 where their lower bound was another one."""

from dace_fortran.bindings.block_builders import (
    _build_symbol_assigns,
    _entry_presence_guard,
    _render_aos_copy_in,
    _struct_member_symbol_sources,
)
from dace_fortran.bindings.flatten_plan import FlattenEntry, FlattenPlan, FlattenRecipe
from dace_fortran.bindings.fortran_interface import DerivedType, Member, OriginalArg, OriginalInterface
from dace_fortran.bindings.frozen_signature import FrozenArg, FrozenArgKind, FrozenSignature
from dace_fortran.bindings.loop_copy import render_aos_alloc_pack_in, render_copy_in_loop, render_copy_out_loop


def _member(sdfg_name: str, shape: tuple[str, ...], **origin) -> FrozenArg:
    return FrozenArg(
        fortran_name=sdfg_name,
        sdfg_name=sdfg_name,
        kind=FrozenArgKind.ARRAY,
        dtype="float64",
        rank=len(shape),
        shape=shape,
        is_written=True,
        **origin,
    )


def _symbol_lines(arg: FrozenArg, symbol: str, plan: FlattenPlan) -> str:
    frozen = FrozenSignature(entry="k", mangled="_QMmPk", args=(arg,), free_symbols=(symbol,))
    return "\n".join(_build_symbol_assigns(frozen, plan, set(), OriginalInterface(entry="k", args=())))


# Reproducer (never remove): offset of g%k(0:n) read from the 1-based copy, bindings/block_builders.py
def test_offset_of_a_module_record_member_is_the_lower_bound_of_the_member():
    for pointer, present in ((False, "allocated(g%k)"), (True, "associated(g%k)")):
        arg = _member(
            "g_k",
            ("g_k_d0",),
            aos_origin_mod="m",
            aos_origin_struct="g",
            aos_member_path="k",
            aos_member_pointer=pointer,
        )
        text = _symbol_lines(arg, "offset_g_k_d0", FlattenPlan(entries=()))
        assert f"if ({present}) then\n      offset_g_k_d0 = int(lbound(g%k, dim=1), c_int)" in text


# Reproducer (never remove): g(i)%k(0:n) packed from 1 with no error, bindings/block_builders.py
def test_a_member_of_each_record_with_another_lower_bound_stops_the_program():
    arg = _member(
        "g_k",
        ("g_k_d0", "g_k_d1"),
        aos_origin_mod="m",
        aos_origin_struct="g",
        aos_member_path="k",
        aos_outer_rank=1,
    )
    text = "\n".join(_render_aos_copy_in(arg))
    # Only an allocated member with elements is tested.
    assert "if (allocated(g(lbound(g, 1) + aos_g_k_i0 - 1)%k)) then" in text
    assert "size(g(lbound(g, 1) + aos_g_k_i0 - 1)%k) > 0 .and. any(lbound(" in text
    assert "error stop 'g%k: a lower bound other than 1 is not supported'" in text


# Reproducer (never remove): s(i)%k(0:n) of a dummy padded from 1 with no error, bindings/loop_copy.py
def test_the_padded_copy_of_a_dummy_record_array_stops_on_another_lower_bound():
    recipe = FlattenRecipe(
        flat_names=("s_k",),
        read_exprs=("s($i1)%k($i2)",),
        rank=2,
        shape_exprs=("size(s, dim=1)", "cap_s_k"),
        aliasable=False,
        scratch_dtype="float64",
        aos_alloc=True,
        cap_symbol="cap_s_k",
    )
    text = "\n".join(render_aos_alloc_pack_in(recipe, "s"))
    assert "if (any(lbound(s) /= 1)) then" in text
    assert "if (size(s(i1)%k) > 0 .and. any(lbound(s(i1)%k) /= 1)) then" in text
    assert "error stop 's%k: a lower bound other than 1 is not supported'" in text


# Reproducer (never remove): offset of the record dim sourced from the member w(0:2), bindings/block_builders.py
def test_record_offset_of_a_copied_dummy_record_array_is_one():
    recipe = FlattenRecipe(
        flat_names=("s_w",),
        read_exprs=("s($i1)%w($i2)",),
        rank=2,
        shape_exprs=("size(s, dim=1)", "size(s(1)%w, dim=1)"),
        aliasable=False,
        scratch_dtype="float64",
    )
    plan = FlattenPlan(entries=(FlattenEntry("s%w", "w", "", recipe),))
    text = _symbol_lines(_member("s_w", ("s_w_d0", "3")), "offset_s_w_d0", plan)
    assert "offset_s_w_d0 = int(1, c_int)" in text


# Reproducer (never remove): static record array of a dummy aliased as one section, passes/FlattenStructs.cpp
def test_a_static_record_array_is_copied_from_its_own_lower_bounds():
    record = "s%recs(lbound(s%recs, 1) + $i1 - 1)%w"
    recipe = FlattenRecipe(
        flat_names=("s_recs_w",),
        read_exprs=(record + "($i2)",),
        rank=2,
        shape_exprs=("size(s%recs, dim=1)", "size(s%recs(1)%w, dim=1)"),
        aliasable=False,
        scratch_dtype="float64",
    )
    element = record.replace("$i1", "i1") + "(lbound(" + record.replace("$i1", "i1") + ", 1) + i2 - 1)"
    copy_in = "\n".join(render_copy_in_loop(recipe))
    assert f"s_recs_w(i1, i2) = {element}" in copy_in
    assert "error stop" not in copy_in
    assert f"{element} = s_recs_w(i1, i2)" in "\n".join(render_copy_out_loop(recipe, "s%recs%w"))


# Reproducer (never remove): allocated() of a static record array inside a dummy, bridge/extract_vars.cpp
def test_a_static_record_array_of_a_dummy_has_no_presence_test():
    arg = _member(
        "s_recs_k",
        ("s_recs_k_d0", "s_recs_k_d1"),
        aos_origin_struct="s % recs",
        aos_member_path="k",
        aos_outer_rank=1,
        aos_struct_static=True,
    )
    text = "\n".join(_render_aos_copy_in(arg))
    assert "allocated(s % recs)" not in text
    assert "if (any(lbound(s % recs) /= 1)) then" in text


# Reproducer (never remove): member of record (1) of an array that starts at 5, bindings/block_builders.py
def test_a_record_array_member_is_queried_through_its_first_record():
    cell = DerivedType(
        name="cell", module=None, members=(Member("k", "real(8)", 1, shape=(":",), alloc="allocatable"),)
    )
    box = DerivedType(
        name="box", module=None, members=(Member("recs", "type(cell)", 1, struct_name="cell", shape=("2",)),)
    )
    iface = OriginalInterface(
        entry="kern",
        args=(OriginalArg("s", "type(box)", 0, struct_type="box"),),
        struct_types={"cell": cell, "box": box},
    )
    path = "s%recs(lbound(s%recs, dim=1))%k"
    assert _struct_member_symbol_sources(iface).sources["s_recs_k_d0"] == f"size({path}, dim=1)"
    assert _entry_presence_guard(iface, path) == f"allocated({path})"
