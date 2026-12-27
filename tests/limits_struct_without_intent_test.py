# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: what a kernel wrote into a copied member of a derived-type dummy without INTENT was dropped."""

import numpy as np
import pytest

from dace_fortran.bindings import DerivedType, Member, OriginalArg, OriginalInterface, emit_bind_c_shim
from dace_fortran.bindings.block_builders import build_wrapper_tail
from dace_fortran.bindings.flatten_plan import FlattenEntry, FlattenPlan, FlattenRecipe
from dace_fortran.bindings.frozen_signature import FrozenArg, FrozenArgKind, FrozenSignature
from tests.limits_member_lbound_values_test import _call, _libraries


def _tail(intent: str, **padded) -> str:
    recipe = FlattenRecipe(
        flat_names=("s_x",),
        read_exprs=("s($i1)%x($i2)" if padded else "s($i1)%x",),
        rank=1,
        shape_exprs=("size(s, dim=1)",),
        aliasable=False,
        scratch_dtype="float64",
        **padded,
    )
    plan = FlattenPlan(entries=(FlattenEntry("s%x", "x", intent, recipe),))
    arg = FrozenArg(fortran_name="s_x", sdfg_name="s_x", kind=FrozenArgKind.ARRAY, dtype="float64", rank=1)
    frozen = FrozenSignature(entry="kern", mangled="_QPkern", args=(arg,), free_symbols=())
    return build_wrapper_tail(frozen, OriginalInterface(entry="kern", args=()), plan)


# Reproducer (never remove): no copy back without INTENT, bindings/block_builders.py
@pytest.mark.parametrize("padded", [{}, {"aos_alloc": True, "cap_symbol": "cap_s_x"}], ids=["loop", "padded"])
def test_only_intent_in_skips_the_copy_back(padded):
    for intent in ("", "inout", "out"):
        assert "s(i1)%x = " in _tail(intent, **padded)
    assert "s(i1)%x = " not in _tail("in", **padded)


# Reproducer (never remove): w(0:2) of a value record indexed from 1, bindings/bind_c_shim.py
def test_the_shim_assigns_a_value_record_member_as_a_whole(tmp_path):
    iface = OriginalInterface(
        entry="kern",
        args=(OriginalArg(name="p", fortran_type="type(t_cc)", rank=1, struct_type="t_cc", shape=(":",)),),
        struct_types={"t_cc": DerivedType("t_cc", "mo_cc", (Member("w", "real(c_double)", 1, shape=("3",)),))},
        used_modules={"mo_cc": ("t_cc",)},
    )
    text = emit_bind_c_shim(iface, tmp_path / "kern_c.f90").read_text()
    assert "p(p_w_i0)%w(:) = p_w(p_w_i0, :)" in text
    assert "p_w(p_w_i0, :) = p(p_w_i0)%w(:)" in text


CASES = {
    "record_array": dict(
        types="""
  type :: cell
    real(8) :: x
    complex(8) :: z
  end type cell
""",
        dummies="s, ",
        declarations="    type(cell) :: s(3)",
        body="""
    seen = s(i)%x
    s(i)%x = seen + 1000.0d0
    s(i)%z%im = 7.0d0
""",
        local="  type(cell) :: s(3)",
        actuals="s, ",
        setup="""
  do j = 1, 3
    s(j)%x = 10.0d0 * j
    s(j)%z = (0.0d0, 0.0d0)
  end do
""",
        after="[s(1)%x, s(2)%x, aimag(s(2)%z)]",
        i=2,
        seen=20.0,
        result=[10.0, 1020.0, 7.0],
    ),
    "allocatable_member": dict(
        types="""
  type :: box
    real(8), allocatable :: k(:)
  end type box
""",
        dummies="s, ",
        declarations="    type(box) :: s(3)",
        body="""
    seen = s(1)%k(i)
    s(1)%k(i) = seen + 1000.0d0
""",
        local="  type(box) :: s(3)",
        actuals="s, ",
        setup="""
  allocate(s(1)%k(3))
  s(1)%k = [1.0d0, 11.0d0, 21.0d0]
""",
        after="s(1)%k",
        i=1,
        seen=1.0,
        result=[1001.0, 11.0, 21.0],
    ),
}


# Reproducer (never remove): writes into s(i) of a dummy without INTENT lost, bindings/block_builders.py
@pytest.mark.parametrize("name", list(CASES))
def test_writes_into_a_copied_member_without_intent_come_back(tmp_path, name):
    case = CASES[name]
    (sdfg_lib, ref_lib), _ = _libraries(case, tmp_path, f"no_intent_{name}")
    for run in (ref_lib.run_ref, sdfg_lib.run_sdfg):
        seen, after = _call(run, case["i"])
        assert seen == case["seen"]
        np.testing.assert_array_equal(after, case["result"])
