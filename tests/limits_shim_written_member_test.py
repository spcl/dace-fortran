# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: the ``bind(c)`` shim was told a written record member by its path instead of its flat leaf."""

import dace

from dace_fortran.bindings.build_fortran_library import written_scalar_names
from dace_fortran.bindings.flatten_plan import FlattenEntry, FlattenPlan, FlattenRecipe
from dace_fortran.bindings.frozen_signature import FrozenSignature


# Reproducer (never remove): a member demoted from symbol to scalar passed by value and lost the write,
# bindings/build_fortran_library.py
def test_a_written_record_member_is_named_by_its_flat_leaf():
    plan = FlattenPlan(entries=(FlattenEntry("s", "type(t)", "inout", FlattenRecipe(("s_n",), ("s%n",))),))
    outputs = {"__return_0": "s%n", "__return_1": "m"}
    frozen = FrozenSignature(entry="f", mangled="f", args=(), free_symbols=(), symbol_outputs=outputs)
    assert written_scalar_names(frozen, plan, dace.SDFG("demoted")) == ("s_n", "m")
