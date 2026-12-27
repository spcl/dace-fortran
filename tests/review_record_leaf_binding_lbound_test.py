# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: the binding gathered a field of a record array from index 1 whatever the array's lower bound."""

from dace_fortran.bindings.flatten_plan import FlattenRecipe
from dace_fortran.bindings.loop_copy import render_copy_in_loop


# Reproducer (never remove): record array v(0:n) read out of bounds, bindings/loop_copy.py
def test_copy_in_of_a_record_field_stops_on_a_lower_bound_other_than_one():
    recipe = FlattenRecipe(
        flat_names=("d_v_x",),
        read_exprs=("d%v($i1)%x($i2)",),
        rank=2,
        shape_exprs=("size(d%v, dim=1)", "size(d%v(lbound(d%v, 1))%x, dim=1)"),
        aliasable=False,
        scratch_dtype="float64",
    )
    text = "\n".join(render_copy_in_loop(recipe))
    assert "if (any(lbound(d%v) /= 1)) then" in text
    assert "error stop 'd%v: a lower bound other than 1 is not supported'" in text
