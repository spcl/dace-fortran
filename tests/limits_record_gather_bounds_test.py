# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: the gather of a dummy's record fields indexed the records from 1 whatever their lower bound."""

from dace_fortran.bindings.block_builders import _render_aos_copy_in
from dace_fortran.bindings.frozen_signature import FrozenArg, FrozenArgKind


# Reproducer (never remove): record array v(0:n) read out of bounds, bindings/block_builders.py
def test_gather_of_a_dummy_record_field_stops_on_a_lower_bound_other_than_one():
    arg = FrozenArg(
        fortran_name="d_v_x",
        sdfg_name="d_v_x",
        kind=FrozenArgKind.ARRAY,
        dtype="float64",
        rank=2,
        shape=("d_v_x_d0", "3"),
        aos_origin_struct="d % v",
        aos_member_path="x",
        aos_outer_rank=1,
    )
    text = "\n".join(_render_aos_copy_in(arg))
    assert "if (any(lbound(d % v) /= 1)) then" in text
    assert "error stop 'd % v: a lower bound other than 1 is not supported'" in text
