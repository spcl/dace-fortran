# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The C shim gives a defined status to the record pointers it takes no argument for."""

from pathlib import Path

from dace_fortran.bindings.bind_c_shim import emit_bind_c_shim
from dace_fortran.bindings.fortran_interface import DerivedType, Member, OriginalArg, OriginalInterface


# Reproducer (never remove): the local record of the shim held an undefined pointer, so ``associated(p%pattern)`` in the
# binding was true at random and reading through it crashed (ICON solve_nh, p_patch%comm_pat_c, bind_c_shim.py)
def test_record_pointers_are_nullified_before_the_call(tmp_path: Path) -> None:
    pointer = Member(name="pattern", fortran_type="type(t_pattern)", rank=0, struct_name="t_pattern", alloc="pointer")
    owned = Member(name="info", fortran_type="type(t_pattern)", rank=0, struct_name="t_pattern", alloc="allocatable")
    count = Member(name="n", fortran_type="integer(c_int)", rank=0)
    inner = DerivedType(name="t_inner", module="types", members=(count,), handles=(pointer,))
    nested = Member(name="inner", fortran_type="type(t_inner)", rank=0, struct_name="t_inner")
    outer = DerivedType(name="t_outer", module="types", members=(count, nested), handles=(pointer, owned))
    iface = OriginalInterface(
        entry="kern",
        args=(OriginalArg(name="p", fortran_type="type(t_outer)", rank=0, struct_type="t_outer", intent="inout"),),
        struct_types={"t_outer": outer, "t_inner": inner},
    )
    lines = [line.strip() for line in emit_bind_c_shim(iface, tmp_path / "kern_c.f90").read_text().splitlines()]
    call = next(i for i, line in enumerate(lines) if line.startswith("call kern_dace("))
    assert [line for line in lines[:call] if "nullify" in line] == ["nullify(p%pattern)", "nullify(p%inner%pattern)"]
