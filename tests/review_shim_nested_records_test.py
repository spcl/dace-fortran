# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``bind(c)`` shim on derived types that nest records inside records."""

from dace_fortran.bindings import (
    DerivedType,
    FlattenPlan,
    Member,
    OriginalArg,
    OriginalInterface,
    emit_bind_c_shim,
)
from dace_fortran.bindings.bind_c_shim import scalar_pointer_members


def _state_iface(*types: DerivedType) -> OriginalInterface:
    """``subroutine kern(s, nnow, nnew)`` with ``type(t_state), intent(inout) :: s``."""
    return OriginalInterface(
        entry="kern",
        args=(
            OriginalArg(name="s", fortran_type="type(t_state)", rank=0, intent="inout", struct_type="t_state"),
            OriginalArg(name="nnow", fortran_type="integer(c_int)", rank=0, intent="in"),
            OriginalArg(name="nnew", fortran_type="integer(c_int)", rank=0, intent="in"),
        ),
        struct_types={t.name: t for t in types},
    )


def _record(name: str, type_name: str, rank: int = 0) -> Member:
    shape = (":",) * rank
    return Member(name=name, fortran_type=f"type({type_name})", rank=rank, shape=shape, struct_name=type_name)


def _lane(sym: str) -> dict:
    """Flatten-plan entry of the double-buffer lane ``s%nh%prog(<sym>)%rho``."""
    return {
        "outer_expr": f"s%nh%prog({sym})%rho",
        "outer_type": "real(8)",
        "writeback_intent": "inout",
        "recipe": {
            "flat_names": [f"s_nh_prog_{sym}_rho"],
            "read_exprs": [f"s%nh%prog({sym})%rho($i1)"],
            "write_expr": "",
            "rank": 1,
            "shape_exprs": [f"size(s%nh%prog({sym})%rho, dim=1)"],
            "aliasable": True,
            "scratch_dtype": "float64",
            "aos_alloc": False,
        },
    }


def test_double_buffer_inside_a_nested_record_gets_both_time_levels(tmp_path):
    """Bug: the shim dropped the double-buffer map below a scalar nested record and allocated ``s%nh%prog(1)``."""
    iface = _state_iface(
        DerivedType(name="t_state", module="mo", members=(_record("nh", "t_nh"),)),
        DerivedType(name="t_nh", module="mo", members=(_record("prog", "t_prog", rank=1),)),
        DerivedType(
            name="t_prog",
            module="mo",
            members=(Member(name="rho", fortran_type="real(c_double)", rank=1, shape=(":",)),),
        ),
    )
    plan = FlattenPlan.from_dict({"entries": [_lane("nnow"), _lane("nnew")]})
    shim = emit_bind_c_shim(iface, tmp_path / "kern_c.f90", plan=plan).read_text()
    assert "allocate(s%nh%prog(max(nnew, nnow)))" in shim
    assert "s%nh%prog(nnow)%rho = s_nh_prog_nnow_rho" in shim
    assert "s%nh%prog(nnew)%rho = s_nh_prog_nnew_rho" in shim


def test_scalar_member_of_a_record_array_is_passed_by_pointer(tmp_path):
    """Bug: ``scalar_pointer_members`` skipped arrays of container records, whose scalars the shim takes as pointers."""
    iface = _state_iface(
        DerivedType(name="t_state", module="mo", members=(_record("blocks", "t_block", rank=1),)),
        DerivedType(
            name="t_block",
            module="mo",
            members=(
                Member(name="nlev", fortran_type="integer(c_int)", rank=0),
                Member(name="rho", fortran_type="real(c_double)", rank=1, shape=(":",)),
            ),
        ),
    )
    shim = emit_bind_c_shim(iface, tmp_path / "kern_c.f90").read_text()
    assert "type(c_ptr), value :: s_blocks_nlev_p" in shim
    assert scalar_pointer_members(iface) == {"s_blocks_nlev"}
