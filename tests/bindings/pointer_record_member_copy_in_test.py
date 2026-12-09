# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An array the kernel reads through a pointer record member carries the host's data, not zeros.

ICON's solve_nh reads its halo-exchange lists through ``p_patch%comm_pat_c``, a pointer record outside the C ABI. The
binding sourced their extent symbols from the host but no data, so the wrapper zero-filled
``p_patch_comm_pat_c_recv_src`` and the rest as absent optionals: every halo exchange of the DaCe step moved nothing
(ault 933666 wrapper, ``! ----- Absent-optional buffers`` block).
"""

from pathlib import Path

from dace_fortran.bindings import FlattenPlan, FrozenArg, FrozenSignature
from dace_fortran.bindings.emit_bindings import emit_bindings
from dace_fortran.bindings.fortran_interface import DerivedType, Member, OriginalArg, OriginalInterface
from dace_fortran.bindings.frozen_signature import FrozenArgKind


def _binding_text(tmp_path: Path) -> str:
    signature = FrozenSignature(
        entry="kern",
        mangled="_QPkern",
        args=(
            FrozenArg(
                fortran_name="p_patch_comm_pat_c_recv_src",
                sdfg_name="p_patch_comm_pat_c_recv_src",
                kind=FrozenArgKind.ARRAY,
                dtype="int32",
                rank=1,
                shape=("p_patch_comm_pat_c_recv_src_d0",),
                intent="in",
            ),
            FrozenArg(
                fortran_name="add",
                sdfg_name="add",
                kind=FrozenArgKind.ARRAY,
                dtype="float64",
                rank=1,
                shape=("add_d0",),
                intent="in",
            ),
        ),
        free_symbols=("add_d0", "p_patch_comm_pat_c_recv_src_d0"),
    )
    pattern = DerivedType(
        name="t_comm",
        module="mo_comm",
        members=(Member(name="recv_src", fortran_type="integer(c_int)", rank=1, shape=("?",), alloc="allocatable"),),
    )
    patch = DerivedType(
        name="t_patch",
        module="mo_comm",
        handles=(Member(name="comm_pat_c", fortran_type="??", rank=0, struct_name="t_comm", alloc="pointer"),),
    )
    iface = OriginalInterface(
        entry="kern",
        args=(OriginalArg(name="p_patch", fortran_type="type(t_patch)", rank=0, intent="in", struct_type="t_patch"),),
        struct_types={"t_patch": patch, "t_comm": pattern},
    )
    out = tmp_path / "kern_bindings.f90"
    emit_bindings(signature, iface, FlattenPlan(entries=()), str(out), ("p_patch_comm_pat_c_recv_src", "add"))
    return out.read_text()


def test_array_under_a_pointer_record_is_copied_from_the_host(tmp_path: Path):
    text = _binding_text(tmp_path)

    assert "if (associated(p_patch%comm_pat_c)) then" in text
    assert "allocate(p_patch_comm_pat_c_recv_src(size(p_patch%comm_pat_c%recv_src, dim=1)))" in text
    assert "p_patch_comm_pat_c_recv_src = p_patch%comm_pat_c%recv_src" in text


def test_absent_optional_without_a_host_member_stays_zero_filled(tmp_path: Path):
    text = _binding_text(tmp_path)

    assert "allocate(add(1))" in text
    assert "add = 0" in text
