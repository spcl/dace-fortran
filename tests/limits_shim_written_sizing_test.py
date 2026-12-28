# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: the kernel's write to a sizing scalar without INTENT was lost in the ``bind(c)`` shim."""

import pytest

from dace_fortran.bindings import DerivedType, Member, OriginalArg, OriginalInterface, emit_bind_c_shim
from dace_fortran.bindings.bind_c_shim import UnsupportedShimInterfaceError

IFACE = OriginalInterface(
    entry="limit_sizing",
    args=(
        OriginalArg(name="n", fortran_type="integer(c_int)", rank=0, intent=""),
        OriginalArg(name="x", fortran_type="real(c_double)", rank=1, shape=("n",), intent="inout"),
    ),
)


# Reproducer (never remove): n crossed by value although the kernel writes it, bindings/bind_c_shim.py
def test_a_written_sizing_scalar_without_intent_is_refused(tmp_path):
    with pytest.raises(UnsupportedShimInterfaceError, match="the kernel writes 'n'"):
        emit_bind_c_shim(IFACE, tmp_path / "shim.f90", written_scalars=("N",))


def test_a_sizing_scalar_the_kernel_only_reads_stays_by_value(tmp_path):
    shim = emit_bind_c_shim(IFACE, tmp_path / "shim.f90").read_text()
    assert "integer(c_int), value :: n" in shim


RECORD_IFACE = OriginalInterface(
    entry="limit_member_sizing",
    args=(
        OriginalArg(name="s", fortran_type="type(t_s)", rank=0, intent="", struct_type="t_s"),
        OriginalArg(name="x", fortran_type="real(c_double)", rank=1, shape=("s_n",), intent="inout"),
    ),
    struct_types={"t_s": DerivedType("t_s", "mo_t", (Member("n", "integer(c_int)", 0),))},
    used_modules={"mo_t": ("t_s",)},
)


# Reproducer (never remove): s%n crossed by value although the kernel writes it, bindings/bind_c_shim.py
def test_a_written_sizing_member_of_a_record_without_intent_is_refused(tmp_path):
    with pytest.raises(UnsupportedShimInterfaceError, match="the kernel writes 's%n'"):
        emit_bind_c_shim(RECORD_IFACE, tmp_path / "shim.f90", written_scalars=("s_n",))
    shim = emit_bind_c_shim(RECORD_IFACE, tmp_path / "shim.f90").read_text()
    assert "integer(c_int), value :: s_n" in shim
