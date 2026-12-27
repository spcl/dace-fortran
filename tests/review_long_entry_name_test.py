# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bindings of an entry whose derived names exceed gfortran's 63-character identifier limit."""

from dace_fortran.bindings import (
    FlattenPlan,
    FrozenArg,
    FrozenSignature,
    OriginalArg,
    OriginalInterface,
    emit_bind_c_shim,
    emit_bindings,
)
from dace_fortran.bindings.frozen_signature import FrozenArgKind
from tests._util import gfortran_compile_so

# 55 characters: legal Fortran, but ``__program_<entry>`` and ``<entry>_dace_bindings`` pass 63.
ENTRY = "compute_the_horizontal_advection_of_momentum_tendencies"


def test_long_entry_keeps_its_linked_names_and_compiles(tmp_path):
    """Bug: the identifier shortening renamed ``bind(c, name=...)`` literals, so they no longer named the SDFG's
    symbols, and left the shim ``use``-ing the unshortened binding module."""
    iface = OriginalInterface(
        entry=ENTRY,
        args=(OriginalArg(name="x", fortran_type="real(c_double)", rank=1, shape=("4",), intent="inout"),),
    )
    frozen = FrozenSignature(
        entry=ENTRY,
        mangled=f"_QP{ENTRY}",
        args=(
            FrozenArg(fortran_name="x", sdfg_name="x", kind=FrozenArgKind.ARRAY, dtype="float64", rank=1, shape=("4",)),
        ),
    )
    binding = emit_bindings(frozen, iface, FlattenPlan(), tmp_path / "bindings.f90")
    shim = emit_bind_c_shim(iface, tmp_path / "shim.f90")

    text = binding.read_text()
    for symbol in (f"__dace_init_{ENTRY}", f"__program_{ENTRY}", f"__dace_exit_{ENTRY}"):
        assert f"bind(c, name='{symbol}')" in text
    assert f"bind(c, name='{ENTRY}_c')" in shim.read_text()
    gfortran_compile_so(tmp_path / "bindings.so", binding, shim, mod_dir=tmp_path)
