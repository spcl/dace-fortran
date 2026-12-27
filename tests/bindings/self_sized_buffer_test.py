# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A wrapper-owned buffer whose SDFG extents are its own size symbols (``add_d0`` = ``size(add, 1)``).

The wrapper reads those symbols back off the buffer after allocating it, so allocating the buffer with them reads
uninitialized integers: ICON's solve_nh wrapper died on ``allocate(add(add_d0, add_d1, add_d2))`` with "Integer
overflow when calculating the amount of memory to allocate" (ault 933620). Such a buffer gets a ``(1, ..)``
placeholder, which its symbols then read back consistently.
"""

from pathlib import Path

from dace_fortran.bindings import FlattenPlan, FrozenArg, FrozenSignature
from dace_fortran.bindings.emit_bindings import emit_bindings
from dace_fortran.bindings.fortran_interface import OriginalArg, OriginalInterface
from dace_fortran.bindings.frozen_signature import FrozenArgKind


def _signature(add_shape: tuple[str, ...]) -> FrozenSignature:
    return FrozenSignature(
        entry="kern",
        mangled="_QPkern",
        args=(
            FrozenArg(
                fortran_name="x",
                sdfg_name="x",
                kind=FrozenArgKind.ARRAY,
                dtype="float64",
                rank=1,
                shape=("n",),
                intent="inout",
            ),
            FrozenArg(
                fortran_name="add",
                sdfg_name="add",
                kind=FrozenArgKind.ARRAY,
                dtype="float64",
                rank=3,
                shape=add_shape,
                intent="in",
            ),
            FrozenArg(fortran_name="n", sdfg_name="n", kind=FrozenArgKind.SCALAR, dtype="int32", rank=0, intent="in"),
        ),
        free_symbols=tuple(sorted({"n", *add_shape})),
    )


def _binding_text(add_shape: tuple[str, ...], tmp_path: Path) -> str:
    iface = OriginalInterface(
        entry="kern",
        args=(
            OriginalArg(name="x", fortran_type="real(c_double)", rank=1, shape=("n",), intent="inout"),
            OriginalArg(name="n", fortran_type="integer(c_int)", rank=0, intent="in"),
        ),
    )
    out = tmp_path / "kern_bindings.f90"
    emit_bindings(_signature(add_shape), iface, FlattenPlan(entries=()), str(out), ("x", "add", "n"))
    return out.read_text()


def test_absent_optional_sized_by_its_own_extents_gets_a_placeholder(tmp_path: Path):
    text = _binding_text(("add_d0", "add_d1", "add_d2"), tmp_path)
    assert "allocate(add(1, 1, 1))" in text
    assert "allocate(add(add_d0" not in text


def test_absent_optional_sized_by_other_symbols_keeps_its_extent(tmp_path: Path):
    text = _binding_text(("n", "n", "n"), tmp_path)
    assert "allocate(add(n, n, n))" in text
