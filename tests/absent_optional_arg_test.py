# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The SDFG signature carries only what the kernel can actually read.

An inlined callee's OPTIONAL dummy that every call site leaves absent folds its
PRESENT guard to 0: no read survives, so it must not stay a caller argument.
ICON's ``exchange_data_mult_mixprec`` has a dozen optional send/recv buffers,
and the halo-exchange e2e had to invent one-element stand-ins plus extents for
every absent one (spcl/dace-fortran#26, open item 1).

A module global stays an SDFG argument -- the SDFG has no host module to read
it from -- but the generated binding imports it from its module, so a Fortran
caller never passes it.
"""

from pathlib import Path

import numpy as np

from dace_fortran.bindings import FlattenPlan, emit_bindings
from dace_fortran.bindings.fortran_interface import build_auto_interface
from tests._util import build_sdfg

_SRC = """
module absent_opt_mod
  implicit none
  integer :: cfg(3) = [1, 2, 3]
contains
  subroutine inner(n, a, x)
    integer, intent(in) :: n
    integer, intent(inout) :: a(n)
    integer, optional, intent(in) :: x(n)
    if (present(x)) a(1) = a(1) + x(1)
  end subroutine inner
  subroutine outer(n, a)
    integer, intent(in) :: n
    integer, intent(inout) :: a(n)
    a(2) = cfg(2)
    call inner(n, a)
  end subroutine outer
end module absent_opt_mod
"""


def _build(tmp_path: Path):
    sdfg = build_sdfg(_SRC, tmp_path / "sdfg", name="outer", entry="absent_opt_mod::outer").build()
    sdfg.name = "outer"
    return sdfg


def test_an_absent_inlined_optional_is_not_an_sdfg_arg(tmp_path: Path):
    """``inner`` is called without ``x``, so its guarded read is dead and ``x`` is no argument."""
    sdfg = _build(tmp_path)
    args = list(sdfg.arglist())
    assert "x" not in args, f"an absent OPTIONAL with no surviving read leaked into the SDFG signature: {args}"
    assert not any(a.startswith("x_") for a in args), (
        f"an absent OPTIONAL's extent leaked into the SDFG signature: {args}"
    )

    a = np.zeros(4, dtype=np.int32)
    # ``cfg`` is a module global the SDFG cannot read on its own (see the binding test below).
    sdfg(n=np.int32(4), a=a, cfg=np.array([1, 2, 3], dtype=np.int32))
    np.testing.assert_array_equal(a, [0, 2, 0, 0])


def test_an_entry_optional_stays_an_arg_with_its_presence_flag(tmp_path: Path):
    """An OPTIONAL of the entry itself is the caller's choice: keep both the data and ``x_present``."""
    src = """
module entry_opt_mod
contains
  subroutine kernel(n, a, x)
    integer, intent(in) :: n
    integer, intent(inout) :: a(n)
    integer, optional, intent(in) :: x(n)
    if (present(x)) a(1) = a(1) + x(1)
  end subroutine kernel
end module entry_opt_mod
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg2", name="kernel", entry="entry_opt_mod::kernel").build()
    args = list(sdfg.arglist())
    assert "x" in args and "x_present" in args, f"an entry OPTIONAL must keep its data and presence flag: {args}"


def test_the_binding_imports_a_module_global_instead_of_asking_the_caller(tmp_path: Path):
    """``cfg`` is an SDFG argument (the SDFG has no host module) but never an entry dummy:
    the generated binding reads it from ``absent_opt_mod``."""
    sdfg = _build(tmp_path)
    assert "cfg" in sdfg.arglist()
    assert sdfg._frozen_signature.module_symbol_origins.get("cfg") == ("absent_opt_mod", "cfg")

    iface = build_auto_interface(sdfg._fortran_interface_raw, "outer")
    bindings = tmp_path / "outer_bindings.f90"
    emit_bindings(sdfg._frozen_signature, iface, FlattenPlan(entries=()), str(bindings))
    text = bindings.read_text()
    wrapper = next(line for line in text.splitlines() if line.strip().startswith("subroutine outer_dace("))
    assert "cfg" not in wrapper, f"the binding must not ask the Fortran caller for a module global: {wrapper}"
    assert "cfg__mod" in text, "the binding must read the module global from its module"


if __name__ == "__main__":
    import tempfile

    for test in (
        test_an_absent_inlined_optional_is_not_an_sdfg_arg,
        test_an_entry_optional_stays_an_arg_with_its_presence_flag,
        test_the_binding_imports_a_module_global_instead_of_asking_the_caller,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            test(Path(tmp))
