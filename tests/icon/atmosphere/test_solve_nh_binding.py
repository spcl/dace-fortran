# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The full ICON ``solve_nh`` dycore lowers to an SDFG whose Fortran binding
COMPILES -- prerequisite for the standalone e2e and the ICON binding-swap integration.

Two blockers for the ~700-arg ``bind(c)`` binding to be valid Fortran:
(1) ``ExpandVectorSubscriptGather`` gather temps named ``__assoc_scalar_N`` reach
the signature as free symbols; a leading ``_`` dummy is a syntax error, so
``extractName`` now prefixes a letter onto ``__``-names.
(2) inlined ``mo_mpi`` calls one ``mpi_recv``/``mpi_isend`` with both real*8 and
real*4 buffers, which gfortran rejects without ``-fallow``; fixed by prepending
the ``_MPI_STUB`` ``module mpi`` and giving ``mo_mpi`` a ``use mpi`` so one
``TYPE(*)`` interface covers both.

Marked ``long``: builds the 3166-LoC dycore to an SDFG (minutes).
"""

from pathlib import Path

import pytest

from dace_fortran.bindings import build_fortran_library
from tests._util import build_sdfg
from tests.icon._halo_modes import _MPI_STUB

pytestmark = pytest.mark.long

_HERE = Path(__file__).resolve().parent
_TU = _HERE / "solve_nonhydro_inlined_single_tu.f90"
_ENTRY = "mo_solve_nonhydro::solve_nh"


def test_solve_nh_binding_compiles(tmp_path: Path):
    """solve_nh -> SDFG -> generated bind(c) binding compiles with gfortran."""
    sdfg = build_sdfg(_TU.read_text(), tmp_path / "sdfg", name="solve_nh", entry=_ENTRY).build()
    sdfg.name = "solve_nh"

    # No leaked ``__``-prefixed args (each would be an invalid Fortran dummy). DaCe's own ``__return_<i>``, a module
    # variable the kernel writes, is renamed in the binding.
    invalid = [a for a in sdfg.arglist() if a.startswith("_") and not a.startswith("__return")]
    assert not invalid, f"SDFG signature carries Fortran-invalid names: {invalid[:5]}"

    # Full TYPE(*) MPI stub (not the constants-only HALO_INLINED_EXTRA_SOURCES --
    # fparser can't parse type(*), but gfortran here can) + ``use mpi`` in mo_mpi
    # resolves the dual-typed real*8/real*4 point-to-point calls without -fallow.
    tu_src = _TU.read_text()
    assert "MODULE mo_mpi\n" in tu_src, "inlined mo_mpi module anchor missing"
    use_mpi_tu = tmp_path / "solve_nh_usempi.f90"
    use_mpi_tu.write_text(tu_src.replace("MODULE mo_mpi\n", "MODULE mo_mpi\n  use mpi\n", 1))
    stub = tmp_path / "_mpi_stub.f90"
    stub.write_text(_MPI_STUB)

    # prelude_sources compile left-to-right before the binding -- stub (module mpi) must precede the TU that uses it.
    lib = build_fortran_library(
        sdfg, out_dir=str(tmp_path / "lib"), prelude_sources=[stub, use_mpi_tu], bind_c_shim=True
    )
    assert Path(lib.so_path).exists(), "binding .so was not produced"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
