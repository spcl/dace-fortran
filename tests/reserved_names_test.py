# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Sympy-collision rename pass -- direct coverage.

The bridge renames Fortran identifiers matching a sympy module-level
``LazyFunction`` attribute (``test``, ``doctest``) to ``program_<name>``; without
it, any interstate-edge expression mentioning the array crashes sympy with
``SympifyError: cannot sympify object of type LazyFunction``.
"""

from pathlib import Path

import numpy as np

from dace_fortran.bindings.frozen_signature import FrozenArgKind
from tests._util import build_sdfg


def _build(src: str, tmp: Path, name: str = "main", entry: str | None = None):
    sdfg_dir = tmp / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    return build_sdfg(src, sdfg_dir, name=name, entry=entry).build()


def test_reserved_name_test_as_local_array(tmp_path: Path):
    """Local array named ``test``  --  the indexed-load case that
    triggered the original ``LazyFunction`` SympifyError."""
    src = """
subroutine main(d)
  double precision d(4)
  integer test(3, 3, 3)
  integer indices(3, 3, 3)
  indices(1, 1, 1) = 2
  indices(1, 1, 2) = 3
  indices(1, 1, 3) = 1
  test(indices(1, 1, 1), indices(1, 1, 2), indices(1, 1, 3)) = 2
  d(test(2, 3, 1)) = 5.5
end subroutine main
"""
    sdfg = _build(src, tmp_path)
    a = np.full([4], 42, order="F", dtype=np.float64)
    sdfg(d=a)
    assert np.allclose(a, [42, 5.5, 42, 42])


def test_reserved_name_doctest_as_local_array(tmp_path: Path):
    """Same as above but for ``doctest`` (the other sympy ``LazyFunction`` collision)
    -- the rename map must cover the full reserved set."""
    src = """
subroutine main(d)
  double precision d(4)
  integer doctest(3, 3)
  doctest(1, 1) = 2
  doctest(2, 3) = 3
  d(doctest(1, 1)) = 5.5
  d(doctest(2, 3)) = 7.5
end subroutine main
"""
    sdfg = _build(src, tmp_path)
    a = np.full([4], 42, order="F", dtype=np.float64)
    sdfg(d=a)
    assert np.allclose(a, [42, 5.5, 7.5, 42])


def test_reserved_name_is_renamed_in_sdfg(tmp_path: Path):
    """The SDFG advertises ``program_test`` and the builder records the
    ``test -> program_test`` mapping for the binding emitter."""
    src = """
subroutine main(d)
  double precision d(2)
  integer test(2)
  test(1) = 1
  test(2) = 2
  d(1) = test(1)
  d(2) = test(2)
end subroutine main
"""
    from tests._util import build_sdfg as _bs

    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    builder = _bs(src, sdfg_dir, name="main")
    sdfg = builder.build()

    assert "program_test" in sdfg.arrays
    assert "test" not in sdfg.arrays
    assert builder.dace_name_map.get("test") == "program_test"


def test_reserved_name_test_as_dummy_argument(tmp_path: Path):
    """``test`` as a dummy argument -- exercises the SDFG signature + FrozenSignature.
    The SDFG kwarg uses the renamed ``program_test``; FrozenSignature maps it back
    to the original ``test`` for the binding wrapper."""
    src = """
subroutine main(d, test)
  double precision, intent(inout) :: d(2)
  integer, intent(in) :: test(2)
  d(1) = test(1)
  d(2) = test(2)
end subroutine main
"""
    from tests._util import build_sdfg as _bs

    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    builder = _bs(src, sdfg_dir, name="main")
    sdfg = builder.build()

    # SDFG-internal name renamed; user-facing Fortran name preserved on the FrozenSignature.
    assert "program_test" in sdfg.arrays
    fs = sdfg._frozen_signature
    test_arg = next((a for a in fs.args if a.fortran_name == "test"), None)
    assert test_arg is not None, f"no 'test' arg in FrozenSignature: {[a.fortran_name for a in fs.args]}"
    assert test_arg.sdfg_name == "program_test"

    # Numerical: pass via the SDFG-internal kwarg, verify data flows through the renamed identifier.
    d = np.zeros(2, dtype=np.float64)
    test_arr = np.array([7, 9], dtype=np.int32)
    sdfg(d=d, program_test=test_arr)
    assert np.allclose(d, [7.0, 9.0])


def test_reserved_name_binding_wrapper_emits(tmp_path: Path):
    """The binding emitter consumes the renamed FrozenSignature and produces a
    wrapper file -- the surface downstream Fortran callers see; without it the
    SDFG side is fixed but the binding side stays broken."""
    from dace_fortran.bindings import emit_bindings
    from dace_fortran.bindings.flatten_plan import FlattenPlan
    from dace_fortran.bindings.fortran_interface import OriginalArg, OriginalInterface
    from dace_fortran.bindings.frozen_signature import FrozenArg, FrozenSignature

    fs = FrozenSignature(
        entry="main",
        mangled="_QPmain",
        args=(
            FrozenArg(
                fortran_name="d",
                sdfg_name="d",
                kind=FrozenArgKind.ARRAY,
                dtype="float64",
                rank=1,
                shape=("2",),
                intent="inout",
            ),
            FrozenArg(
                fortran_name="test",
                sdfg_name="program_test",
                kind=FrozenArgKind.ARRAY,
                dtype="int32",
                rank=1,
                shape=("2",),
                intent="in",
            ),
        ),
        free_symbols=(),
    )
    iface = OriginalInterface(
        entry="main",
        args=(
            OriginalArg(name="d", fortran_type="real(c_double)", rank=1, intent="inout"),
            OriginalArg(name="test", fortran_type="integer(c_int)", rank=1, intent="in"),
        ),
    )
    plan = FlattenPlan(entries=())
    out = tmp_path / "main_bindings.f90"
    emit_bindings(fs, iface, plan, str(out))
    text = out.read_text()
    # Wrapper exposes the original ``test`` to the caller; renamed ``program_test`` is the bind(C) param to the SDFG.
    assert "test" in text
    assert "program_test" in text


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
