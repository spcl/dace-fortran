# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for ``IntegerizePowerExponents``: retypes integer-valued float ``**``
exponents (``base**2.0``) to ``int`` so codegen takes the deterministic
``dace::math::ipow`` path instead of libm ``pow`` -- bit-matching Fortran.

Coverage: a direct pass unit test on a hand-built tasklet, and an e2e test using
array-reference and parenthesised bases.
"""

from pathlib import Path

import dace
import numpy as np

from tests._util import build_sdfg, f2py_compile

# Strict-FP flags for the gfortran reference: no FMA contraction or fast-math reassociation.
_REF_F90FLAGS = "-O0 -fno-fast-math -ffp-contract=off"


def test_pass_retypes_integer_valued_float_exponents():
    """The pass turns ``a ** 2.0`` / ``a ** -3.0`` into ``int``
    exponents and leaves fractional / already-int powers alone."""
    from dace_fortran.integer_power_exponents import IntegerizePowerExponents

    sdfg = dace.SDFG("ipow_pass")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state()
    r = state.add_read("A")
    w = state.add_write("B")
    t = state.add_tasklet("p", {"a"}, {"b"}, "b = (a ** 2.0) + (a ** -3.0) + (a ** 0.5) + (a ** 2)")
    state.add_edge(r, None, t, "a", dace.Memlet("A[0]"))
    state.add_edge(t, "b", w, None, dace.Memlet("B[0]"))

    n = IntegerizePowerExponents().apply_pass(sdfg, {})

    assert n == 2  # the 2.0 and the -3.0; 0.5 and 2 untouched
    code = t.code.as_string
    assert "a ** 2.0" not in code and "a ** 2" in code
    assert "a ** -3" in code
    assert "a ** 0.5" in code  # genuine fractional left alone


_ARR_POW = """
module kern_mod
  implicit none
contains
subroutine kern(n, a, y)
  implicit none
  integer, intent(in) :: n
  real(8), intent(in)  :: a(n)
  real(8), intent(out) :: y(n)
  integer :: jl
  do jl = 1, n
    y(jl) = a(jl)**2.0 + 3.0d0 * a(jl)**3.0
  end do
end subroutine kern
end module kern_mod
"""


def test_array_base_float_power_matches_gfortran(tmp_path: Path):
    """``a(jl)**2.0`` goes through the bridge; the SDFG pass retypes the exponent to ``ipow``, matching gfortran to
    ``rtol=1e-12``."""
    ref = f2py_compile(_ARR_POW, tmp_path / "ref", "ipow_ref", extra_f90flags=_REF_F90FLAGS)
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(_ARR_POW, sdfg_dir, name="kern", entry="kern_mod::kern").build()

    # No libm float pow of an integer-valued exponent should remain in any tasklet.
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.Tasklet):
            assert "** 2.0" not in node.code.as_string
            assert "** 3.0" not in node.code.as_string

    n = 7
    rng = np.random.default_rng(0)
    a = np.asfortranarray(rng.standard_normal(n))
    yr = ref.kern_mod.kern(a)

    ys = np.zeros(n, order="F")
    from dace.data import Scalar

    al = sdfg.arglist()
    nkw = {"n": n if isinstance(al.get("n"), Scalar) else np.array([n], np.int32)}
    sdfg(a=a.copy(order="F"), y=ys, **nkw)

    np.testing.assert_allclose(ys, yr, rtol=1e-12, atol=1e-12)


def test_e2e_parenthesised_base_matches_gfortran(tmp_path: Path):
    """``(t(i) - k)**2.0`` (parenthesised base in a quotient) plus ``s**3.0`` must stay
    numerically identical: bridge build vs gfortran reference."""
    src = """
module pw_mod
  implicit none
contains
subroutine pw(t, k, s, out, n)
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: t(n)
  real(8), intent(in) :: k
  real(8), intent(in) :: s
  real(8), intent(inout) :: out(n)
  integer :: i
  do i = 1, n
    out(i) = 1.0_8 / (t(i) - k)**2.0 + s**3.0
  end do
end subroutine pw
end module pw_mod
"""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir(parents=True, exist_ok=True)

    sdfg = build_sdfg(src, sdfg_dir, name="pw", entry="pw_mod::pw").build()
    sdfg.validate()
    ref = f2py_compile(src, ref_dir, "pw_ref")

    rng = np.random.default_rng(42)
    t = np.asfortranarray(rng.uniform(2.0, 5.0, 16).astype(np.float64))
    k = np.float64(0.5)
    s = np.float64(1.7)
    o_ref = np.zeros(16, dtype=np.float64, order="F")
    o_sdfg = np.zeros(16, dtype=np.float64, order="F")
    ref.pw_mod.pw(t, k, s, o_ref)  # n auto-derived from shape(t)
    sdfg(n=np.int32(16), t=t, k=k, s=s, out=o_sdfg)
    np.testing.assert_array_equal(o_sdfg, o_ref)


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
