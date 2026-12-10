# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An expression BLAS scale must scale by the value Fortran computes, never by a fresh unbound symbol.

Reproducer history: ``emit_blas`` used to fall through and declare the argument text as a fresh float64
SDFG symbol, so the library node scaled by a symbol the caller had to guess instead of the value Fortran
computes.  The frontend now materialises ``2.0d0 * s`` as an ``hlfir.associate`` temporary, which the bridge
hands to the emitter as a data element: the emitter stages it on the BLAS state's inbound interstate edge.
Refusing the expression (what this test used to pin) would forbid that correct handling, so the pin is now
the invariant that broke in the first place -- every symbol the scale names is bound before the call -- plus
the numerics.
"""

import numpy as np
from dace.libraries.blas.nodes.gemv import Gemv

from tests._util import build_sdfg

SRC = """
subroutine probe_gemv_expr(A, x, y, s, n)
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: A(n,n), x(n), s
  real(8), intent(inout) :: y(n)
  call dgemv('N', n, n, 2.0d0 * s, A, n, x, 1, 0.0d0, y, 1)
end subroutine probe_gemv_expr
"""


def _gemv(sdfg):
    (node,) = [n for st in sdfg.states() for n in st.nodes() if isinstance(n, Gemv)]
    return node


def _assigned_symbols(sdfg):
    return {sym for edge in sdfg.all_interstate_edges() for sym in edge.data.assignments}


def test_an_expression_scale_names_only_bound_symbols(tmp_path):
    """Every symbol the scale names is assigned before the call; none is a fresh unbound symbol."""
    sdfg = build_sdfg(SRC, tmp_path / "sdfg", name="probe_gemv_expr").build()
    unbound = {str(s) for s in getattr(_gemv(sdfg).alpha, "free_symbols", set())} - _assigned_symbols(sdfg)
    assert not unbound, f"unbound symbol(s) in the BLAS scale: {sorted(unbound)}"


def test_an_expression_scale_scales_by_the_computed_value(tmp_path):
    """``y == (2*s)*A@x``: the bound symbol carries the value Fortran computes."""
    sdfg = build_sdfg(SRC, tmp_path / "sdfg", name="probe_gemv_expr").build()
    rng = np.random.default_rng(0)
    n, s = 5, 0.375
    A = np.asfortranarray(rng.random((n, n)))
    x = np.asfortranarray(rng.random(n))
    y = np.zeros(n, dtype=np.float64)
    sdfg(a=A, x=x, y=y, s=s, n=n)  # Fortran descriptors register lowercase
    np.testing.assert_allclose(y, 2.0 * s * (A @ x), rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
