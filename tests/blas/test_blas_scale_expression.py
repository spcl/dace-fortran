# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A BLAS scale argument that names no symbol, data scalar or element (an expression) must raise.

Reproducer: ``emit_blas`` used to fall through and declare the argument text as a fresh float64 SDFG symbol, so the
library node scaled by an unbound symbol the caller had to guess instead of the value Fortran computes.
"""

import pytest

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


def test_an_expression_scale_is_refused_by_name(tmp_path):
    with pytest.raises(NotImplementedError, match="dgemv: scalar argument"):
        build_sdfg(SRC, tmp_path / "sdfg", name="probe_gemv_expr").build()
