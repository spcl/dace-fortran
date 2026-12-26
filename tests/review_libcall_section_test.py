# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A library call reads the elements of a section operand, not those of the whole array."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg

# a(0:2, 0:2) holds 1..9 column by column, g(0:4) = [9, 1, 5, 3, 7]
# x = [1, 2, 3, 4, 5], y = [10, 20, 30, 40, 50], z(0:4) = [1, 2, 3, 4, 5], m = [true, false, true, false, true]
CASES = {
    "merge_sections": ("r(1:3) = merge(x(2:4), y(1:3), m(1:3))", [2.0, 20.0, 4.0, 0.0]),
    "merge_into_section": ("r(2:4) = merge(x(1:3), y(1:3), m(1:3))", [0.0, 1.0, 20.0, 3.0]),
    "merge_scalar_operand": ("r(2:4) = merge(x(3:5), s, m(1:3))", [0.0, 3.0, 7.0, 5.0]),
    "merge_lower_bound": ("r(1:3) = merge(z(1:3), y(3:5), m(2:4))", [30.0, 3.0, 50.0, 0.0]),
    "dot_product_lower_bound": ("s = dot_product(z(1:3), x(1:3))", 20.0),
    "cshift_lower_bound": ("r(1:3) = cshift(z(1:3), 1)", [3.0, 4.0, 2.0, 0.0]),
    "cshift_in_expression": ("r(1:3) = 2d0 * cshift(x(2:4), 1)", [6.0, 8.0, 4.0, 0.0]),
    "spread_section": ("t = spread(x(2:3), 1, 2)", [[2.0, 3.0], [2.0, 3.0]]),
    "norm2_section": ("s = norm2(x(3:4))", 5.0),
    "matmul_lower_bound": ("t = matmul(a(1:2, 1:2), a(0:1, 0:1))", [[21.0, 60.0], [24.0, 69.0]]),
    "transpose_lower_bound": ("t = transpose(a(1:2, 0:1))", [[2.0, 3.0], [5.0, 6.0]]),
    "minloc_lower_bound": ("p = minloc(g(1:3))", 1),
    "maxloc_lower_bound": ("p = maxloc(g(1:3))", 2),
}


@pytest.mark.parametrize("case", CASES)
def test_library_call_reads_its_section(tmp_path: Path, case):
    """Reproducer (never remove): MERGE, SPREAD, NORM2 and nested calls read the whole array for a section, and a
    section of an array with a lower bound other than 1 started one element off."""
    statement, expected = CASES[case]
    src = f"""
subroutine probe_{case}(x, y, z, a, g, k, r, t, s, p)
  double precision, intent(in) :: x(5), y(5), z(0:4), a(0:2, 0:2), g(0:4)
  integer, intent(in) :: k(5)
  double precision, intent(inout) :: r(4), t(2, 2), s
  integer, intent(inout) :: p(1)
  logical :: m(5)
  m = k > 0
  {statement}
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name=f"probe_{case}").build()
    x = np.arange(1.0, 6.0)
    out = {"r": np.zeros(4), "t": np.zeros((2, 2), order="F"), "s": np.full(1, 7.0), "p": np.zeros(1, np.int32)}
    a = np.arange(1.0, 10.0).reshape(3, 3, order="F").copy(order="F")
    g = np.array([9.0, 1.0, 5.0, 3.0, 7.0])
    sdfg(x=x, y=10 * x, z=x.copy(), a=a, g=g, k=np.array([1, 0, 1, 0, 1], np.int32), **out)
    name = statement.split(" = ")[0].split("(")[0]
    np.testing.assert_allclose(out[name].squeeze(), expected)
