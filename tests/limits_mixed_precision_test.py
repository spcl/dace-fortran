# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""REAL(4) operands converted to REAL(8) are combined in REAL(8)."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg, have_flang

pytestmark = pytest.mark.skipif(not have_flang(), reason="flang-new not available")

SRC = """
subroutine kern(s, t, x, y)
  real(4), intent(in) :: s, t
  real(8), intent(in) :: x
  real(8), intent(out) :: y(5)
  y(1) = dble(s) * dble(t)
  y(2) = dble(s) + 0.1d0 * t
  y(3) = x * (s * t)
  y(4) = 0.0d0
  if (dble(s) * dble(t) > x) y(4) = 1.0d0
  y(5) = real(x, 4)
end subroutine
"""


# Reproducer (never remove): a REAL(4) value widened to REAL(8) was printed as ``float32(s)``, so the product of two was
# taken in single precision (castForConvert, bridge/ast/expressions.cpp)
def test_widened_operands_multiply_in_double_precision(tmp_path: Path) -> None:
    s, t = np.float32(0.1), np.float32(0.3)
    product = np.float64(s) * np.float64(t)
    # Between the product in double and in single precision, so the comparison tells them apart.
    x = (product + np.float64(s * t)) / 2
    y = np.zeros(5, order="F")
    build_sdfg(SRC, tmp_path, name="mixed_precision", entry="kern").build()(s=s, t=t, x=x, y=y)
    expected = [product, np.float64(s) + 0.1 * np.float64(t), x * np.float64(s * t), float(product > x), np.float32(x)]
    np.testing.assert_array_equal(y, expected)
    assert product != np.float64(s * t)
