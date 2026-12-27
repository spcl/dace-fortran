# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: ``COUNT(<mask expression>, DIM=d)`` drops ``DIM`` and counts the whole mask."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg

SOURCE = """
subroutine main(a, res)
  implicit none
  real(8), intent(in) :: a(3, 4)
  integer, intent(inout) :: res(4)
  res = count(a > 0.0d0, dim=1)
end subroutine
"""


# Reproducer (never remove): buildElementalCountLibcall, bridge/ast/elementals.cpp
def test_count_of_a_mask_expression_along_a_dimension(tmp_path: Path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="main", entry="main").build()
    a = np.zeros((3, 4), order="F")
    a[0, :] = 1.0
    a[1, 1] = 1.0
    res = np.full(4, -7, dtype=np.int32)
    sdfg(a=a, res=res)
    np.testing.assert_array_equal(res, [1, 2, 1, 1])
