# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: a row assigned to a column of the same array is copied in place and reads elements already overwritten."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg

SOURCE = """
subroutine main(a)
  implicit none
  real(8), intent(inout) :: a(3, 3)
  a(:, 2) = a(1, :)
end subroutine
"""


# Reproducer (never remove): overlap test of buildSectionToSectionAssign, bridge/ast/assigns.cpp
def test_row_to_column_of_one_array_reads_the_old_values(tmp_path: Path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="main", entry="main").build()
    a = np.asfortranarray(np.arange(1.0, 10.0).reshape(3, 3))
    expected = a.copy(order="F")
    expected[:, 1] = a[0, :]
    sdfg(a=a)
    np.testing.assert_array_equal(a, expected)
