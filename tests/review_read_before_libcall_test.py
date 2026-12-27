# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``y = w`` reads ``w`` before a following library call writes it."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg

# w = [1, 2, 3, 4] column by column before the call, a = [5, 6, 7, 8]
CALLS = {
    "transpose": ("w = transpose(a)", [[5.0, 6.0], [7.0, 8.0]]),
    "matmul": ("w = matmul(a, a)", [[67.0, 91.0], [78.0, 106.0]]),
    "merge": ("w = merge(a, y, m)", [[1.0, 7.0], [2.0, 8.0]]),
    "sum": ("w(:, 1) = sum(a, dim=1)", [[11.0, 3.0], [15.0, 4.0]]),
}


@pytest.mark.parametrize("call", CALLS)
def test_copy_reads_the_value_before_the_library_call(tmp_path: Path, call):
    """Reproducer (never remove): the call wrote the access node the copy read from, so ``y`` got the new value."""
    statement, expected = CALLS[call]
    src = f"""
subroutine probe_{call}(a, w, y)
  double precision, intent(in) :: a(2, 2)
  double precision, intent(inout) :: w(2, 2), y(2, 2)
  logical :: m(2, 2)
  m = a > 6d0
  y = w
  {statement}
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name=f"probe_{call}").build()
    a = np.asfortranarray([[5.0, 7.0], [6.0, 8.0]])
    w, y = np.asfortranarray([[1.0, 3.0], [2.0, 4.0]]), np.zeros((2, 2), order="F")
    sdfg(a=a, w=w, y=y)
    assert y.tolist() == [[1.0, 3.0], [2.0, 4.0]]
    assert w.tolist() == expected
