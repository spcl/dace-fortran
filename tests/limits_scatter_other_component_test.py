# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A vector subscript may read another component of the record it writes."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg, have_flang

pytestmark = pytest.mark.skipif(not have_flang(), reason="flang-new not available")

SRC = """
module m
  type :: grid
    integer :: idx(3)
    integer :: val(3)
  end type
contains
  subroutine kern(idx, src, out)
    integer, intent(in) :: idx(3), src(3)
    integer, intent(out) :: out(3)
    type(grid) :: s
    s%idx = idx
    s%val = 0
    s%val(s%idx) = src
    out = s%val
  end subroutine
end module
"""


# Reproducer (never remove): the check for ``p(p) = q`` compared whole records and refused QE's h_psi
# (``desc%a(desc%b(..)) = ..``, ExpandVectorSubscriptScatter.cpp)
def test_scatter_indexed_by_another_component(tmp_path: Path) -> None:
    sdfg = build_sdfg(SRC, tmp_path, name="scatter_other_component", entry="m::kern").build()
    out = np.zeros(3, dtype=np.int32, order="F")
    sdfg(
        idx=np.asfortranarray(np.array([3, 1, 2], dtype=np.int32)),
        src=np.asfortranarray(np.array([10, 20, 30], dtype=np.int32)),
        out=out,
    )
    np.testing.assert_array_equal(out, [20, 30, 10])
