# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: a scalar source read from the scatter target was read again after the target changed."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg, f2py_compile, have_flang

pytestmark = pytest.mark.skipif(not have_flang(), reason="flang-new not available")

SRC = """
module m
  implicit none
contains
  subroutine kern(idx, a)
    integer, intent(in) :: idx(3)
    real(8), intent(inout) :: a(3)
    a(idx) = 2*a(3)
  end subroutine
end module
"""


# Reproducer (never remove): the first iteration doubled a(3) and the others doubled it again,
# passes/ExpandVectorSubscriptScatter.cpp
def test_a_scalar_source_in_the_target_is_read_once(tmp_path: Path) -> None:
    idx = np.array([3, 1, 2], dtype=np.int32, order="F")
    expected = np.array([1.0, 2.0, 3.0], order="F")
    f2py_compile(SRC, tmp_path / "ref", "ref_scatter_scalar").m.kern(idx, expected)

    sdfg = build_sdfg(SRC, tmp_path, name="scatter_scalar_source", entry="m::kern").build()
    a = np.array([1.0, 2.0, 3.0], order="F")
    sdfg(idx=idx, a=a)
    np.testing.assert_array_equal(a, expected)
