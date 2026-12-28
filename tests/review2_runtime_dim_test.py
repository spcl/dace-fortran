# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A ``DIM`` of ``COUNT`` or ``CSHIFT`` known only at run time is an error: it was dropped."""

from pathlib import Path

import pytest

from tests._util import build_sdfg

COUNT = """
subroutine main(a, d, res)
  implicit none
  real(8), intent(in) :: a(3, 3)
  integer, intent(in) :: d
  integer, intent(inout) :: res(3)
  logical :: m(3, 3)
  m = a > 0.0d0
  res = count(m, dim=d)
end subroutine
"""

SHIFT = """
subroutine main(a, d, b)
  implicit none
  real(8), intent(in) :: a(3, 3)
  integer, intent(in) :: d
  real(8), intent(inout) :: b(3, 3)
  b = cshift(a, 1, dim=d)
end subroutine
"""


# Reproducer (never remove): is_count branch of buildLibCallNode, bridge/ast/assigns.cpp
def test_count_with_a_run_time_dim_is_refused(tmp_path: Path):
    with pytest.raises(RuntimeError, match="COUNT of 'm': a DIM known only at run time"):
        build_sdfg(COUNT, tmp_path, name="main", entry="main").build()


# Reproducer (never remove): is_cshift branch of buildLibCallNode, bridge/ast/assigns.cpp
def test_cshift_with_a_run_time_dim_is_refused(tmp_path: Path):
    with pytest.raises(RuntimeError, match="CSHIFT of 'a': a DIM known only at run time"):
        build_sdfg(SHIFT, tmp_path, name="main", entry="main").build()
