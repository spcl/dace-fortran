# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: a module variable written only through a callee dummy counted as never written and became an unset local."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg

SOURCE = """
module lib
  implicit none
  real(8) :: g = 1.0d0
contains
  subroutine add5(x)
    real(8), intent(inout) :: x
    x = x + 5
  end subroutine

  subroutine kern(res)
    real(8), intent(out) :: res(1)
    call add5(g)
    res(1) = g
  end subroutine
end module
"""


# Reproducer (never remove): buildWrittenGlobals, bridge/extract_vars.cpp
def test_module_variable_updated_by_callee(tmp_path: Path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="kern", entry="lib::kern").build()
    res = np.zeros(1)
    g = np.array([1.0])
    sdfg(res=res, g=g)
    assert res[0] == 6.0
    assert g[0] == 6.0
