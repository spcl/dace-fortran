# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: one pointer on two local records read the last one at every access."""

from pathlib import Path

import pytest

from tests._util import build_sdfg

SOURCE = """
subroutine main(x, res)
  implicit none
  type inner
    real(8) :: v
  end type inner
  type(inner), target :: a, b
  type(inner), pointer :: p
  real(8), intent(in) :: x
  real(8), intent(out) :: res(2)
  a%v = x
  b%v = 2 * x
  p => a
  res(1) = p%v
  p => b
  res(2) = p%v
end subroutine
"""


# Reproducer (never remove): sharesPointerWithAnotherTarget, passes/FlattenStructs.cpp
def test_pointer_on_two_records_is_refused(tmp_path: Path):
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(SOURCE, tmp_path, name="main", entry="main").build()
