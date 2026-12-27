# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: ``%im`` of a member of a record array made the bridge emit invalid IR."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg

SOURCE = """
subroutine main(res)
  implicit none
  type t
    complex(8) :: z(2)
  end type t
  type(t) :: a(3)
  real(8), intent(out) :: res(1)
  a(2)%z(1) = (1.0d0, 7.0d0)
  res(1) = a(2)%z(1)%im
end subroutine
"""


# Reproducer (never remove): complex_part dropped, passes/FlattenStructs.cpp
def test_imaginary_part_of_a_member(tmp_path: Path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="main", entry="main").build()
    res = np.zeros(1)
    sdfg(res=res)
    assert res[0] == 7.0
