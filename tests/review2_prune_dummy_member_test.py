# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: an ``IF`` reading a POINTER member of a dummy was erased because this module never stores the member."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg

SOURCE = """
module lib
  implicit none
  type inner
    integer :: v
  end type
  type outer
    type(inner), pointer :: q => null()
  end type
end module

subroutine kern(s, flag, res)
  use lib
  implicit none
  type(outer), intent(in) :: s
  integer, intent(in) :: flag
  real(8), intent(inout) :: res(1)
  if (flag > 0) then
    res(1) = res(1) + s%q%v
  end if
end subroutine
"""


# Reproducer (never remove): whole fir.if erased, passes/PruneNeverAllocatedMemberDeref.cpp
def test_read_of_a_callers_pointer_member_survives(tmp_path: Path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="kern").build()
    res = np.array([1.0])
    sdfg(flag=1, res=res, s_q_v=2)
    assert res[0] == 3.0
