# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A time-level index written under a run-time condition is refused."""

import pytest

from tests._util import build_sdfg

SOURCE = """
module m
  implicit none
  type s_t
    real(8) :: w(3)
  end type
  type p_t
    type(s_t), allocatable :: prog(:)
  end type
contains
  subroutine run(p, nnow, nnew, flag)
    type(p_t), intent(inout) :: p
    integer, intent(in) :: nnow, nnew, flag
    integer :: nvar, jstep
    do jstep = 1, 2
      nvar = nnow
      if (flag > 0) nvar = nnew
      p%prog(nvar)%w(1) = p%prog(nnow)%w(1) + 1.0d0
    end do
  end subroutine
end module
"""


# Reproducer (never remove): EliminateDoubleBufferToggle cloned the `if` while unrolling and kept the value `nvar` had
# before it, so the store went to prog(nnow).
def test_conditional_time_level_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(SOURCE, tmp_path, name="run", entry="m::run").build()
