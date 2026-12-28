# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A conditional rebind of a pointer passed to a POINTER dummy is refused."""

import pytest

from tests._util import build_sdfg

SOURCE = """
module m
contains
  subroutine first(q, y)
    real(8), pointer, intent(in) :: q(:)
    real(8), intent(out) :: y(1)
    y(1) = q(1)
  end subroutine
  subroutine run(p, c, y)
    real(8), pointer, intent(inout) :: p(:)
    integer, intent(in) :: c
    real(8), intent(out) :: y(1)
    real(8), target :: a(3)
    a = 10.0d0
    if (c > 0) p => a
    call first(p, y)
  end subroutine
end module
"""


# Reproducer (never remove): the dominance check of RewritePointerAssigns ran only for a pointer without alias
# declares, so this rebind was applied although `c` may be false.
def test_conditional_rebind_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(SOURCE, tmp_path, name="run", entry="m::run").build()
