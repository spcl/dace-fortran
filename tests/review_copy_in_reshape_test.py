# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A ``v(4,3)`` actual passed to an explicit ``a(3,4)`` renumbers the elements.  ``hlfir-fold-copy-in-out`` rewrites
indices dimension by dimension, so it refuses a mismatch that the constant extents prove."""

import pytest

from tests._util import build_sdfg

_PICK = """
  subroutine pick(a, out)
    real(8), intent(in) :: a(3, 4)
    real(8), intent(inout) :: out(3, 4)
    integer :: i, j
    do j = 1, 4
      do i = 1, 3
        out(i, j) = a(i, j)
      end do
    end do
  end subroutine
"""

_ASSUMED_SHAPE = f"""
module m
  implicit none
contains
{_PICK}
  subroutine forward(w, out)
    real(8), intent(in) :: w(:, :)
    real(8), intent(inout) :: out(3, 4)
    call pick(w, out)
  end subroutine
  subroutine run(c, out)
    real(8), intent(inout) :: c(4, 3), out(3, 4)
    call forward(c, out)
  end subroutine
end module
"""


# Reproducer (never remove): a 4x3 actual read through an a(3,4) dummy got the wrong elements (whole-repo review, bug 31)
def test_reshaping_actual_of_a_copied_dummy_is_refused(tmp_path, capfd):
    """Bug 31: the fold compared the ranks only."""
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(_ASSUMED_SHAPE, tmp_path, name="run", entry="m::run").build()
    assert "differs from the actual's in more than the last dimension" in capfd.readouterr().err
