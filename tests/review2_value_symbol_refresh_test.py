# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A section extent read from an array element follows the element's current value."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg

I4 = np.int32
BODIES = {
    # the extent sits in a memlet subset
    "sum": "s = sum(f_in)",
    # the extent is a loop bound only
    "loop": """s = 0d0
    do i = 1, size(f_in, 1)
      s = s + f_in(i, 1) + f_in(i, 2)
    end do""",
}
# declaration of ngk, values at entry; ngk(1) == 2 in both
BOUNDS = {"lower_bound_0": ("ngk(0:2)", [4, 2, 2]), "lower_bound_1": ("ngk(2)", [2, 2])}


@pytest.mark.parametrize("flag", [0, 1])
@pytest.mark.parametrize("bounds", BOUNDS)
@pytest.mark.parametrize("body", BODIES)
def test_section_extent_from_an_element_written_before_the_call(tmp_path: Path, body, bounds, flag):
    """Reproducer (never remove): the refresh of the value symbol read ``arr(lb=1)`` whatever the lower bound, and a
    state that holds the symbol only in a loop bound was not refreshed at all."""
    declaration, values = BOUNDS[bounds]
    src = f"""module m
  integer :: {declaration}
contains
  subroutine colsum(f_in, s)
    real(8) :: f_in(:, :)
    real(8), intent(out) :: s
    integer :: i
    {BODIES[body]}
  end subroutine
end module
subroutine top(flag, a, j, s)
  use m
  logical, intent(in) :: flag
  integer, intent(in) :: j
  real(8), intent(inout) :: a(4, 3)
  real(8), intent(out) :: s
  if (flag) ngk(1) = 3
  call colsum(a(1:ngk(1), j:3), s)
end subroutine"""
    sdfg = build_sdfg(src, tmp_path, name="top", entry="top").build()
    a, s = np.array(np.arange(1.0, 13.0).reshape(4, 3, order="F"), order="F"), np.zeros(1)
    sdfg(flag=I4(flag), a=a, j=I4(2), s=s, ngk=np.array(values, np.int32))
    assert s[0] == a[: 3 if flag else 2, 1:3].sum()
