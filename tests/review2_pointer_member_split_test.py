# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: a POINTER array member of a local record got storage of its own instead of its target's."""

from pathlib import Path

import pytest

from tests._util import build_sdfg

SOURCE = """
subroutine main(x, res)
  implicit none
  type inner
    real(8) :: v
  end type inner
  type holder
    type(inner), pointer :: q(:)
  end type holder
  type(inner), target :: tarr(3)
  type(holder) :: s
  real(8), intent(in) :: x
  real(8), intent(out) :: res(1)
  integer :: i
  do i = 1, 3
    tarr(i)%v = i
  end do
  s%q => tarr
  do i = 1, 3
    s%q(i)%v = s%q(i)%v + x
  end do
  res(1) = tarr(1)%v + tarr(3)%v
end subroutine
"""


# Reproducer (never remove): throughAssociatedPointerMember, passes/FlattenStructs.cpp
def test_access_through_an_associated_pointer_member_is_refused(tmp_path: Path):
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(SOURCE, tmp_path, name="main", entry="main").build()
