# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: ``q(1)%x => v(4:6)`` was rewired to the whole of ``v``."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg

TEMPLATE = """
module lib
  implicit none
  type ptr
    real(8), pointer :: x(:) => null()
  end type
contains
  subroutine kern(v, res)
    real(8), intent(inout), target :: v({shape})
    real(8), intent(out) :: res(1)
    type(ptr) :: q(1)
    integer :: i
    q(1)%x => v({section})
    do i = 1, 3
      q(1)%x(i) = q(1)%x(i) + 100.0d0
    end do
    res(1) = q(1)%x(1)
  end subroutine
end module
"""


# Reproducer (never remove): traceTarget, passes/LiftAosPointerRecords.cpp
def test_part_of_an_array_is_refused(tmp_path: Path):
    source = TEMPLATE.format(shape="6", section="4:6")
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(source, tmp_path, name="kern", entry="lib::kern").build()


# Reproducer (never remove): isWholeSection, passes/LiftAosPointerRecords.cpp
@pytest.mark.parametrize("shape", [":", "3"])
def test_whole_array_section_is_accepted(tmp_path: Path, shape: str):
    source = TEMPLATE.format(shape=shape, section=":")
    sdfg = build_sdfg(source, tmp_path, name="kern", entry="lib::kern").build()
    v = np.arange(1.0, 4.0)
    res = np.zeros(1)
    sdfg(v=v, res=res)
    assert res[0] == 101.0
    np.testing.assert_array_equal(v, [101, 102, 103])
