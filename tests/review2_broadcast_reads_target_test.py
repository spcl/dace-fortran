# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: a scalar right side that reads the target is evaluated again for every element written."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg

SECTION = """
subroutine main(a)
  implicit none
  real(8), intent(inout) :: a(4)
  a(:) = a(1) * 2.0d0
end subroutine
"""

WHOLE = """
subroutine main(a)
  implicit none
  real(8), intent(inout) :: a(4)
  a = a(1) + 1.0d0
end subroutine
"""


ALLOCATABLE = """
subroutine main(a)
  implicit none
  real(8), intent(inout) :: a(4)
  real(8), allocatable :: w(:)
  allocate(w(4))
  w = a
  w = w(1) * 2.0d0
  a = w
end subroutine
"""


# Reproducer (never remove): mustEvaluateOnce, passes/LiftReductionOperands.cpp
def test_section_fill_reads_its_scalar_once(tmp_path: Path):
    sdfg = build_sdfg(SECTION, tmp_path, name="main", entry="main").build()
    a = np.array([3.0, 0.0, 0.0, 0.0])
    sdfg(a=a)
    np.testing.assert_array_equal(a, np.full(4, 6.0))


# Reproducer (never remove): mustEvaluateOnce, passes/LiftReductionOperands.cpp
def test_whole_array_fill_reads_its_scalar_once(tmp_path: Path):
    sdfg = build_sdfg(WHOLE, tmp_path, name="main", entry="main").build()
    a = np.array([3.0, 0.0, 0.0, 0.0])
    sdfg(a=a)
    np.testing.assert_array_equal(a, np.full(4, 4.0))


# Reproducer (never remove): no loop to read the element in, passes/LiftReductionOperands.cpp
def test_allocatable_fill_from_its_own_element(tmp_path: Path):
    sdfg = build_sdfg(ALLOCATABLE, tmp_path, name="main", entry="main").build()
    a = np.array([3.0, 0.0, 0.0, 0.0])
    sdfg(a=a)
    np.testing.assert_array_equal(a, np.full(4, 6.0))
