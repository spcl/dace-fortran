# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: whole-array targets with a lower bound other than 1 are written by 1-based position."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg

ELEMENTAL = """
subroutine main(x, y)
  implicit none
  real(8), intent(in) :: x(0:3)
  real(8), intent(inout) :: y(0:3)
  y = 2.0d0 * x
end subroutine
"""

FILL = """
subroutine main(y)
  implicit none
  real(8), intent(inout) :: y(0:3)
  y = 1.5d0
end subroutine
"""

SECTION = """
subroutine main(x, y)
  implicit none
  real(8), intent(in) :: x(4)
  real(8), intent(inout) :: y(0:2)
  y = x(2:4)
end subroutine
"""


CONSTRUCTOR = """
subroutine main(x, y)
  implicit none
  real(8), intent(in) :: x
  real(8), intent(inout) :: y(0:2)
  y = (/ x, 2.0d0 * x, 3.0d0 * x /)
end subroutine
"""

MEMBER = """
module types
  implicit none
  type t
    real(8) :: v(0:3)
  end type
end module

subroutine main(x, y)
  use types
  implicit none
  real(8), intent(in) :: x(4)
  real(8), intent(inout) :: y(4)
  type(t) :: s
  s%v = 2.0d0 * x
  y = s%v
end subroutine
"""


# Reproducer (never remove): buildElementalAssign, bridge/ast/control_flow.cpp
def test_elemental_assign_to_a_zero_based_array(tmp_path: Path):
    sdfg = build_sdfg(ELEMENTAL, tmp_path, name="main", entry="main").build()
    x, y = np.arange(1.0, 5.0), np.zeros(4)
    sdfg(x=x, y=y)
    np.testing.assert_array_equal(y, 2.0 * x)


# Reproducer (never remove): buildWholeArrayScalarBroadcast, bridge/ast/assigns.cpp
def test_scalar_fill_of_a_zero_based_array(tmp_path: Path):
    sdfg = build_sdfg(FILL, tmp_path, name="main", entry="main").build()
    y = np.zeros(4)
    sdfg(y=y)
    np.testing.assert_array_equal(y, np.full(4, 1.5))


# Reproducer (never remove): buildSectionToSectionAssign, bridge/ast/assigns.cpp
def test_section_into_a_zero_based_array(tmp_path: Path):
    sdfg = build_sdfg(SECTION, tmp_path, name="main", entry="main").build()
    x, y = np.arange(1.0, 5.0), np.zeros(3)
    sdfg(x=x, y=y)
    np.testing.assert_array_equal(y, x[1:])


# Reproducer (never remove): array constructor into a zero-based array, bridge/ast/dispatch.cpp
def test_constructor_into_a_zero_based_array(tmp_path: Path):
    sdfg = build_sdfg(CONSTRUCTOR, tmp_path, name="main", entry="main").build()
    y = np.zeros(3)
    sdfg(x=2.0, y=y)
    np.testing.assert_array_equal(y, [2.0, 4.0, 6.0])


# Reproducer (never remove): lower bound of a flattened member, rootLowerBound, bridge/ast/expressions.cpp
def test_elemental_assign_to_a_zero_based_member(tmp_path: Path):
    sdfg = build_sdfg(MEMBER, tmp_path, name="main", entry="main").build()
    x, y = np.arange(1.0, 5.0), np.zeros(4)
    sdfg(x=x, y=y)
    np.testing.assert_array_equal(y, 2.0 * x)
