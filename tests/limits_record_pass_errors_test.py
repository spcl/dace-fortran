# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limits of the record passes that are errors now: each was a silent wrong result."""

from pathlib import Path

import pytest

from tests._util import build_sdfg

SCALAR_ALLOCATE = """
subroutine main(res)
  implicit none
  type t
    real(8) :: x = 2.0d0
  end type t
  type(t), allocatable :: s
  real(8), intent(out) :: res
  allocate(s)
  res = s%x
  deallocate(s)
end subroutine
"""

DUMMY_SIZE = """
module m
  implicit none
  type t
    real(8), allocatable :: w(:)
  end type t
contains
  subroutine main(a, res)
    type(t), intent(in) :: a(2)
    integer, intent(out) :: res
    res = size(a(1)%w)
  end subroutine
end module
"""


# Reproducer (never remove): ALLOCATE(s) lost the component defaults, passes/FlattenStructs.cpp
def test_allocate_of_a_scalar_record_with_defaults_is_refused(tmp_path: Path, capfd: pytest.CaptureFixture[str]):
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(SCALAR_ALLOCATE, tmp_path, name="main", entry="main").build()
    # The diagnostic of a pass goes to stderr.
    message = capfd.readouterr().err
    assert "the default of component 'x' of variable 's'" in message
    assert "is not applied by ALLOCATE of a scalar record" in message


# Reproducer (never remove): SIZE(a(i)%w) of a dummy was the padded length, passes/FlattenStructs.cpp
def test_size_of_a_member_of_a_dummy_record_array_is_refused(tmp_path: Path, capfd: pytest.CaptureFixture[str]):
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(DUMMY_SIZE, tmp_path, name="main", entry="m::main").build()
    message = capfd.readouterr().err
    assert "member 'w' of a record of dummy 'a' is unsupported as a value" in message


PADDED_LOOP = """
module m
  implicit none
  type t
    real(8), allocatable :: w(:)
  end type t
contains
  subroutine main(a, flat, off, cnt)
    type(t), intent(inout) :: a(2)
    real(8), intent(in) :: flat(5)
    integer, intent(in) :: off(2)
    integer, intent(out) :: cnt(2)
    integer :: i, j
    do i = 1, 2
      do j = 1, size(a(i)%w)
        a(i)%w(j) = {value}
      end do
      cnt(i) = {count}
    end do
  end subroutine
end module
"""

# name -> (what the inner loop assigns, what follows it)
PADDED_LOOPS = {"reads_another_array": ("flat(off(i) + j)", "0"), "variable_used_after": ("0.0d0", "j - 1")}


# Reproducer (never remove): a loop to SIZE(a(i)%w) ran to the longest record and read past `flat`, or left `j` at the
# padded length, passes/FlattenStructs.cpp
@pytest.mark.parametrize("name", PADDED_LOOPS)
def test_a_padded_loop_that_shows_its_length_is_refused(tmp_path: Path, capfd: pytest.CaptureFixture[str], name: str):
    value, count = PADDED_LOOPS[name]
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(PADDED_LOOP.format(value=value, count=count), tmp_path, name="main", entry="m::main").build()
    message = capfd.readouterr().err
    assert "member 'w' of a record of dummy 'a' is unsupported as a value" in message
