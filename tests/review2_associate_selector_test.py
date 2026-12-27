# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: deconstruct_associations: an expression selector lost its parentheses, a section selector was off by one."""

import subprocess
from pathlib import Path

import pytest

from dace_fortran.fparser_inliner import inline_to_single_tu


def _run(tmp_path: Path, tag: str, *sources: str) -> list[str]:
    """gfortran-compile ``sources`` in order, run the program, return its output tokens."""
    work = tmp_path / tag
    work.mkdir()
    files = []
    for i, text in enumerate(sources):
        files.append(work / f"s{i}.F90")
        files[-1].write_text(text)
    subprocess.check_call(["gfortran", "-ffree-line-length-none", *map(str, files), "-o", "a.out"], cwd=work)
    return subprocess.check_output([str(work / "a.out")], text=True).split()


def _check(tmp_path: Path, lib: str, main: str, **options) -> None:
    """The single TU computes what the source computes."""
    tu = inline_to_single_tu({"m.f90": lib}, "m::kern", out_dir=tmp_path, **options)
    assert _run(tmp_path, "new", tu.read_text(), main) == _run(tmp_path, "ref", lib, main)


EXPRESSION_SELECTOR_KEEPS_PARENTHESES_LIB = """
module m
  implicit none
contains
  subroutine kern(b, c, y)
    real(8), intent(in) :: b, c
    real(8), intent(out) :: y
    associate (s => b + c)
      y = 2d0*s
    end associate
  end subroutine kern
end module m
"""

EXPRESSION_SELECTOR_KEEPS_PARENTHESES_MAIN = """
program p
  use m
  implicit none
  real(8) :: y
  call kern(10d0, 100d0, y)
  print *, y
end program p
"""


# Reproducer (never remove): deconstruct_associations
def test_expression_selector_keeps_parentheses(tmp_path: Path):
    _check(tmp_path, EXPRESSION_SELECTOR_KEEPS_PARENTHESES_LIB, EXPRESSION_SELECTOR_KEEPS_PARENTHESES_MAIN)


SECTION_SELECTOR_FIRST_ELEMENT_LIB = """
module m
  implicit none
contains
  subroutine kern(a, z)
    real(8), intent(in) :: a(5)
    real(8), intent(out) :: z
    associate (v => a(2:5))
      z = v(1)
    end associate
  end subroutine kern
end module m
"""

SECTION_SELECTOR_FIRST_ELEMENT_MAIN = """
program p
  use m
  implicit none
  real(8) :: a(5) = [1d0,2d0,3d0,4d0,5d0], z
  call kern(a, z)
  print *, z
end program p
"""


# Reproducer (never remove): deconstruct_associations
def test_section_selector_first_element(tmp_path: Path):
    _check(tmp_path, SECTION_SELECTOR_FIRST_ELEMENT_LIB, SECTION_SELECTOR_FIRST_ELEMENT_MAIN)


SECTION_BOUNDS_AND_STRIDES_LIB = """
module m
  implicit none
contains
  subroutine kern(n, a, z)
    integer, intent(in) :: n
    real(8), intent(in) :: a(0:n)
    real(8), intent(out) :: z(5)
    real(8), allocatable :: w(:)
    integer :: i
    allocate (w(-2:2))
    do i = -2, 2
      w(i) = 10d0*i
    end do
    associate (v => a(:), s => a(1::2), t => a(2:6), u => w(:))
      z(1) = v(1)
      z(2) = s(2)
      z(3) = sum(t(2:4))
      z(4) = u(1)
      z(5) = sum(s(1:2))
    end associate
  end subroutine kern
end module m
"""

SECTION_BOUNDS_AND_STRIDES_MAIN = """
program p
  use m
  implicit none
  real(8) :: a(0:6) = [1d0,2d0,3d0,4d0,5d0,6d0,7d0], z(5)
  call kern(6, a, z)
  print *, z
end program p
"""


def test_section_selector_bounds_and_strides(tmp_path: Path):
    _check(tmp_path, SECTION_BOUNDS_AND_STRIDES_LIB, SECTION_BOUNDS_AND_STRIDES_MAIN)


SELECTOR_SUBSCRIPT_IS_ASSIGNED = """
module m
  implicit none
contains
  subroutine kern(a, i, z)
    real(8), intent(in) :: a(5)
    integer, intent(inout) :: i
    real(8), intent(out) :: z
    associate (v => a(i))
      i = i + 1
      z = v
    end associate
  end subroutine kern
end module m
"""


def test_selector_subscript_assigned_in_the_construct_is_refused(tmp_path: Path):
    with pytest.raises(NotImplementedError, match=r"ASSOCIATE .*assigns `i`"):
        inline_to_single_tu({"m.f90": SELECTOR_SUBSCRIPT_IS_ASSIGNED}, "m::kern", out_dir=tmp_path)
