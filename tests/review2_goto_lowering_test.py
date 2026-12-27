# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: deconstruct_goto_statements: the guard was ANDed without parentheses, ``exit`` bound to the new ``DO WHILE``."""

import subprocess
from pathlib import Path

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


FORWARD_GOTO_OVER_AN_OR_CONDITION_LIB = """
module m
  implicit none
contains
  subroutine kern(n, a, b, x)
    integer, intent(in) :: n
    logical, intent(in) :: a, b
    integer, intent(inout) :: x
    if (n > 0) goto 30
    if (a .or. b) x = x + 1
30  continue
  end subroutine kern
end module m
"""

FORWARD_GOTO_OVER_AN_OR_CONDITION_MAIN = """
program p
  use m
  implicit none
  integer :: x = 0
  call kern(1, .false., .true., x)
  print *, x
end program p
"""


# Reproducer (never remove): deconstruct_goto_statements
def test_forward_goto_over_an_or_condition(tmp_path: Path):
    _check(tmp_path, FORWARD_GOTO_OVER_AN_OR_CONDITION_LIB, FORWARD_GOTO_OVER_AN_OR_CONDITION_MAIN)


EXIT_NEXT_TO_BACKWARD_GOTO_LIB = """
module m
  implicit none
contains
  subroutine kern(k)
    integer, intent(inout) :: k
    integer :: i
    do i = 1, 100
10    continue
      k = k + 1
      if (k >= 5) exit
      if (k < 3) goto 10
    end do
  end subroutine kern
end module m
"""

EXIT_NEXT_TO_BACKWARD_GOTO_MAIN = """
program p
  use m
  implicit none
  integer :: k = 0
  call kern(k)
  print *, k
end program p
"""


# Reproducer (never remove): deconstruct_goto_statements
def test_exit_next_to_backward_goto(tmp_path: Path):
    _check(tmp_path, EXIT_NEXT_TO_BACKWARD_GOTO_LIB, EXIT_NEXT_TO_BACKWARD_GOTO_MAIN)


GOTO_INSIDE_A_CASE_LIB = """
module m
  implicit none
contains
  subroutine kern(n, x)
    integer, intent(in) :: n
    integer, intent(inout) :: x
    select case (n)
    case (1)
      if (x > 0) goto 30
      x = x + 1
    case (2)
      x = x + 2
    end select
    x = x + 10
30  continue
  end subroutine kern
end module m
"""

GOTO_INSIDE_A_CASE_MAIN = """
program p
  use m
  implicit none
  integer :: x, y, z
  x = 0
  y = 5
  z = 0
  call kern(1, x)
  call kern(1, y)
  call kern(2, z)
  print *, x, y, z
end program p
"""


def test_goto_inside_a_case(tmp_path: Path):
    _check(tmp_path, GOTO_INSIDE_A_CASE_LIB, GOTO_INSIDE_A_CASE_MAIN)


CYCLE_AND_ELEVEN_LABELS_LIB = """
module m
  implicit none
contains
  subroutine kern(k)
    integer, intent(inout) :: k
    integer :: i
    do i = 1, 3
1     continue
      k = k + 1
      if (mod(k, 3) /= 0) goto 1
      if (i == 2) cycle
10    continue
      k = k + 100
      if (mod(k, 200) > 100) goto 10
    end do
  end subroutine kern
end module m
"""

CYCLE_AND_ELEVEN_LABELS_MAIN = """
program p
  use m
  implicit none
  integer :: k = 0
  call kern(k)
  print *, k
end program p
"""


def test_cycle_next_to_backward_gotos_with_labels_1_and_10(tmp_path: Path):
    _check(tmp_path, CYCLE_AND_ELEVEN_LABELS_LIB, CYCLE_AND_ELEVEN_LABELS_MAIN)
