# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: specialize_at_source: textual substitution without parentheses, ``return`` and ``DO WHILE`` moved to the caller."""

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


EXPRESSION_ACTUAL_KEEPS_PARENTHESES_LIB = """
module m
  implicit none
contains
  subroutine twice(v, r)
    real(8), intent(in) :: v
    real(8), intent(out) :: r
    r = 2d0*v
  end subroutine twice
  subroutine kern(a, b, r)
    real(8), intent(in) :: a, b
    real(8), intent(out) :: r
    call twice(a + b, r)
  end subroutine kern
end module m
"""

EXPRESSION_ACTUAL_KEEPS_PARENTHESES_MAIN = """
program p
  use m
  implicit none
  real(8) :: r
  call kern(10d0, 100d0, r)
  print *, r
end program p
"""


# Reproducer (never remove): specialize_at_source
def test_expression_actual_keeps_parentheses(tmp_path: Path):
    _check(
        tmp_path,
        EXPRESSION_ACTUAL_KEEPS_PARENTHESES_LIB,
        EXPRESSION_ACTUAL_KEEPS_PARENTHESES_MAIN,
        specialize_at_source=["twice"],
    )


RETURN_LEAVES_ONLY_THE_CALLEE_LIB = """
module m
  implicit none
contains
  subroutine clip(n, r)
    integer, intent(in) :: n
    real(8), intent(inout) :: r
    if (n > 0) then
      r = 1d0
      return
    end if
    r = 2d0
  end subroutine clip
  subroutine kern(s)
    real(8), intent(out) :: s
    s = 0d0
    call clip(1, s)
    s = s + 100d0
  end subroutine kern
end module m
"""

RETURN_LEAVES_ONLY_THE_CALLEE_MAIN = """
program p
  use m
  implicit none
  real(8) :: s
  call kern(s)
  print *, s
end program p
"""


# Reproducer (never remove): specialize_at_source
def test_return_leaves_only_the_callee(tmp_path: Path):
    _check(
        tmp_path, RETURN_LEAVES_ONLY_THE_CALLEE_LIB, RETURN_LEAVES_ONLY_THE_CALLEE_MAIN, specialize_at_source=["clip"]
    )


FUNCTION_IN_DO_WHILE_CONDITION_LIB = """
module m
  implicit none
contains
  function left(k) result(res)
    integer, intent(in) :: k
    integer :: res
    res = 3 - k
  end function left
  subroutine kern(n)
    integer, intent(out) :: n
    integer :: r
    n = 0
    r = 0
    do while (left(n) > 0 .and. r < 10)
      n = n + 1
      r = r + 1
    end do
  end subroutine kern
end module m
"""

FUNCTION_IN_DO_WHILE_CONDITION_MAIN = """
program p
  use m
  implicit none
  integer :: n
  call kern(n)
  print *, n
end program p
"""


# Reproducer (never remove): specialize_at_source
def test_function_in_do_while_condition(tmp_path: Path):
    _check(
        tmp_path, FUNCTION_IN_DO_WHILE_CONDITION_LIB, FUNCTION_IN_DO_WHILE_CONDITION_MAIN, specialize_at_source=["left"]
    )


FUNCTION_IN_A_LOOP_AND_A_BRANCH_LIB = """
module m
  implicit none
contains
  function scaled(k) result(res)
    integer, intent(in) :: k
    integer :: res
    if (k < 0) then
      res = 0
      return
    end if
    res = 10*k
  end function scaled
  subroutine kern(n)
    integer, intent(inout) :: n
    integer :: i
    do i = 1, 3
      n = n + scaled(i)
      if (i > 1) n = n + scaled(-i)
    end do
    if (n < 0) then
      n = -1
    else if (scaled(n) > 0) then
      n = n + 1
    end if
    if (scaled(n) > 0) n = n + scaled(1)
  end subroutine kern
end module m
"""


FUNCTION_IN_A_LOOP_AND_A_BRANCH_MAIN = """
program p
  use m
  implicit none
  integer :: n
  n = 0
  call kern(n)
  print *, n
end program p
"""


def test_function_reference_inside_constructs(tmp_path: Path):
    _check(
        tmp_path,
        FUNCTION_IN_A_LOOP_AND_A_BRANCH_LIB,
        FUNCTION_IN_A_LOOP_AND_A_BRANCH_MAIN,
        specialize_at_source=["scaled"],
    )
