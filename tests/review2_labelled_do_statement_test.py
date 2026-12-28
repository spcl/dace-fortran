# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: deconstruct_goto_statements: the labelled last statement of ``do 10`` moved behind the loop."""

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


LABELLED_STATEMENT_STAYS_IN_LOOP_LIB = """
module m
  implicit none
contains
  subroutine kern(a)
    real(8), intent(inout) :: a(4)
    integer :: i
    do 10 i = 1, 4
10    a(i) = a(i) + 1d0
  end subroutine kern
end module m
"""

LABELLED_STATEMENT_STAYS_IN_LOOP_MAIN = """
program p
  use m
  implicit none
  real(8) :: a(5) = 0d0
  call kern(a(1:4))
  print *, a(1:4)
end program p
"""


# Reproducer (never remove): deconstruct_goto_statements
def test_labelled_statement_stays_in_loop(tmp_path: Path):
    _check(tmp_path, LABELLED_STATEMENT_STAYS_IN_LOOP_LIB, LABELLED_STATEMENT_STAYS_IN_LOOP_MAIN)


GOTO_OVER_THE_LAST_STATEMENT_LIB = """
module m
  implicit none
contains
  subroutine kern(a)
    real(8), intent(inout) :: a(4)
    integer :: i
    do 10 i = 1, 4
      if (i == 2) goto 20
      a(i) = a(i) + 5d0
20    continue
10    a(i) = a(i) + 1d0
  end subroutine kern
end module m
"""


def test_goto_inside_a_loop_with_a_labelled_last_statement(tmp_path: Path):
    _check(tmp_path, GOTO_OVER_THE_LAST_STATEMENT_LIB, LABELLED_STATEMENT_STAYS_IN_LOOP_MAIN)
