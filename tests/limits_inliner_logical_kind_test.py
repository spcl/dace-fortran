# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: the inliner failed on a ``LOGICAL`` constant that names its kind."""

import subprocess
from pathlib import Path

from dace_fortran.fparser_inliner import inline_to_single_tu

LIB = """
module m
  implicit none
  logical(4), parameter :: wide = .true.
  logical(1), parameter :: narrow = .true.
contains
  subroutine kern(y)
    integer, intent(out) :: y(3)
    y = 0
    if (wide) y(1) = 1
    if (narrow) y(2) = 1
    y(3) = kind(narrow)
  end subroutine kern
end module m
"""

MAIN = """
program p
  use m
  implicit none
  integer :: y(3)
  call kern(y)
  print *, y
end program p
"""


def _run(tmp_path: Path, tag: str, *sources: str) -> list[str]:
    work = tmp_path / tag
    work.mkdir()
    files = []
    for i, text in enumerate(sources):
        files.append(work / f"s{i}.F90")
        files[-1].write_text(text)
    subprocess.check_call(["gfortran", *map(str, files), "-o", "a.out"], cwd=work)
    return subprocess.check_output([str(work / "a.out")], text=True).split()


# Reproducer (never remove): a kinded LOGICAL constant could not be evaluated, optimizations.py
def test_a_logical_constant_with_a_kind_is_folded(tmp_path: Path):
    tu = inline_to_single_tu({"m.f90": LIB}, "m::kern", out_dir=tmp_path)
    assert _run(tmp_path, "new", tu.read_text(), MAIN) == _run(tmp_path, "ref", LIB, MAIN)
