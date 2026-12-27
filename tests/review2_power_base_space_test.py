# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: rewrite_integer_powers: ``a (i)**2.0`` became ``a ((i)*(i))``, the element ``a(i*i)``."""

import subprocess
from pathlib import Path

from dace_fortran.preprocess import preprocess_fortran_source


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


def _check(tmp_path: Path, lib: str, main: str) -> None:
    """The text ``build_sdfg`` hands to flang computes what the source computes."""
    rewritten = preprocess_fortran_source(lib, search_dirs=[])
    assert _run(tmp_path, "new", rewritten, main) == _run(tmp_path, "ref", lib, main)


ELEMENT_WITH_BLANK_BEFORE_SUBSCRIPT_LIB = """
module m
  implicit none
contains
  subroutine kern(a, i, y)
    real(8), intent(in) :: a(9)
    integer, intent(in) :: i
    real(8), intent(out) :: y
    y = a (i)**2.0
  end subroutine kern
end module m
"""

ELEMENT_WITH_BLANK_BEFORE_SUBSCRIPT_MAIN = """
program p
  use m
  implicit none
  real(8) :: a(9) = [11d0,12d0,13d0,14d0,15d0,16d0,17d0,18d0,19d0], y
  call kern(a, 3, y)
  print *, y
end program p
"""


# Reproducer (never remove): rewrite_integer_powers
def test_element_with_blank_before_subscript(tmp_path: Path):
    _check(tmp_path, ELEMENT_WITH_BLANK_BEFORE_SUBSCRIPT_LIB, ELEMENT_WITH_BLANK_BEFORE_SUBSCRIPT_MAIN)
