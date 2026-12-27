# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: normalize_kind_parameters: ``real(dp)`` of a variable and renamed / chained single kinds became ``real(8)``."""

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


CONVERSION_OF_A_VARIABLE_NAMED_DP_LIB = """
module m
  implicit none
contains
  subroutine kern(dp, y)
    integer, intent(in) :: dp
    real(8), intent(out) :: y
    y = real(dp)
  end subroutine kern
end module m
"""

CONVERSION_OF_A_VARIABLE_NAMED_DP_MAIN = """
program p
  use m
  implicit none
  real(8) :: y
  call kern(3, y)
  print *, y
end program p
"""


# Reproducer (never remove): normalize_kind_parameters
def test_conversion_of_a_variable_named_dp(tmp_path: Path):
    _check(tmp_path, CONVERSION_OF_A_VARIABLE_NAMED_DP_LIB, CONVERSION_OF_A_VARIABLE_NAMED_DP_MAIN)


RENAMED_SINGLE_KIND_LIB = """
module m
  use iso_fortran_env, only: wp => real32
  implicit none
contains
  subroutine kern(n)
    integer, intent(out) :: n
    real(wp) :: x
    n = storage_size(x)
  end subroutine kern
end module m
"""

RENAMED_SINGLE_KIND_MAIN = """
program p
  use m
  implicit none
  integer :: n
  call kern(n)
  print *, n
end program p
"""


# Reproducer (never remove): normalize_kind_parameters
def test_renamed_single_kind(tmp_path: Path):
    _check(tmp_path, RENAMED_SINGLE_KIND_LIB, RENAMED_SINGLE_KIND_MAIN)


CHAINED_SINGLE_KIND_LIB = """
module m
  implicit none
  integer, parameter :: sp = 4, rp = sp
contains
  subroutine kern(n)
    integer, intent(out) :: n
    real(rp) :: x
    n = storage_size(x)
  end subroutine kern
end module m
"""

CHAINED_SINGLE_KIND_MAIN = """
program p
  use m
  implicit none
  integer :: n
  call kern(n)
  print *, n
end program p
"""


# Reproducer (never remove): normalize_kind_parameters
def test_chained_single_kind(tmp_path: Path):
    _check(tmp_path, CHAINED_SINGLE_KIND_LIB, CHAINED_SINGLE_KIND_MAIN)
