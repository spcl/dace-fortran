# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: rewrite_integer_powers: dropping the real exponent lost the type promotion, ``**`` associativity and literals."""

import subprocess
from pathlib import Path

import numpy as np

from dace_fortran.preprocess import preprocess_fortran_source
from tests._util import build_sdfg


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


INTEGER_BASE_KEEPS_REAL_RESULT_LIB = """
module m
  implicit none
contains
  subroutine kern(x, y)
    integer, intent(in) :: x
    real(8), intent(out) :: y
    y = x**2.0 / 3
  end subroutine kern
end module m
"""

INTEGER_BASE_KEEPS_REAL_RESULT_MAIN = """
program p
  use m
  implicit none
  integer :: x
  real(8) :: y
  x = 2
  call kern(x, y)
  print *, y
end program p
"""


# Reproducer (never remove): rewrite_integer_powers
def test_integer_base_keeps_real_result(tmp_path: Path):
    _check(tmp_path, INTEGER_BASE_KEEPS_REAL_RESULT_LIB, INTEGER_BASE_KEEPS_REAL_RESULT_MAIN)


SINGLE_BASE_DOUBLE_EXPONENT_LIB = """
module m
  implicit none
contains
  subroutine kern(x, y)
    real(4), intent(in) :: x
    real(8), intent(out) :: y
    y = x**2.0d0
  end subroutine kern
end module m
"""

SINGLE_BASE_DOUBLE_EXPONENT_MAIN = """
program p
  use m
  implicit none
  real(4) :: x
  real(8) :: y
  x = 1.0e-1
  call kern(x, y)
  print *, y
end program p
"""


# Reproducer (never remove): rewrite_integer_powers
def test_single_base_double_exponent(tmp_path: Path):
    _check(tmp_path, SINGLE_BASE_DOUBLE_EXPONENT_LIB, SINGLE_BASE_DOUBLE_EXPONENT_MAIN)


EXPONENT_TOWER_IS_RIGHT_ASSOCIATIVE_LIB = """
module m
  implicit none
contains
  subroutine kern(x, y)
    real(8), intent(in) :: x
    real(8), intent(out) :: y
    y = x**2.0**3
  end subroutine kern
end module m
"""

EXPONENT_TOWER_IS_RIGHT_ASSOCIATIVE_MAIN = """
program p
  use m
  implicit none
  real(8) :: x
  real(8) :: y
  x = 2d0
  call kern(x, y)
  print *, y
end program p
"""


# Reproducer (never remove): rewrite_integer_powers
def test_exponent_tower_is_right_associative(tmp_path: Path):
    _check(tmp_path, EXPONENT_TOWER_IS_RIGHT_ASSOCIATIVE_LIB, EXPONENT_TOWER_IS_RIGHT_ASSOCIATIVE_MAIN)


LITERAL_BASE_STILL_COMPILES_LIB = """
module m
  implicit none
contains
  subroutine kern(x, y)
    real(8), intent(in) :: x
    real(8), intent(out) :: y
    y = x * 2.0_8**2.0
  end subroutine kern
end module m
"""

LITERAL_BASE_STILL_COMPILES_MAIN = """
program p
  use m
  implicit none
  real(8) :: x
  real(8) :: y
  x = 1d0
  call kern(x, y)
  print *, y
end program p
"""


# Reproducer (never remove): rewrite_integer_powers
def test_literal_base_still_compiles(tmp_path: Path):
    _check(tmp_path, LITERAL_BASE_STILL_COMPILES_LIB, LITERAL_BASE_STILL_COMPILES_MAIN)


SDFG_SOURCE = """
module m
  implicit none
contains
  subroutine kern(k, s, x, y)
    integer, intent(in) :: k(1)
    real(4), intent(in) :: s(1)
    real(8), intent(in) :: x(1)
    real(8), intent(out) :: y(3)
    y(1) = k(1)**2.0 / 3
    y(2) = s(1)**2.0d0
    y(3) = x(1)**2.0**3
  end subroutine kern
end module m
"""


# In double precision ``dble(s)**2`` of 0.1 lies below 0.01000000070, in single precision above it.
SDFG_CONDITION_SOURCE = """
module m
  implicit none
contains
  subroutine kern(s, y)
    real(4), intent(in) :: s(1)
    integer, intent(out) :: y(2)
    y = 0
    if (s(1)**2.0d0 > 0.0100000005d0) y(1) = 1
    if (s(1)**2 > 0.0100000005d0) y(2) = 1
  end subroutine kern
end module m
"""


# Reproducer (never remove): a condition took real(4)**2.0d0 in single precision
def test_sdfg_condition_takes_the_power_in_double(tmp_path: Path):
    sdfg = build_sdfg(SDFG_CONDITION_SOURCE, tmp_path, name="kern", entry="m::kern").build()
    y = np.zeros(2, np.int32)
    sdfg(s=np.array([0.1], np.float32), y=y)
    np.testing.assert_array_equal(y, [0, 1])


# The SDFG keeps the types and the associativity the removed source rewrite lost.
def test_sdfg_powers_with_whole_real_exponents(tmp_path: Path):
    sdfg = build_sdfg(SDFG_SOURCE, tmp_path, name="kern", entry="m::kern").build()
    y = np.zeros(3)
    sdfg(k=np.array([2], np.int32), s=np.array([0.1], np.float32), x=np.array([2.0]), y=y)
    np.testing.assert_array_equal(y, [np.float32(4) / np.float32(3), np.float64(np.float32(0.1)) ** 2, 256.0])
