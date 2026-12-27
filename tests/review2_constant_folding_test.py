# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: inliner constant propagation / evaluation (optimize=True) folded to another value or crashed."""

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


ASSIGNMENT_CONVERTS_TO_THE_LHS_TYPE_LIB = """
module m
  implicit none
contains
  subroutine kern(y)
    real(8), intent(out) :: y
    real(8) :: x
    x = 7
    y = x / 2
  end subroutine kern
end module m
"""

ASSIGNMENT_CONVERTS_TO_THE_LHS_TYPE_MAIN = """
program p
  use m
  implicit none
  real(8) :: y
  call kern(y)
  print *, y
end program p
"""


# Reproducer (never remove): inliner constant propagation / evaluation (optimize=True) folded to another value or crashed.
def test_assignment_converts_to_the_lhs_type(tmp_path: Path):
    _check(tmp_path, ASSIGNMENT_CONVERTS_TO_THE_LHS_TYPE_LIB, ASSIGNMENT_CONVERTS_TO_THE_LHS_TYPE_MAIN)


CALL_WRITES_A_MODULE_VARIABLE_LIB = """
module m
  implicit none
  integer :: n = 0
contains
  subroutine bump()
    n = n + 1
  end subroutine bump
  subroutine kern(y)
    integer, intent(out) :: y
    n = 0
    call bump()
    y = n
  end subroutine kern
end module m
"""

CALL_WRITES_A_MODULE_VARIABLE_MAIN = """
program p
  use m
  implicit none
  integer :: y
  call kern(y)
  print *, y
end program p
"""


# Reproducer (never remove): inliner constant propagation / evaluation (optimize=True) folded to another value or crashed.
def test_call_writes_a_module_variable(tmp_path: Path):
    _check(tmp_path, CALL_WRITES_A_MODULE_VARIABLE_LIB, CALL_WRITES_A_MODULE_VARIABLE_MAIN)


INITIALISED_LOCAL_IS_SAVED_LIB = """
module m
  implicit none
contains
  subroutine kern(y)
    integer, intent(out) :: y
    integer :: c = 0
    c = c + 1
    y = c
  end subroutine kern
end module m
"""

INITIALISED_LOCAL_IS_SAVED_MAIN = """
program p
  use m
  implicit none
  integer :: y
  call kern(y)
  call kern(y)
  print *, y
end program p
"""


# Reproducer (never remove): inliner constant propagation / evaluation (optimize=True) folded to another value or crashed.
def test_initialised_local_is_saved(tmp_path: Path):
    _check(tmp_path, INITIALISED_LOCAL_IS_SAVED_LIB, INITIALISED_LOCAL_IS_SAVED_MAIN)


EPSILON_OF_DEFAULT_REAL_LIB = """
module m
  implicit none
contains
  subroutine kern(y)
    real(8), intent(out) :: y
    y = epsilon(1.0)
  end subroutine kern
end module m
"""

EPSILON_OF_DEFAULT_REAL_MAIN = """
program p
  use m
  implicit none
  real(8) :: y
  call kern(y)
  print *, y
end program p
"""


# Reproducer (never remove): inliner constant propagation / evaluation (optimize=True) folded to another value or crashed.
def test_epsilon_of_default_real(tmp_path: Path):
    _check(tmp_path, EPSILON_OF_DEFAULT_REAL_LIB, EPSILON_OF_DEFAULT_REAL_MAIN)


REAL_NARROWS_A_DOUBLE_LIB = """
module m
  implicit none
contains
  subroutine kern(y)
    real(8), intent(out) :: y
    y = real(0.1d0)
  end subroutine kern
end module m
"""

REAL_NARROWS_A_DOUBLE_MAIN = """
program p
  use m
  implicit none
  real(8) :: y
  call kern(y)
  print *, y
end program p
"""


# Reproducer (never remove): inliner constant propagation / evaluation (optimize=True) folded to another value or crashed.
def test_real_narrows_a_double(tmp_path: Path):
    _check(tmp_path, REAL_NARROWS_A_DOUBLE_LIB, REAL_NARROWS_A_DOUBLE_MAIN)


ANINT_ROUNDS_HALF_AWAY_FROM_ZERO_LIB = """
module m
  implicit none
contains
  subroutine kern(y)
    real(8), intent(out) :: y
    y = anint(2.5d0)
  end subroutine kern
end module m
"""

ANINT_ROUNDS_HALF_AWAY_FROM_ZERO_MAIN = """
program p
  use m
  implicit none
  real(8) :: y
  call kern(y)
  print *, y
end program p
"""


# Reproducer (never remove): inliner constant propagation / evaluation (optimize=True) folded to another value or crashed.
def test_anint_rounds_half_away_from_zero(tmp_path: Path):
    _check(tmp_path, ANINT_ROUNDS_HALF_AWAY_FROM_ZERO_LIB, ANINT_ROUNDS_HALF_AWAY_FROM_ZERO_MAIN)


MAX_OF_TWO_LITERALS_LIB = """
module m
  implicit none
contains
  subroutine kern(y)
    real(8), intent(out) :: y
    y = max(1.0d0, 2.0d0)
  end subroutine kern
end module m
"""

MAX_OF_TWO_LITERALS_MAIN = """
program p
  use m
  implicit none
  real(8) :: y
  call kern(y)
  print *, y
end program p
"""


# Reproducer (never remove): inliner constant propagation / evaluation (optimize=True) folded to another value or crashed.
def test_max_of_two_literals(tmp_path: Path):
    _check(tmp_path, MAX_OF_TWO_LITERALS_LIB, MAX_OF_TWO_LITERALS_MAIN)


KIND_INQUIRY_PARAMETER_LIB = """
module m
  implicit none
  integer, parameter :: dp = kind(1.0d0)
contains
  subroutine kern(y)
    real(8), intent(out) :: y
    real(dp) :: x
    x = 2
    y = x
  end subroutine kern
end module m
"""

KIND_INQUIRY_PARAMETER_MAIN = """
program p
  use m
  implicit none
  real(8) :: y
  call kern(y)
  print *, y
end program p
"""


# Reproducer (never remove): inliner constant propagation / evaluation (optimize=True) folded to another value or crashed.
def test_kind_inquiry_parameter(tmp_path: Path):
    _check(tmp_path, KIND_INQUIRY_PARAMETER_LIB, KIND_INQUIRY_PARAMETER_MAIN)


STAT_SPECIFIERS_WRITE_THEIR_VARIABLE_LIB = """
module m
  implicit none
contains
  subroutine kern(y)
    integer, intent(out) :: y(4)
    integer :: ierr
    real(8), allocatable :: a(:)
    character(8) :: buf
    ierr = -7
    allocate(a(3), stat=ierr)
    y(1) = ierr
    ierr = -7
    deallocate(a, stat=ierr)
    y(2) = ierr
    ierr = -7
    write(buf, '(i0)', iostat=ierr) 5
    y(3) = ierr
    ierr = -7
    if (y(3) == 0) allocate(a(2), stat=ierr)
    y(4) = ierr
  end subroutine kern
end module m
"""

STAT_SPECIFIERS_WRITE_THEIR_VARIABLE_MAIN = """
program p
  use m
  implicit none
  integer :: y(4)
  call kern(y)
  print *, y
end program p
"""


# Reproducer (never remove): STAT= and IOSTAT= write a variable that constant propagation kept at its old value
def test_stat_specifiers_write_their_variable(tmp_path: Path):
    _check(tmp_path, STAT_SPECIFIERS_WRITE_THEIR_VARIABLE_LIB, STAT_SPECIFIERS_WRITE_THEIR_VARIABLE_MAIN)
