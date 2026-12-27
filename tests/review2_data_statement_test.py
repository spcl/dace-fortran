# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: DATA statements were turned into assignments that ran on every call, ignored ``r*c`` and assumed lower bound 1."""

import subprocess
from pathlib import Path

from dace_fortran.fparser_inliner import inline_to_ast, inline_to_single_tu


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


DATA_INITIALISES_ONCE_LIB = """
module m
  implicit none
contains
  subroutine kern(o)
    real(8), intent(out) :: o(2)
    integer :: ncalls
    data ncalls /0/
    ncalls = ncalls + 1
    o = ncalls
  end subroutine kern
end module m
"""

DATA_INITIALISES_ONCE_MAIN = """
program p
  use m
  implicit none
  real(8) :: o(2)
  call kern(o)
  call kern(o)
  print *, o
end program p
"""


# Reproducer (never remove): DATA statements
def test_data_initialises_once(tmp_path: Path):
    _check(tmp_path, DATA_INITIALISES_ONCE_LIB, DATA_INITIALISES_ONCE_MAIN)


DATA_REPEAT_COUNT_LIB = """
module m
  implicit none
contains
  subroutine kern(o)
    real(8), intent(out) :: o(2)
    real(8) :: w(4)
    data w /3*1d0, 2d0/
    o = [w(2), w(4)]
  end subroutine kern
end module m
"""

DATA_REPEAT_COUNT_MAIN = """
program p
  use m
  implicit none
  real(8) :: o(2)
  call kern(o)
  call kern(o)
  print *, o
end program p
"""


# Reproducer (never remove): DATA statements
def test_data_repeat_count(tmp_path: Path):
    _check(tmp_path, DATA_REPEAT_COUNT_LIB, DATA_REPEAT_COUNT_MAIN)


DATA_ARRAY_WITH_LOWER_BOUND_ZERO_LIB = """
module m
  implicit none
contains
  subroutine kern(o)
    real(8), intent(out) :: o(2)
    real(8) :: z(0:2)
    data z /5d0, 6d0, 7d0/
    o = [z(0), z(2)]
  end subroutine kern
end module m
"""

DATA_ARRAY_WITH_LOWER_BOUND_ZERO_MAIN = """
program p
  use m
  implicit none
  real(8) :: o(2)
  call kern(o)
  call kern(o)
  print *, o
end program p
"""


# Reproducer (never remove): DATA statements
def test_data_array_with_lower_bound_zero(tmp_path: Path):
    _check(tmp_path, DATA_ARRAY_WITH_LOWER_BOUND_ZERO_LIB, DATA_ARRAY_WITH_LOWER_BOUND_ZERO_MAIN)


MODULE_DATA_LIB = """
module c_mod
  implicit none
  real(8) :: w(3), unused_w(2)
  data w /1d0, 2d0, 3d0/
  data unused_w /2*7d0/
end module c_mod
module m
  use c_mod, only: w
  implicit none
contains
  subroutine kern(o)
    real(8), intent(out) :: o(2)
    real(8) :: unused
    data unused /4d0/
    o = [w(1), w(3)]
  end subroutine kern
end module m
"""


def test_module_data_keeps_its_values(tmp_path: Path):
    _check(tmp_path, MODULE_DATA_LIB, DATA_REPEAT_COUNT_MAIN)


def test_module_data_keeps_its_values_without_optimization(tmp_path: Path):
    tu = inline_to_ast({"m.f90": MODULE_DATA_LIB}, "m::kern", optimize=False).tofortran()
    assert _run(tmp_path, "new", tu, DATA_REPEAT_COUNT_MAIN) == _run(
        tmp_path, "ref", MODULE_DATA_LIB, DATA_REPEAT_COUNT_MAIN
    )
