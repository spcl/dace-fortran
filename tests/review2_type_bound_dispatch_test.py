# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: deconstruct_procedure_calls: ``pass(arg)`` ignored and an overridden binding dispatched by declared type."""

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


PASS_NAMES_THE_SECOND_DUMMY_LIB = """
module t_mod
  implicit none
  type t
    real(8) :: v = 0d0
  contains
    procedure, pass(b) :: minus
  end type t
contains
  subroutine minus(a, b, r)
    class(t), intent(in) :: a, b
    real(8), intent(out) :: r
    r = a%v - b%v
  end subroutine minus
end module t_mod
module m
  use t_mod
  implicit none
contains
  subroutine kern(r)
    real(8), intent(out) :: r
    type(t) :: self, other
    self%v = 10d0
    other%v = 3d0
    call self%minus(other, r)
  end subroutine kern
end module m
"""

PASS_NAMES_THE_SECOND_DUMMY_MAIN = """
program p
  use m
  implicit none
  real(8) :: r
  call kern(r)
  print *, r
end program p
"""


# Reproducer (never remove): deconstruct_procedure_calls
def test_pass_names_the_second_dummy(tmp_path: Path):
    _check(tmp_path, PASS_NAMES_THE_SECOND_DUMMY_LIB, PASS_NAMES_THE_SECOND_DUMMY_MAIN)


OVERRIDE_REACHED_THROUGH_CLASS_BASE_LIB = """
module t_mod
  implicit none
  type base
  contains
    procedure :: f => base_f
  end type base
  type, extends(base) :: ext
  contains
    procedure :: f => ext_f
  end type ext
contains
  subroutine base_f(this, r)
    class(base), intent(in) :: this
    real(8), intent(out) :: r
    r = 1d0
  end subroutine base_f
  subroutine ext_f(this, r)
    class(ext), intent(in) :: this
    real(8), intent(out) :: r
    r = 2d0
  end subroutine ext_f
end module t_mod
module m
  use t_mod
  implicit none
contains
  subroutine run(obj, r)
    class(base), intent(in) :: obj
    real(8), intent(out) :: r
    call obj%f(r)
  end subroutine run
  subroutine kern(r)
    real(8), intent(out) :: r
    type(ext) :: e
    call run(e, r)
  end subroutine kern
end module m
"""


# Reproducer (never remove): deconstruct_procedure_calls
def test_override_reached_through_class_base_is_refused(tmp_path: Path):
    with pytest.raises(NotImplementedError, match="`f` is overridden by ext"):
        inline_to_single_tu({"m.f90": OVERRIDE_REACHED_THROUGH_CLASS_BASE_LIB}, "m::kern", out_dir=tmp_path)


KEYWORDS_AND_NOPASS_LIB = """
module t_mod
  implicit none
  type t
    real(8) :: v = 5d0
  contains
    procedure, pass(self) :: combine
    procedure, nopass :: twice
  end type t
contains
  subroutine combine(x, y, self, r)
    real(8), intent(in) :: x, y
    class(t), intent(in) :: self
    real(8), intent(out) :: r
    r = 100d0*x + 10d0*y + self%v
  end subroutine combine
  subroutine twice(x)
    real(8), intent(inout) :: x
    x = 2d0*x
  end subroutine twice
end module t_mod
module m
  use t_mod
  implicit none
contains
  subroutine kern(r)
    real(8), intent(out) :: r
    type(t) :: self
    real(8) :: a, b
    call self%combine(y=2d0, x=1d0, r=a)
    call self%combine(3d0, 4d0, r=b)
    call self%twice(b)
    r = 1000d0*a + b
  end subroutine kern
end module m
"""


def test_passed_object_next_to_keyword_arguments_and_nopass(tmp_path: Path):
    _check(tmp_path, KEYWORDS_AND_NOPASS_LIB, PASS_NAMES_THE_SECOND_DUMMY_MAIN)
