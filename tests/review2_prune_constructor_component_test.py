# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: prune_unused_objects: a component set only by a structure constructor was dropped, the value shifted."""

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


CONSTRUCTOR_KEEPS_COMPONENT_POSITIONS_LIB = """
module m
  implicit none
  type t
    real(8) :: a = 0d0
    real(8) :: b = 0d0
  end type t
contains
  subroutine kern(y)
    real(8), intent(out) :: y
    type(t) :: x
    x = t(5d0)
    y = x%b
  end subroutine kern
end module m
"""

CONSTRUCTOR_KEEPS_COMPONENT_POSITIONS_MAIN = """
program p
  use m
  implicit none
  real(8) :: y
  call kern(y)
  print *, y
end program p
"""


# Reproducer (never remove): prune_unused_objects
def test_constructor_keeps_component_positions(tmp_path: Path):
    _check(tmp_path, CONSTRUCTOR_KEEPS_COMPONENT_POSITIONS_LIB, CONSTRUCTOR_KEEPS_COMPONENT_POSITIONS_MAIN)


INHERITED_COMPONENTS_LIB = """
module m
  implicit none
  type b
    real(8) :: p = 0d0
    real(8) :: q = 0d0
  end type b
  type, extends(b) :: t
    real(8) :: r = 0d0
    real(8) :: s = 0d0
  end type t
contains
  subroutine kern(y)
    real(8), intent(out) :: y
    type(t) :: x
    x = t(1d0, 2d0, 5d0)
    y = 100d0*x%q + x%s + 10d0*x%r
  end subroutine kern
end module m
"""


def test_constructor_of_an_extended_type_keeps_inherited_components(tmp_path: Path):
    _check(tmp_path, INHERITED_COMPONENTS_LIB, CONSTRUCTOR_KEEPS_COMPONENT_POSITIONS_MAIN)
