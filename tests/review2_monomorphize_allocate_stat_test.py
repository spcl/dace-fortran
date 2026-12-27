# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: monomorphize: the rewrite of ``ALLOCATE(arm :: ...)`` lost ``stat=`` and all objects but the first."""

import subprocess
from pathlib import Path

from dace_fortran.fparser_inliner import inline_to_single_tu

ARMS = """
module m
  implicit none
  type, abstract :: base
  contains
    procedure(apply_i), deferred :: apply
  end type
  abstract interface
    subroutine apply_i(this, x)
      import base
      class(base), intent(inout) :: this
      integer, intent(inout) :: x
    end subroutine
  end interface
  type, extends(base) :: t_double
  contains
    procedure :: apply => double_apply
  end type
  type, extends(base) :: t_triple
  contains
    procedure :: apply => triple_apply
  end type
HOLDER
contains
  subroutine double_apply(this, x)
    class(t_double), intent(inout) :: this
    integer, intent(inout) :: x
    x = 2 * x
  end subroutine
  subroutine triple_apply(this, x)
    class(t_triple), intent(inout) :: this
    integer, intent(inout) :: x
    x = 3 * x
  end subroutine
KERN
end module
"""

LOCALS_LIB = ARMS.replace("HOLDER\n", "").replace(
    "KERN",
    """  subroutine kern(sel, r)
    integer, intent(in) :: sel
    integer, intent(out) :: r(3)
    class(base), allocatable :: s, q
    integer :: ierr
    ierr = -7
    r = 1
    if (sel == 1) then
      allocate(t_double :: s, q, stat=ierr)
    else
      allocate(t_triple :: s, q, stat=ierr)
    end if
    call s%apply(r(1))
    call q%apply(r(2))
    r(3) = ierr
  end subroutine""",
)

COMPONENTS_LIB = ARMS.replace(
    "HOLDER",
    """  type :: t_holder
    class(base), allocatable :: act
  end type""",
).replace(
    "KERN",
    """  subroutine kern(sel, r)
    integer, intent(in) :: sel
    integer, intent(out) :: r(3)
    type(t_holder) :: h, g
    integer :: ierr
    ierr = -7
    r = 1
    if (sel == 1) then
      allocate(t_double :: h%act, g%act, stat=ierr)
    else
      allocate(t_triple :: h%act, g%act, stat=ierr)
    end if
    call h%act%apply(r(1))
    call g%act%apply(r(2))
    r(3) = ierr
  end subroutine""",
)

MAIN = """
program p
  use m
  implicit none
  integer :: r(3)
  call kern(2, r)
  print *, r
end program p
"""


def _run(work: Path, *sources: str) -> list[str]:
    work.mkdir()
    for i, text in enumerate(sources):
        (work / f"s{i}.F90").write_text(text)
    files = [f"s{i}.F90" for i in range(len(sources))]
    subprocess.check_call(["gfortran", "-ffree-line-length-none", *files, "-o", "a.out"], cwd=work)
    return subprocess.check_output([str(work / "a.out")], text=True).split()


def _check(tmp_path: Path, lib: str) -> None:
    """The single TU computes what the source computes."""
    tu = inline_to_single_tu({"m.f90": lib}, "m::kern", out_dir=tmp_path)
    assert _run(tmp_path / "new", tu.read_text(), MAIN) == _run(tmp_path / "ref", lib, MAIN) == ["3", "3", "0"]


# Reproducer (never remove): monomorphize_local_dispatch
def test_allocate_of_locals_keeps_every_object_and_stat(tmp_path: Path):
    _check(tmp_path, LOCALS_LIB)


# Reproducer (never remove): monomorphize_component_dispatch
def test_allocate_of_components_keeps_every_object_and_stat(tmp_path: Path):
    _check(tmp_path, COMPONENTS_LIB)
