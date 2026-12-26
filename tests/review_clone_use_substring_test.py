# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug 36: the USE of a clone was skipped when a longer clone name of the same module was already imported."""

from dace_fortran.inliner.ast_desugaring.monomorphize import analyze, parse_program
from dace_fortran.inliner.ast_desugaring.monomorphize_rewrite import clone_shared_interposers

SRC = """
module m
  type, abstract :: base
  contains
    procedure :: solve => shared
    procedure(apply_i), deferred :: apply
  end type
  abstract interface
    subroutine apply_i(this, x)
      import base
      class(base), intent(in) :: this
      real, intent(inout) :: x
    end subroutine
  end interface
  type, extends(base) :: t_cg_precond
  contains
    procedure :: apply => precond_apply
  end type
  type, extends(base) :: t_cg
  contains
    procedure :: apply => cg_apply
  end type
contains
  subroutine shared(this, x)
    class(base), intent(in) :: this
    real, intent(inout) :: x
    call this%apply(x)
  end subroutine
  subroutine precond_apply(this, x)
    class(t_cg_precond), intent(in) :: this
    real, intent(inout) :: x
    x = x * 2.0
  end subroutine
  subroutine cg_apply(this, x)
    class(t_cg), intent(in) :: this
    real, intent(inout) :: x
    x = x * 3.0
  end subroutine
end module

module caller
  use m
  type holder
    type(t_cg_precond) :: s__t_cg_precond
    type(t_cg) :: s__t_cg
  end type
contains
  subroutine run(h, x)
    type(holder), intent(in) :: h
    real, intent(inout) :: x
    call h%s__t_cg_precond%solve(x)
    call h%s__t_cg%solve(x)
  end subroutine
end module
"""


def test_each_redirected_call_imports_its_clone():
    program = parse_program(SRC)
    assert clone_shared_interposers(program, analyze(program)[0]) == 2
    out = program.tofortran().lower()
    assert "use m, only: shared__t_cg_precond\n" in out
    assert "use m, only: shared__t_cg\n" in out
