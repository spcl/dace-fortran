# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug 2: IF (intvar) rewrote a LOGICAL, a comment and a string because INTEGER names were collected file-wide."""

import subprocess

from dace_fortran.preprocess import preprocess_fortran

SRC = """
module flags
  integer :: flag = 1, shared = 1
end module flags

module m
  use, non_intrinsic :: flags, only: renamed => shared
  integer :: host = 1
contains
  subroutine counts(x)
    use flags
    integer, intent(inout) :: x
    if (flag) x = x + 1
    if (host) x = x + 1
    if (renamed) x = x + 1
  end subroutine counts

  subroutine tests(flag, host, x)
    logical, intent(in) :: flag
    logical host
    integer, intent(inout) :: x
    type :: t
      integer :: flag
    end type t
    character(len=16) :: text
    ! if (renamed) stays
    text = 'if (renamed)'
    if (flag) x = x + len_trim(text)
    if (host) x = x + 1
  end subroutine tests
end module m
"""


def test_only_integer_conditions_of_the_enclosing_scope_are_rewritten(tmp_path):
    out = preprocess_fortran(SRC)
    rewritten = [line.strip() for line in out.splitlines() if "/= 0" in line]
    assert rewritten == [f"if ({name} /= 0) x = x + 1" for name in ("flag", "host", "renamed")]
    f90 = tmp_path / "out.f90"
    f90.write_text(out)
    subprocess.check_call(["gfortran", "-fsyntax-only", "-std=f2018", str(f90)], cwd=tmp_path)
