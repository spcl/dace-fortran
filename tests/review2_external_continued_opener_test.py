# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: replace_external_with_modules put its ``USE`` inside a ``SUBROUTINE`` statement that continues over lines."""

import subprocess
from pathlib import Path

from dace_fortran.preprocess import replace_external_with_modules

SCALE_MOD = """
module scale_mod
contains
  real(8) function dscale(x, f)
    real(8), intent(in) :: x, f
    dscale = x * f
  end function dscale
end module scale_mod
"""

CONTINUED_LIB = """
subroutine run(x, &
! the factor
#ifdef NOT_DEFINED
               unused, &
#endif
               f, &  ! trailing comment
               out_val)
  implicit none
  real(8), intent(in) :: x, f
  real(8), intent(out) :: out_val
  real(8) :: dscale
  external :: dscale
  out_val = dscale(x, f)
end subroutine run
"""

MAIN = """
program p
  implicit none
  real(8) :: y
  call run(2d0, 3d0, y)
  print *, nint(y)
end program p
"""


# Reproducer (never remove): replace_external_with_modules
def test_use_follows_the_whole_opening_statement(tmp_path: Path):
    (tmp_path / "scale_mod.F90").write_text(SCALE_MOD)
    (tmp_path / "run.F90").write_text(replace_external_with_modules(CONTINUED_LIB, search_dirs=[tmp_path]))
    (tmp_path / "main.F90").write_text(MAIN)
    subprocess.check_call(["gfortran", "scale_mod.F90", "run.F90", "main.F90", "-o", "a.out"], cwd=tmp_path)
    assert subprocess.check_output([str(tmp_path / "a.out")], text=True).split() == ["6"]
