# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: keeping ``halo`` external also emptied the body of the unrelated procedure ``halo_sum``."""

import subprocess
from pathlib import Path

from dace_fortran.preprocess import preprocess_fortran_source

LIB = """
module m
  implicit none
contains
  subroutine halo_sum(a, s)
    real(8), intent(in) :: a(3)
    real(8), intent(inout) :: s
    s = sum(a)
  end subroutine halo_sum
  subroutine kern(a, s)
    real(8), intent(in) :: a(3)
    real(8), intent(inout) :: s
    call halo_sum(a, s)
  end subroutine kern
end module m
"""

MAIN = """
program p
  use m
  implicit none
  real(8) :: s = -1d0
  call kern([1d0, 2d0, 3d0], s)
  print *, int(s)
end program p
"""


# Reproducer (never remove): prefix match in preprocess.matches_external
def test_only_the_external_procedure_is_stubbed(tmp_path: Path):
    # "halo" is what a user registers with keep_external; the bridge externalises that exact name only.
    (tmp_path / "lib.f90").write_text(preprocess_fortran_source(LIB, external_names=["halo"]))
    (tmp_path / "main.f90").write_text(MAIN)
    subprocess.check_call(["gfortran", "lib.f90", "main.f90", "-o", "a.out"], cwd=tmp_path)
    assert subprocess.check_output([str(tmp_path / "a.out")], text=True).split() == ["6"]
