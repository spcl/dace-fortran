# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stubbing a procedure that closes with a bare ``END`` or ``END <name>`` dropped everything after it."""

import subprocess

import pytest

from dace_fortran.preprocess import merge_used_modules

SRC = """
subroutine halo(a)
  implicit none
  real(8), intent(inout) :: a(4)
  integer :: i
  do i = 1, 4
    if (i > 1) then
      a(i) = a(i - 1)
    end if
  end do
{end}

subroutine kernel(a)
  implicit none
  real(8), intent(inout) :: a(4)
  a = a + 1
  call halo(a)
end subroutine kernel
"""


@pytest.mark.parametrize("end", ["end", "end halo"])
def test_procedure_after_a_stubbed_one_survives(end):
    out = merge_used_modules(SRC.format(end=end), do_not_emit=["halo"])
    assert "a(i) = a(i - 1)" not in out
    assert "a = a + 1\n  call halo(a)\nend subroutine kernel\n" in out


def test_stubbed_source_with_a_bare_end_compiles(tmp_path):
    out = tmp_path / "stubbed.f90"
    out.write_text(merge_used_modules(SRC.format(end="end"), do_not_emit=["halo"]))
    subprocess.check_call(["gfortran", "-fsyntax-only", "-std=f2018", str(out)], cwd=tmp_path)
