# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: the single TU kept BIND(C) on procedures only, so a BIND(C) type and module variable lost it."""

import subprocess
from pathlib import Path

from dace_fortran.fparser_inliner import inline_to_single_tu

SOURCE = """
module m
  use iso_c_binding
  implicit none
  type, bind(c) :: pt
    real(c_double) :: unused = 0d0
    real(c_double) :: x = 0d0
  end type pt
  integer(c_int), bind(c, name="g_counter") :: counter = 0
contains
  subroutine kern(p, y) bind(c, name="kern_c")
    type(pt), intent(in) :: p
    real(c_double), intent(out) :: y
    counter = counter + 1
    y = p%x*counter
  end subroutine kern
end module m
"""

MAIN = """
program p
  use iso_c_binding
  use m, only: pt, kern, counter
  implicit none
  type(pt) :: q
  real(c_double) :: y
  q%x = 3d0
  call kern(q, y)
  print *, y, counter, c_sizeof(q)
end program p
"""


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


# Reproducer (never remove): inline_to_single_tu drops the BIND(C) of types and variables
def test_bind_c_type_and_variable_keep_their_binding(tmp_path: Path):
    tu = inline_to_single_tu({"m.f90": SOURCE}, "m::kern", out_dir=tmp_path).read_text()
    assert 'NAME = "g_counter"' in tu
    assert _run(tmp_path, "new", tu, MAIN) == _run(tmp_path, "ref", SOURCE, MAIN)
