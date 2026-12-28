# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: consolidate_global_data: a global used as subscript of a consolidated global stayed the old module variable."""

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


SOURCE = """
module g
  implicit none
  integer :: n = 2
  real(8) :: a(4) = 0d0
end module g
module m
  use g
  implicit none
contains
  subroutine kern(y)
    real(8), intent(out) :: y
    a(n) = 5d0
    y = a(n)
  end subroutine kern
end module m
"""

MAIN = """
program p
  use global_mod
  use m
  implicit none
  type(global_data_type) :: gd
  real(8) :: y
  gd%n = 3
  call kern(gd, y)
  print *, int(gd%a)
end program p
"""


# Reproducer (never remove): subscript not redirected, inliner/ast_desugaring/cleanup.py
def test_subscript_reads_the_consolidated_global(tmp_path: Path):
    tu = inline_to_single_tu({"m.f90": SOURCE}, "m::kern", out_dir=tmp_path, consolidate_global_data=True)
    assert _run(tmp_path, "new", tu.read_text(), MAIN) == ["0", "0", "5", "0"]


RECORD_ARRAY_SOURCE = """
module g
  implicit none
  type t
    real(8) :: x = 1d0
  end type t
  integer :: n = 2
  integer :: b(3) = [1, 2, 3]
  real(8) :: a(4) = 0d0
  type(t) :: recs(3)
end module g
module m
  use g
  implicit none
contains
  subroutine kern()
    a(b(n)) = 5d0 + recs(n)%x
  end subroutine kern
end module m
"""

RECORD_ARRAY_MAIN = """
program p
  use global_mod
  use m
  implicit none
  type(global_data_type) :: gd
  gd%n = 3
  call kern(gd)
  print *, int(gd%a)
end program p
"""


def test_nested_subscripts_and_record_array_global_without_arguments(tmp_path: Path):
    tu = inline_to_single_tu({"m.f90": RECORD_ARRAY_SOURCE}, "m::kern", out_dir=tmp_path, consolidate_global_data=True)
    assert _run(tmp_path, "new", tu.read_text(), RECORD_ARRAY_MAIN) == ["0", "0", "6", "0"]


DATA_SOURCE = """
module m
  implicit none
  real(8) :: w(2)
  data w /1d0, 2d0/
contains
  subroutine kern(y)
    real(8), intent(out) :: y
    y = w(2)
  end subroutine kern
end module m
"""


def test_data_on_a_consolidated_global_is_refused(tmp_path: Path):
    with pytest.raises(NotImplementedError, match="consolidate_global_data: `DATA w"):
        inline_to_single_tu({"m.f90": DATA_SOURCE}, "m::kern", out_dir=tmp_path, consolidate_global_data=True)
