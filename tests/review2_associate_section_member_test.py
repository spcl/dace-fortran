# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: deconstruct_associations left ``v(1)%x`` as it was for an ``ASSOCIATE`` name ``v`` of an array."""

import subprocess
from pathlib import Path

from dace_fortran.fparser_inliner import inline_to_single_tu

LIB = """
module m
  implicit none
  type t
    integer :: x
    integer :: w(3)
  end type
  type box
    type(t) :: arr(5)
  end type
contains
  subroutine kern(r)
    integer, intent(out) :: r(7)
    type(t) :: a(5)
    type(box) :: s
    integer :: i
    do i = 1, 5
      a(i)%x = i
      a(i)%w = 100 * i
      s%arr(i)%x = 10 * i
      s%arr(i)%w = 1000 * i
    end do
    associate (v => a(2:5), whole => s%arr, odd => s%arr(1:5:2), named => a)
      r(1) = v(1)%x
      r(2) = whole(3)%x
      r(3) = odd(2)%x
      r(4) = named(4)%x
      r(5) = v(2)%w(1)
      v(3)%x = 7
      odd(3)%w(2) = 9
    end associate
    r(6) = a(4)%x
    r(7) = s%arr(5)%w(2)
  end subroutine
end module
"""

MAIN = """
program p
  use m
  implicit none
  integer :: r(7)
  call kern(r)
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


# Reproducer (never remove): deconstruct_associations
def test_member_of_an_element_of_an_associate_name(tmp_path: Path):
    tu = inline_to_single_tu({"m.f90": LIB}, "m::kern", out_dir=tmp_path)
    expected = ["2", "30", "30", "4", "300", "7", "9"]
    assert _run(tmp_path / "new", tu.read_text(), MAIN) == _run(tmp_path / "ref", LIB, MAIN) == expected
