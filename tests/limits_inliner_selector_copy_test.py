# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: an ``ASSOCIATE`` selector was re-read after a call, ``READ`` or ``STAT=`` had changed its subscripts,
or a callee had changed them without getting them."""

import subprocess
from pathlib import Path

from dace_fortran.external_functions import ExternalFunction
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


LIB = """
module m
  implicit none
contains
  subroutine bump(k)
    integer :: k
    k = k + 1
  end subroutine bump
  integer function advance(k)
    integer, intent(inout) :: k
    k = k + 1
    advance = k
  end function advance
  subroutine kern(n0, a, y)
    integer, intent(in) :: n0
    real(8), intent(inout) :: a(10)
    integer, intent(out) :: y
    integer :: n, i, j, st, idx(3)
    character(len=8) :: line
    real(8), allocatable :: w(:)
    n = n0
    associate (twice => 2*n, e => a(n))
      call bump(n)
      a(twice) = 100d0
      e = 200d0
    end associate
    associate (f => a(n))
      y = advance(n)
      f = 300d0
    end associate
    line = '7'
    i = 1
    associate (g => a(i))
      read (line, *) i
      g = 400d0
    end associate
    st = 2
    associate (h => a(st))
      allocate (w(i), stat=st)
      h = 500d0
    end associate
    idx = [8, 9, 10]
    j = 1
    associate (q => a(idx(j)))
      call bump(j)
      q = 600d0 + j
    end associate
  end subroutine kern
end module m
"""

MAIN = """
program p
  use m
  implicit none
  real(8) :: a(10) = 0d0
  integer :: y
  call kern(3, a, y)
  print *, a, y
end program p
"""


# Reproducer (never remove): deconstruct_associations
def test_values_a_selector_reads_are_those_on_entry(tmp_path: Path):
    tu = inline_to_single_tu({"m.f90": LIB}, "m::kern", out_dir=tmp_path)
    assert _run(tmp_path, "new", tu.read_text(), MAIN) == _run(tmp_path, "ref", LIB, MAIN)


UNCHANGEABLE_LIB = """
module m
  implicit none
contains
  subroutine look(k, out)
    integer, intent(in) :: k
    integer, intent(inout) :: out
    out = out + k
  end subroutine look
  subroutine kern(n, a, y)
    integer, intent(in) :: n
    real(8), intent(inout) :: a(10, 10)
    integer, intent(inout) :: y
    integer :: i, m
    m = n
    do i = 1, n
      associate (v => a(i, m))
        call look(i, y)
        call look(n, y)
        call look(m, y)
        v = size(a(:, m))
      end associate
    end do
  end subroutine kern
end module m
"""


def test_values_no_callee_can_change_are_not_copied(tmp_path: Path):
    tu = inline_to_single_tu({"m.f90": UNCHANGEABLE_LIB}, "m::kern", out_dir=tmp_path)
    assert "assoc_" not in tu.read_text()


MODULE_LIB = """
module state
  implicit none
  integer :: idx = 3
  integer :: hidden = 3
  integer :: kept = 2
end module state
module m
  use state
  implicit none
  integer :: host = 4
  interface twice
    module procedure twice_int
  end interface twice
contains
  subroutine bump()
    call deeper()
  end subroutine bump
  subroutine deeper()
    idx = idx + 1
    host = host + 1
  end subroutine deeper
  subroutine reset()
    integer :: kept
    kept = 0
    hidden = hidden + 1
  end subroutine reset
  subroutine twice_int(k)
    integer, intent(in) :: k
    hidden = hidden + k
  end subroutine twice_int
  subroutine kern(a, b)
    real(8), intent(inout) :: a(10), b(10)
    associate (e => a(idx), f => a(host))
      call bump()
      e = 100d0
      f = 200d0
    end associate
    associate (g => a(hidden))
      call twice(1)
      g = 300d0
    end associate
    associate (k => b(kept))
      call bump()
      call reset()
      k = 400d0
    end associate
  end subroutine kern
end module m
"""

MODULE_MAIN = """
program p
  use m
  implicit none
  real(8) :: a(10) = 0d0, b(10) = 0d0
  call kern(a, b)
  print *, a, b
end program p
"""


# Reproducer (never remove): deconstruct_associations
def test_a_callee_changes_a_module_variable_the_selector_reads(tmp_path: Path):
    tu = inline_to_single_tu({"m.f90": MODULE_LIB}, "m::kern", out_dir=tmp_path)
    assert _run(tmp_path, "new", tu.read_text(), MODULE_MAIN) == _run(tmp_path, "ref", MODULE_LIB, MODULE_MAIN)
    assert "assoc_kept" not in tu.read_text()


EXTERNAL_LIB = """
module state
  implicit none
  integer :: idx = 3
end module state
module m
  use state
  implicit none
contains
  pure real(8) function square(x)
    real(8), intent(in) :: x
    square = x * x
  end function square
  subroutine kern(a)
    real(8), intent(inout) :: a(10)
    associate (e => a(idx))
      e = square(e)
    end associate
    associate (f => a(idx + 1))
      call elsewhere()
      f = 1d0
    end associate
  end subroutine kern
end module m
"""


def test_only_an_unknown_body_needs_a_copy(tmp_path: Path):
    tu = inline_to_single_tu({"m.f90": EXTERNAL_LIB}, "m::kern", out_dir=tmp_path, tolerate_external_uses=True)
    tu = tu.read_text()
    assert tu.count("assoc_idx = idx") == 1
    assert "a(assoc_idx + 1)" in tu.lower()


STUBBED_LIB = """
module state
  implicit none
  integer :: idx = 3
end module state
module m
  use state
  implicit none
contains
  subroutine exchange()
  end subroutine exchange
  subroutine kern(a)
    real(8), intent(inout) :: a(10)
    associate (e => a(idx))
      call exchange()
      e = 1d0
    end associate
  end subroutine kern
end module m
"""


def test_an_external_function_has_no_body_to_look_into(tmp_path: Path):
    tu = inline_to_single_tu(
        {"m.f90": STUBBED_LIB}, "m::kern", out_dir=tmp_path, external_functions=[ExternalFunction("exchange")]
    )
    assert "a(assoc_idx) = 1" in tu.read_text().lower()


NESTED_LIB = """
module m
  implicit none
contains
  subroutine bump(k)
    integer :: k
    k = k + 1
  end subroutine bump
  subroutine kern(n0, a)
    integer, intent(in) :: n0
    real(8), intent(inout) :: a(10)
    integer :: i, j
    i = n0
    j = n0 + 2
    associate (e => a(i))
      associate (z => i)
        z = 7
      end associate
      e = 100d0
    end associate
    associate (f => a(j))
      associate (y => j)
        associate (x => y)
          call bump(x)
        end associate
      end associate
      f = 200d0
    end associate
    a(1) = i + 10 * j
  end subroutine kern
end module m
"""

NESTED_MAIN = """
program p
  use m
  implicit none
  real(8) :: a(10) = 0d0
  call kern(3, a)
  print *, a
end program p
"""


# Reproducer (never remove): deconstruct_associations
def test_a_nested_name_changes_the_variable_it_stands_for(tmp_path: Path):
    tu = inline_to_single_tu({"m.f90": NESTED_LIB}, "m::kern", out_dir=tmp_path)
    assert _run(tmp_path, "new", tu.read_text(), NESTED_MAIN) == _run(tmp_path, "ref", NESTED_LIB, NESTED_MAIN)
