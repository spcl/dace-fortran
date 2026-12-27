# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug 42: the fparser inliner dropped ``BIND(C)``, so the single TU no longer exported the C symbols."""

import subprocess

from dace_fortran.fparser_inliner import inline_to_single_tu

SRC = """
module m
  use iso_c_binding
  implicit none
contains
  subroutine tick() bind(c)
  end subroutine tick
  pure subroutine tock() bind(c, name="Tock_c")
  end subroutine tock
  integer(c_int) function twice(n) result(m2) bind(c, name="twice_c")
    integer(c_int), value, intent(in) :: n
    m2 = 2 * n
  end function twice
  function thrice(n) bind(c)
    integer(c_int), value, intent(in) :: n
    integer(c_int) :: thrice
    thrice = 3 * n
  end function thrice
end module m
"""


def test_single_tu_exports_the_c_symbols_of_the_sources(tmp_path):
    tu = inline_to_single_tu({"m.f90": SRC}, out_dir=tmp_path, name="tu")
    subprocess.check_call(["gfortran", "-c", "-std=f2018", str(tu), "-o", "tu.o"], cwd=tmp_path)
    symbols = subprocess.check_output(["nm", "--defined-only", "tu.o"], cwd=tmp_path, text=True).split()
    assert {"tick", "Tock_c", "twice_c", "thrice"} <= set(symbols)
