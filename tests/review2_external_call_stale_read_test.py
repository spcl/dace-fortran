# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An array read before and after a kept external call: the second read sees the callee's write."""

import subprocess
from pathlib import Path

import numpy as np

from dace_fortran.external import apply_external_functions, clear_external_registry
from dace_fortran.external_functions import ExternalFunction
from tests._util import build_sdfg

_BAR = """
subroutine bar(a, n) bind(c, name="bar")
  use iso_c_binding
  implicit none
  integer(c_int), value :: n
  real(c_double), intent(inout) :: a(n)
  a = a + 1.0d0
end subroutine bar
"""

_KERNEL = """
module run_mod
contains
subroutine run(a, z, w, n)
  use iso_c_binding
  implicit none
  integer(c_int), intent(in) :: n
  real(c_double), intent(inout) :: a(n), z(n), w(n)
  interface
    subroutine bar(a, n) bind(c, name="bar")
      use iso_c_binding
      real(c_double), intent(inout) :: a(*)
      integer(c_int), value :: n
    end subroutine bar
  end interface
  z(1) = a(1)
  call bar(a, n)
  w(1) = a(1)
end subroutine run
end module run_mod
"""


def test_read_after_an_external_call_sees_its_write(tmp_path: Path):
    """Reproducer (never remove): the second read used the access node from before the call."""
    clear_external_registry()
    (tmp_path / "bar.f90").write_text(_BAR)
    libbar = tmp_path / "libbar.so"
    subprocess.check_call(["gfortran", "-shared", "-fPIC", "-o", str(libbar), "bar.f90"], cwd=str(tmp_path))
    apply_external_functions([ExternalFunction("bar", library=str(libbar))])
    sdfg = build_sdfg(_KERNEL, tmp_path / "sdfg", name="run", entry="run_mod::run").build()
    sdfg.name = "external_stale_read"
    a, z, w = np.arange(1.0, 5.0), np.zeros(4), np.zeros(4)
    sdfg(a=a, z=z, w=w, n=4)
    assert (z[0], w[0]) == (1.0, 2.0)
