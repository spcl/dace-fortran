# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The ``bind(c)`` shim must return what the kernel writes into dummies declared without INTENT, and into flat scalar
outputs."""

import shutil
import subprocess
from pathlib import Path

import pytest

from dace_fortran.bindings import DerivedType, Member, OriginalArg, OriginalInterface, emit_bind_c_shim

_MODULES = """
module mo_t
  use iso_c_binding
  type t_s
    real(c_double) :: a
  end type
end module
module kern_dace_bindings
  use iso_c_binding
  use mo_t
contains
  subroutine kern_dace(n, x, s, t, u)
    integer(c_int), target :: n
    real(c_double), intent(inout), target :: x(n)
    type(t_s), intent(inout), target :: s
    real(c_double), intent(inout), target :: t
    real(c_double), intent(out), target :: u
    x = x + 1
    s%a = s%a + 1
    t = t + 1
    u = 7
  end subroutine
  subroutine kern_dace_finalize()
  end subroutine
end module
"""

_MAIN = """
program p
  use iso_c_binding
  implicit none
  interface
    subroutine kern_c(n, x, a, t, u) bind(c, name='kern_c')
      import
      integer(c_int), value :: n
      real(c_double) :: x(2), a, t, u
    end subroutine
  end interface
  real(c_double) :: x(2) = [1, 2], a = 3, t = 4, u = 0
  call kern_c(2, x, a, t, u)
  if (any(x /= [2, 3])) error stop "array"
  if (a /= 4) error stop "struct member written by the kernel did not come back"
  if (t /= 5) error stop "scalar without intent did not come back"
  if (u /= 7) error stop "scalar output did not come back"
end program
"""


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="needs gfortran")
def test_writes_without_intent_come_back(tmp_path: Path):
    """``n`` has no INTENT either, but sizes ``x``, so it stays by value."""
    iface = OriginalInterface(
        entry="kern",
        args=(
            OriginalArg(name="n", fortran_type="integer(c_int)", rank=0, intent=""),
            OriginalArg(name="x", fortran_type="real(c_double)", rank=1, shape=("n",), intent="inout"),
            OriginalArg(name="s", fortran_type="type(t_s)", rank=0, intent="", struct_type="t_s"),
            OriginalArg(name="t", fortran_type="real(c_double)", rank=0, intent=""),
            OriginalArg(name="u", fortran_type="real(c_double)", rank=0, intent="out"),
        ),
        struct_types={"t_s": DerivedType("t_s", "mo_t", (Member("a", "real(c_double)", 0),))},
        used_modules={"mo_t": ("t_s",)},
    )
    shim = emit_bind_c_shim(iface, tmp_path / "kern_c.f90")
    (tmp_path / "mods.f90").write_text(_MODULES)
    (tmp_path / "main.f90").write_text(_MAIN)
    subprocess.run(["gfortran", "mods.f90", shim.name, "main.f90", "-o", "p"], cwd=tmp_path, check=True)
    subprocess.run([str(tmp_path / "p")], check=True)
