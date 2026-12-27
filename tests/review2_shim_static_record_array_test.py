# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``bind(c)`` shim on a member that is a fixed-size array of records."""

import shutil
import subprocess
from pathlib import Path

import pytest

from dace_fortran.bindings import (
    DerivedType,
    Member,
    OriginalArg,
    OriginalInterface,
    UnsupportedShimInterfaceError,
    emit_bind_c_shim,
)

_MODULES = """
module mo_t
  use iso_c_binding
  type vt
    real(c_double) :: a
  end type
  type t_s
    type(vt) :: m(0:2)
  end type
end module
module kern_dace_bindings
  use mo_t
contains
  subroutine kern_dace(s)
    type(t_s), intent(inout), target :: s
    integer :: i
    do i = 0, 2
      s%m(i)%a = s%m(i)%a + 10 * (i + 1)
    end do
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
    subroutine kern_c(n, a) bind(c, name='kern_c')
      import
      integer(c_int), value :: n
      real(c_double) :: a(3)
    end subroutine
  end interface
  real(c_double) :: a(3) = [1, 2, 3]
  call kern_c(3, a)
  if (any(a /= [11, 22, 33])) error stop "the records did not come back"
end program
"""


def _interface(element_members: tuple[Member, ...]) -> OriginalInterface:
    return OriginalInterface(
        entry="kern",
        args=(OriginalArg(name="s", fortran_type="type(t_s)", rank=0, intent="inout", struct_type="t_s"),),
        struct_types={
            "t_s": DerivedType("t_s", "mo_t", (Member("m", "type(vt)", 1, ("3",), struct_name="vt"),)),
            "vt": DerivedType("vt", "mo_t", element_members),
        },
        used_modules={"mo_t": ("t_s", "vt")},
    )


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="needs gfortran")
def test_fixed_size_record_array_member_goes_through(tmp_path: Path):
    shim = emit_bind_c_shim(_interface((Member("a", "real(c_double)", 0),)), tmp_path / "kern_c.f90")
    (tmp_path / "mods.f90").write_text(_MODULES)
    (tmp_path / "main.f90").write_text(_MAIN)
    subprocess.run(["gfortran", "mods.f90", shim.name, "main.f90", "-o", "p"], cwd=tmp_path, check=True)
    subprocess.run([str(tmp_path / "p")], check=True)


def test_fixed_size_array_of_container_records_is_refused(tmp_path: Path):
    """A record with an allocatable member is passed for one element only, so a fixed-size array of it is refused."""
    iface = _interface((Member("a", "real(c_double)", 1, ("?",), alloc="allocatable"),))
    with pytest.raises(UnsupportedShimInterfaceError, match="s%m"):
        emit_bind_c_shim(iface, tmp_path / "kern_c.f90")
