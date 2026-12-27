# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A struct member the host declares polymorphic is read through its concrete type.

ICON 2026.04 declares ``t_patch % comm_pat_c`` as ``CLASS(t_comm_pattern), POINTER``; the abstract type has no
components. The solve_nh SDFG is built from a checkpoint that declares the concrete ``t_comm_pattern_orig``, so the
binding read ``p_patch%comm_pat_c%pelist_recv`` and gfortran refused it ("'pelist_recv' is not a member of the
't_comm_pattern' structure", ault job 933251). With a downcast the wrapper binds a pointer of the concrete type once.
"""

import subprocess
from pathlib import Path

from dace_fortran.bindings.block_builders import apply_downcasts

DOWNCASTS = {"p_patch%comm_pat_c": ("mo_comm", "t_comm_orig")}
HEAD = "    integer(c_int) :: n_recv\n"
BODY = (
    "    if (associated(p_patch%comm_pat_c)) then\n"
    "      offset_pelist_recv = int(lbound(p_patch%comm_pat_c%pelist_recv, dim=1), c_int)\n"
    "    end if\n"
    "    n_recv = int(p_patch%comm_pat_c%n_recv, c_int)\n"
)

HOST = """\
module mo_comm
  implicit none
  type, abstract :: t_comm
  end type t_comm
  type, extends(t_comm) :: t_comm_orig
    integer :: n_recv = 3
    integer, allocatable :: pelist_recv(:)
  end type t_comm_orig
  type :: t_patch
    class(t_comm), pointer :: comm_pat_c => null()
  end type t_patch
end module mo_comm
"""


def test_components_under_a_downcast_path_are_read_through_the_concrete_pointer() -> None:
    head, body = apply_downcasts("solve_nh", HEAD, BODY, DOWNCASTS)

    assert "type(t_comm_orig), pointer :: dc__p_patch_comm_pat_c" in head
    assert "lbound(dc__p_patch_comm_pat_c%pelist_recv, dim=1)" in body
    assert "n_recv = int(dc__p_patch_comm_pat_c%n_recv, c_int)" in body
    assert "p_patch%comm_pat_c%" not in body
    # the presence guard still asks the host's own pointer
    assert "if (associated(p_patch%comm_pat_c)) then" in body
    assert body.index("type is (t_comm_orig)") < body.index("offset_pelist_recv =")


def test_the_downcast_wrapper_compiles_and_reads_the_concrete_components(tmp_path: Path) -> None:
    head, body = apply_downcasts("solve_nh", HEAD, BODY, DOWNCASTS)
    program = f"""{HOST}
program main
  use, intrinsic :: iso_c_binding
  use mo_comm
  implicit none
  type(t_patch), target :: p_patch
  type(t_comm_orig), pointer :: pattern
  integer(c_int) :: offset_pelist_recv
{head}
  allocate(pattern)
  allocate(pattern%pelist_recv(0:4))
  p_patch%comm_pat_c => pattern
{body}
  print '(2i4)', offset_pelist_recv, n_recv
end program main
"""
    (tmp_path / "main.f90").write_text(program)
    subprocess.run(["gfortran", "main.f90", "-o", "main"], cwd=tmp_path, check=True)
    out = subprocess.run(["./main"], cwd=tmp_path, check=True, capture_output=True, text=True).stdout.split()

    assert out == ["0", "3"]
