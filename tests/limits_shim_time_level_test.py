# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: the ``bind(c)`` shim rebuilt time-level records and their members from index 1."""

import shutil
import subprocess
from pathlib import Path

import pytest

from dace_fortran.bindings import DerivedType, FlattenPlan, Member, OriginalArg, OriginalInterface, emit_bind_c_shim

_MODULES = """
module mo_limit_levels
  use iso_c_binding
  type t_prog
    real(c_double), allocatable :: rho(:)
  end type
  type t_state
    type(t_prog), allocatable :: prog(:)
  end type
end module
module kern_dace_bindings
  use iso_c_binding
  use mo_limit_levels
contains
  subroutine kern_dace(s, nnow, nnew)
    type(t_state), intent(inout), target :: s
    integer(c_int), intent(in) :: nnow, nnew
    if (lbound(s%prog(nnow)%rho, 1) /= 0) error stop "member lower bound lost"
    s%prog(nnew)%rho(0:2) = s%prog(nnow)%rho(0:2) + 1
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
    subroutine kern_c(new_lb, new_d, new_p, now_lb, now_d, now_p, nnow, nnew) bind(c, name='kern_c')
      import
      integer(c_int), value :: new_lb, new_d, now_lb, now_d, nnow, nnew
      type(c_ptr), value :: new_p, now_p
    end subroutine
  end interface
  real(c_double), target :: now(0:2) = [1, 2, 3], new(0:2) = 0
  integer(c_int) :: level
  character(8) :: arg
  call get_command_argument(1, arg)
  read (arg, *) level
  call kern_c(0, 3, c_loc(new), 0, 3, c_loc(now), level, 2)
  if (any(new /= [2, 3, 4])) error stop "values"
end program
"""


def _lane(sym: str) -> dict:
    return {
        "outer_expr": f"s%prog({sym})%rho",
        "outer_type": "!fir.ref<!fir.array<?xf64>>",
        "writeback_intent": "inout",
        "recipe": {
            "flat_names": [f"s_prog_{sym}_rho"],
            "read_exprs": [f"s%prog({sym})%rho($i1)"],
            "write_expr": "",
            "rank": 1,
            "shape_exprs": [f"size(s%prog({sym})%rho, dim=1)"],
            "aliasable": True,
            "scratch_dtype": "float64",
            "aos_alloc": False,
        },
    }


@pytest.fixture
def program(tmp_path: Path) -> Path:
    if shutil.which("gfortran") is None:
        pytest.skip("needs gfortran")
    iface = OriginalInterface(
        entry="kern",
        args=(
            OriginalArg(name="s", fortran_type="type(t_state)", rank=0, intent="inout", struct_type="t_state"),
            OriginalArg(name="nnow", fortran_type="integer(c_int)", rank=0, intent="in"),
            OriginalArg(name="nnew", fortran_type="integer(c_int)", rank=0, intent="in"),
        ),
        struct_types={
            "t_state": DerivedType(
                "t_state",
                "mo_limit_levels",
                (Member("prog", "type(t_prog)", 1, shape=(":",), struct_name="t_prog", alloc="allocatable"),),
            ),
            "t_prog": DerivedType(
                "t_prog", "mo_limit_levels", (Member("rho", "real(c_double)", 1, shape=(":",), alloc="allocatable"),)
            ),
        },
        used_modules={"mo_limit_levels": ("t_state", "t_prog")},
    )
    plan = FlattenPlan.from_dict({"entries": [_lane("nnow"), _lane("nnew")]})
    shim = emit_bind_c_shim(iface, tmp_path / "kern_c.f90", plan=plan)
    (tmp_path / "mods.f90").write_text(_MODULES)
    (tmp_path / "main.f90").write_text(_MAIN)
    subprocess.run(
        ["gfortran", "-ffree-line-length-none", "mods.f90", shim.name, "main.f90", "-o", "p"], cwd=tmp_path, check=True
    )
    return tmp_path / "p"


# Reproducer (never remove): a member rho(0:n) of prog(nnow) arrived with lower bound 1, bindings/bind_c_shim.py
def test_a_time_level_member_keeps_its_lower_bound(program):
    subprocess.run([program, "1"], check=True)


# Reproducer (never remove): prog(0) was written outside the records rebuilt from 1, bindings/bind_c_shim.py
def test_a_time_level_below_one_stops_the_program(program):
    run = subprocess.run([program, "0"], capture_output=True, text=True, check=False)
    assert run.returncode != 0
    assert "s%prog: a time level below 1 is not supported" in run.stderr
