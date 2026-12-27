# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: a module array the kernel allocates with a lower bound other than 1 was refused without any bindings."""

import ctypes
import subprocess
import sys
from pathlib import Path

import dace
import numpy as np
import pytest

from dace_fortran.bindings import OriginalInterface, emit_bindings
from dace_fortran.bindings.flatten_plan import FlattenPlan
from dace_fortran.bindings.frozen_signature import FrozenArg, FrozenArgKind, FrozenSignature, get_frozen_signature
from tests._util import build_sdfg
from tests.bindings.module_global_aos_struct_test import _build_module, _link_pair

MEMBER_SOURCE = """
module lb_alloc_mod
  implicit none
  type :: holder
    real(8), allocatable :: k(:)
  end type holder
  type(holder) :: g
contains
  subroutine fill_lb_member(n)
    integer, intent(in) :: n
    integer :: i
    if (.not. allocated(g%k)) allocate(g%k(-n:n))
    do i = -n, n
      g%k(i) = 10.0d0 * i
    end do
  end subroutine fill_lb_member
end module lb_alloc_mod
"""

DRIVER = """
subroutine {name}(kout) bind(c, name='{name}')
  use iso_c_binding
  use lb_alloc_mod, only: g{only}
{use}
  implicit none
  real(c_double), intent(out) :: kout(5)
  if (allocated(g%k)) deallocate(g%k)
  allocate(g%k(-2:2))
  g%k = -1.0d0
  call {call}(2)
{finalize}
  kout = g%k
end subroutine {name}
"""


# Reproducer (never remove): `allocate(g%k(-n:n))` of a single record was refused, bridge/extract_vars.cpp
def test_bindings_write_a_member_the_kernel_would_allocate_from_minus_n(tmp_path):
    _builder, _sdfg, so_path, binding = _build_module(
        MEMBER_SOURCE, "fill_lb_member", "lb_alloc_mod::fill_lb_member", tmp_path
    )
    driver = DRIVER.format(
        name="run_fill",
        only="",
        use="  use fill_lb_member_dace_bindings, only: fill_lb_member_dace, fill_lb_member_dace_finalize",
        call="fill_lb_member_dace",
        finalize="  call fill_lb_member_dace_finalize()",
    )
    reference = DRIVER.format(name="run_fill_ref", only=", fill_lb_member", use="", call="fill_lb_member", finalize="")
    sdfg_lib, ref_lib = _link_pair(MEMBER_SOURCE, "fill_lb_member", driver, reference, so_path, binding, tmp_path)
    for run in (ref_lib.run_fill_ref, sdfg_lib.run_fill):
        kout = np.zeros(5)
        run(kout.ctypes.data_as(ctypes.c_void_p))
        np.testing.assert_array_equal(kout, [-20.0, -10.0, 0.0, 10.0, 20.0])


ARRAY_SOURCE = """
module lb_array_mod
  implicit none
  real(8), allocatable :: a(:)
contains
  subroutine fill()
    integer :: i
    allocate(a(-2:2))
    do i = -2, 2
      a(i) = 10.0d0 * i
    end do
  end subroutine fill
end module lb_array_mod
"""


# Reproducer (never remove): the SDFG alone was refused for what only the bindings cannot do, bridge/extract_vars.cpp
def test_the_sdfg_indexes_an_allocated_module_array_from_its_lower_bound(tmp_path):
    sdfg = build_sdfg(ARRAY_SOURCE, tmp_path, name="fill", entry="lb_array_mod::fill").build()
    a = np.zeros(5)
    sdfg(a=a)
    np.testing.assert_array_equal(a, [-20.0, -10.0, 0.0, 10.0, 20.0])
    reasons = [arg.unbindable_reason for arg in get_frozen_signature(sdfg).args if arg.unbindable_reason]
    assert len(reasons) == 1 and "with lower bound -2 in dimension 1" in reasons[0]


def test_bindings_are_refused_for_an_argument_they_cannot_hand_back(tmp_path: Path):
    arg = FrozenArg(
        fortran_name="a",
        sdfg_name="a",
        kind=FrozenArgKind.ARRAY,
        dtype="float64",
        rank=1,
        unbindable_reason="ALLOCATE of 'a' with lower bound -2 in dimension 1",
    )
    frozen = FrozenSignature(entry="k", mangled="_QPk", args=(arg,), free_symbols=())
    with pytest.raises(ValueError, match="with lower bound -2"):
        emit_bindings(frozen, OriginalInterface(entry="k", args=()), FlattenPlan(entries=()), tmp_path / "k.f90")


DUMMY_SOURCE = """
subroutine main(n, x)
  implicit none
  integer, intent(in) :: n
  integer, allocatable, intent(inout) :: x(:)
  integer :: i
  deallocate(x)
  allocate(x(0:n - 1))
  do i = 0, n - 1
    x(i) = i + 1
  end do
end subroutine main
"""

CALL_SAVED = """
import sys
import numpy as np
import dace
import dace_fortran  # registers the builder's library nodes for code generation
sdfg = dace.SDFG.from_file(sys.argv[1])
sdfg(n=4, x=np.zeros(4, dtype=np.int32), x_d0=4, offset_x_d0=1)
print("no abort")
"""


def test_an_allocate_with_the_lower_bound_of_the_caller_runs(tmp_path):
    sdfg = build_sdfg(DUMMY_SOURCE, tmp_path, name="main").build()
    x = np.zeros(4, dtype=np.int32)
    sdfg(n=4, x=x, x_d0=4, offset_x_d0=0)
    np.testing.assert_array_equal(x, [1, 2, 3, 4])


# Reproducer (never remove): `allocate(x(0:n-1))` over a buffer that starts at 1 shifted every element, ast/dispatch.cpp
def test_an_allocate_with_another_lower_bound_stops_the_program(tmp_path):
    sdfg = build_sdfg(DUMMY_SOURCE, tmp_path, name="main").build()
    saved = tmp_path / "kernel.sdfg"
    sdfg.save(str(saved))
    run = subprocess.run(
        [sys.executable, "-c", CALL_SAVED, str(saved)],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode != 0
    assert "'x', a caller-owned array (dimension 0) gives lower bound 0, the caller buffer starts at 1" in run.stdout
    assert "no abort" not in run.stdout


REALLOCATED_MEMBER_SOURCE = """
module lb_member_mod
  implicit none
  type :: holder
    real(8), allocatable :: k(:)
  end type holder
  type(holder) :: g
contains
  subroutine refill(n)
    integer, intent(in) :: n
    deallocate(g%k)
    allocate(g%k(-n:n))
    g%k(-n) = 1.0d0
  end subroutine refill
end module lb_member_mod
"""


# Reproducer (never remove): the extents of 1:2n+1 and -n:n match, so the write went before the caller's buffer
def test_a_reallocated_record_member_is_checked_for_its_lower_bound(tmp_path):
    sdfg = build_sdfg(REALLOCATED_MEMBER_SOURCE, tmp_path, name="refill", entry="lb_member_mod::refill").build()
    guards = [
        node.code.as_string
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.Tasklet) and "abort()" in node.code.as_string
    ]
    assert any("offset_g_k_d0" in code for code in guards)
