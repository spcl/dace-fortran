# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: a member the kernel allocates in a module array of records the caller allocated was silently not handed back."""

import ctypes
import subprocess
import sys

import numpy as np
import pytest

from dace_fortran.bindings import OriginalInterface, emit_bindings
from dace_fortran.bindings.flatten_plan import FlattenPlan
from dace_fortran.bindings.frozen_signature import get_frozen_signature
from tests._util import build_sdfg
from tests.bindings.module_global_aos_struct_test import _build_module, _link_pair

SOURCE = """
module packets
  implicit none
  type packet
    real(8), allocatable :: w(:)
  end type
  type(packet), allocatable :: p(:)
end module

module m
  implicit none
contains
  subroutine k(n, cnt, out)
    use packets, only: p
    integer, intent(in) :: n
    integer, intent(in) :: cnt(n)
    real(8), intent(out) :: out
    integer :: i
    out = 0
    do i = 1, n
      allocate(p(i) % w(cnt(i)))
      p(i) % w = i
      out = out + sum(p(i) % w)
{same_iteration}
    end do
{afterwards}
  end subroutine
end module
"""

LOST_MEMBER = "ALLOCATE of 'p%w' without a DEALLOCATE"
KEPT = {
    "kept": ("", "", LOST_MEMBER),
    "one_left": ("", "    do i = 1, n - 1\n      deallocate(p(i) % w)\n    end do", LOST_MEMBER),
    "whole_array": ("", "    deallocate(p)", "DEALLOCATE of 'p' is not handed back"),
}
RELEASED = {
    "same_iteration": ("      deallocate(p(i) % w)", ""),
    "second_loop": ("", "    do i = 1, n\n      if (allocated(p(i) % w)) deallocate(p(i) % w)\n    end do"),
}


def _build_and_run(tmp_path, name: str, same_iteration: str, afterwards: str):
    source = SOURCE.format(same_iteration=same_iteration, afterwards=afterwards)
    sdfg = build_sdfg(source, tmp_path, name=f"hand_back_{name}", entry="m::k").build()
    cnt = np.array([3, 1, 4, 2], dtype=np.int32)
    out = np.zeros(1)
    sdfg(n=cnt.size, cnt=cnt, out=out, p_d0=cnt.size)
    assert out[0] == sum(i * c for i, c in enumerate(cnt, start=1))
    return get_frozen_signature(sdfg)


# Reproducer (never remove): the bindings dropped `p(i)%w`, which the caller then found unallocated, passes/RaggedAos.cpp
@pytest.mark.parametrize("name", KEPT)
def test_bindings_are_refused_for_a_member_left_in_the_callers_records(tmp_path, name):
    same_iteration, afterwards, refusal = KEPT[name]
    frozen = _build_and_run(tmp_path, name, same_iteration, afterwards)
    with pytest.raises(ValueError, match=refusal):
        emit_bindings(frozen, OriginalInterface(entry="k", args=()), FlattenPlan(entries=()), tmp_path / "k.f90")


@pytest.mark.parametrize("name", RELEASED)
def test_a_member_released_before_the_return_is_no_loss(tmp_path, name):
    assert _build_and_run(tmp_path, name, *RELEASED[name]).unbindable_locals == ()


DRIVER = """
subroutine {name}(first, out) bind(c, name='{name}')
  use iso_c_binding
  use packets, only: p
  use {module}, only: {imports}
  implicit none
  integer(c_int), value :: first
  real(c_double), intent(out) :: out
  integer(c_int) :: cnt(4)
  cnt = [3, 1, 4, 2]
  allocate(p(first:first + 3))
  call {call}(4_c_int, cnt, out)
{finalize}
  deallocate(p)
end subroutine
"""


# Reproducer (never remove): records the host allocated from 0 were indexed from 1, passes/RaggedAos.cpp and bindings/
def test_bindings_stop_for_host_records_from_another_lower_bound(tmp_path):
    source = SOURCE.format(same_iteration=RELEASED["same_iteration"][0], afterwards="")
    name = "hand_back_bounds"
    _builder, _sdfg, so_path, binding = _build_module(source, name, "m::k", tmp_path)
    sdfg_driver = DRIVER.format(
        name="run_sdfg",
        module=f"{name}_dace_bindings",
        imports=f"{name}_dace, {name}_dace_finalize",
        call=f"{name}_dace",
        finalize=f"  call {name}_dace_finalize()",
    )
    ref_driver = DRIVER.format(name="run_ref", module="m", imports="k", call="k", finalize="")
    sdfg_lib, ref_lib = _link_pair(source, name, sdfg_driver, ref_driver, so_path, binding, tmp_path)
    results = []
    for run in (ref_lib.run_ref, sdfg_lib.run_sdfg):
        out = ctypes.c_double()
        run(ctypes.c_int(1), ctypes.byref(out))
        results.append(out.value)
    assert results[1] == results[0]

    script = (
        "import ctypes, sys; lib = ctypes.CDLL(sys.argv[1]); "
        "lib.run_sdfg(ctypes.c_int(0), ctypes.byref(ctypes.c_double()))"
    )
    run = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "sdfg_build" / f"{name}_sdfg.so")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode != 0
    assert "p: a lower bound other than 1 is not supported" in run.stderr
