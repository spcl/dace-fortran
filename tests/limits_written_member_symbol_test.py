# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: a written scalar record member that is a symbol was read stale or never reached the caller."""

import ctypes
from pathlib import Path

import numpy as np
import pytest

from dace_fortran.bindings import OriginalInterface, emit_bindings
from dace_fortran.bindings.flatten_plan import FlattenPlan
from dace_fortran.bindings.frozen_signature import FrozenSignature
from dace_fortran.symbol_writeback import assignable_member, record_member_targets
from tests.bindings.module_global_aos_struct_test import _build_module, _link_pair

MODULE = """
module {name}_mod
  implicit none
  type :: t_i
    integer :: m
  end type t_i
  type :: t_s
    integer :: n, k
    type(t_i) :: a
  end type t_s
  type(t_s) :: g
contains
  subroutine kern({dummies}x, lower)
{declarations}
    real(8), intent(inout) :: x(4)
    integer, intent(in) :: lower
    integer :: i
    if (lower == 1) then
      {record}%n = {record}%n - 1
      {record}%k = {record}%k - 1
      {record}%a%m = {record}%a%m + 1
    end if
    do i = {record}%a%m, {record}%n
      x(i) = x(i) + 1.0d0
    end do
    ! ``k`` is only an index and a condition, never a bound.
    x({record}%k) = x({record}%k) + 10.0d0
    if ({record}%k < 3) x(4) = x(4) + 100.0d0
  end subroutine kern
end module {name}_mod
"""

DRIVER = """
subroutine {symbol}(lower, after, x) bind(c, name='{symbol}')
  use iso_c_binding
  use {name}_mod, only: {only}
{use}
  implicit none
  integer(c_int), value :: lower
  integer(c_int), intent(out) :: after
  real(c_double), intent(inout) :: x(4)
{local}
  {record}%n = 3
  {record}%k = 3
  {record}%a%m = 1
  call {call}({actuals}x, lower)
{finalize}
  after = 100 * {record}%n + 10 * {record}%k + {record}%a%m
end subroutine {symbol}
"""

CASES = {
    "limit_member_dummy": dict(
        dummies="s, ",
        declarations="    type(t_s), intent(inout) :: s",
        record="s",
        local="  type(t_s) :: s",
        actuals="s, ",
        only="t_s",
    ),
    "limit_member_module": dict(dummies="", declarations="", record="g", local="", actuals="", only="g"),
}


# Reproducer (never remove): `s%n = s%n - 1` stayed inside the kernel, builder/__init__.py
# Reproducer (never remove): `do i = 1, g%n` and `x(g%k)` read the value on entry, bridge/ast/dispatch.cpp, assigns.cpp
@pytest.mark.parametrize("name", list(CASES))
def test_a_written_member_is_read_and_handed_back(tmp_path, name):
    case = dict(CASES[name], name=name)
    source = MODULE.format(**case)
    _builder, _sdfg, so_path, binding = _build_module(source, name, f"{name}_mod::kern", tmp_path)
    driver = DRIVER.format(
        symbol="run_sdfg",
        use=f"  use {name}_dace_bindings, only: {name}_dace, {name}_dace_finalize",
        call=f"{name}_dace",
        finalize=f"  call {name}_dace_finalize()",
        **case,
    )
    reference = DRIVER.format(
        symbol="run_ref",
        use=f"  use {name}_mod, only: kern",
        call="kern",
        finalize="",
        **case,
    )
    sdfg_lib, ref_lib = _link_pair(source, name, driver, reference, so_path, binding, tmp_path)
    # Written on one path only: the other one keeps the value on entry.
    for lower, members, x_expected in ((1, 222, [0.0, 11.0, 0.0, 100.0]), (0, 331, [1.0, 1.0, 11.0, 0.0])):
        for run in (ref_lib.run_ref, sdfg_lib.run_sdfg):
            after = ctypes.c_int(0)
            x = np.zeros(4)
            run(ctypes.c_int(lower), ctypes.byref(after), x.ctypes.data_as(ctypes.c_void_p))
            assert after.value == members
            np.testing.assert_array_equal(x, x_expected)


def test_the_members_of_a_written_record_dummy_are_listed():
    def entry(read: str) -> dict:
        return {"recipe": {"rank": 0, "flat_names": [read.replace("%", "_")], "read_exprs": [read]}}

    plan = {"entries": [entry("s%a%n"), entry("fixed%n"), entry("local%n")]}
    assert record_member_targets(plan, {"s": "", "fixed": "in"}) == {"s_a_n": "s%a%n"}
    assert assignable_member("s%a%n")
    assert not assignable_member("s%a(2)%n")


# Reproducer (never remove): a write no wrapper can hand back was dropped, bindings/emit_bindings.py
def test_bindings_are_refused_for_a_write_they_cannot_hand_back(tmp_path: Path):
    reason = "the kernel writes the record member read as 's%a(2)%n', which the bindings cannot assign to"
    frozen = FrozenSignature(entry="k", mangled="_QPk", args=(), free_symbols=(), unbindable_locals=(reason,))
    with pytest.raises(ValueError, match="which the bindings cannot assign to"):
        emit_bindings(frozen, OriginalInterface(entry="k", args=()), FlattenPlan(entries=()), tmp_path / "k.f90")
