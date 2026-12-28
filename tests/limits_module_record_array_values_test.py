# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: a module record array with lower bound -1 was gathered and scattered from index 1."""

import ctypes

import numpy as np
import pytest

from tests.bindings.module_global_aos_struct_test import _build_module, _link_pair

SOURCE = """
module g_bounds_mod
  implicit none
  type :: cell
    real(8) :: a
  end type cell
  {declaration}
contains
  subroutine shift(i, seen)
    integer, intent(in) :: i
    real(8), intent(inout) :: seen
    seen = g(i)%a
    g(i)%a = seen + 100.0d0
  end subroutine shift
end module g_bounds_mod
"""

DRIVER = """
subroutine {name}(i, seen, after) bind(c, name='{name}')
  use iso_c_binding
  use g_bounds_mod, only: g{imports}
  implicit none
  integer(c_int), value :: i
  real(c_double), intent(inout) :: seen
  real(c_double), intent(out) :: after(3)
  integer :: j
  {allocate}
  do j = -1, 1
    g(j)%a = 10.0d0 * j
  end do
  call {call}(i, seen)
  {finalize}
  do j = -1, 1
    after(j + 2) = g(j)%a
  end do
end subroutine {name}
"""


# Reproducer (never remove): g(-1:1) gathered from g(1:3), bindings/block_builders.py
@pytest.mark.parametrize(
    ("declaration", "allocate"),
    [
        ("type(cell) :: g(-1:1)", ""),
        ("type(cell), allocatable :: g(:)", "if (.not. allocated(g)) allocate(g(-1:1))"),
    ],
    ids=["static", "allocatable"],
)
def test_module_record_array_below_one_reads_and_writes_the_named_record(tmp_path, declaration, allocate):
    library = "shift_allocatable" if allocate else "shift_static"
    source = SOURCE.format(declaration=declaration)
    _builder, _sdfg, so_path, binding = _build_module(source, library, "g_bounds_mod::shift", tmp_path)
    sdfg_driver = DRIVER.format(
        name="run_sdfg",
        imports=f"\n  use {library}_dace_bindings, only: {library}_dace, {library}_dace_finalize",
        allocate=allocate,
        call=f"{library}_dace",
        finalize=f"call {library}_dace_finalize()",
    )
    ref_driver = DRIVER.format(name="run_ref", imports=", shift", allocate=allocate, call="shift", finalize="")
    sdfg_lib, ref_lib = _link_pair(source, library, sdfg_driver, ref_driver, so_path, binding, tmp_path)

    for run in (ref_lib.run_ref, sdfg_lib.run_sdfg):
        seen = ctypes.c_double(0.0)
        after = np.zeros(3)
        run(ctypes.c_int(-1), ctypes.byref(seen), after.ctypes.data_as(ctypes.c_void_p))
        assert seen.value == -10.0
        np.testing.assert_array_equal(after, [90.0, 0.0, 10.0])
