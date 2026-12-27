# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: a written dummy or module integer that is also a bound or an extent never reached the caller."""

import ctypes

import numpy as np

from tests.bindings.module_global_aos_struct_test import _build_module, _link_pair

# `n_out` is taken, so the argument for `n` needs another name.
SOURCE = """
module sizes_mod
  implicit none
  integer :: calls = 1
contains
  subroutine kern(n, m, a, n_out)
    integer, intent(inout) :: n
    integer, intent(out) :: m
    real(8), intent(inout) :: a(n, 3)
    real(8), intent(inout) :: n_out(3)
    integer :: i
    n = n - 1
    m = 2
    calls = calls + 2
    do i = 1, calls
      n_out(i) = n_out(i) + 1.0d0
    end do
    do i = 1, m
      a(i, 1) = 5.0d0
    end do
  end subroutine kern
end module sizes_mod
"""

DRIVER = """
subroutine {name}(results) bind(c, name='{name}')
  use iso_c_binding
  use sizes_mod, only: calls{imports}
  implicit none
  real(c_double), intent(out) :: results(7)
  integer(c_int) :: n, m
  real(c_double) :: a(4, 3), bumped(3)
  calls = 1
  n = 4
  m = -1
  a = 0.0d0
  bumped = 0.0d0
  call {call}(n, m, a, bumped)
  {finalize}
  results = [real(n, c_double), real(m, c_double), real(calls, c_double), sum(a), bumped]
end subroutine {name}
"""


# Reproducer (never remove): the caller kept the old `n`, `m` and `calls`, symbol_writeback.py
def test_written_bounds_and_extents_reach_the_caller(tmp_path):
    library = "sizes_writeback"
    _builder, _sdfg, so_path, binding = _build_module(SOURCE, library, "sizes_mod::kern", tmp_path)
    sdfg_driver = DRIVER.format(
        name="run_sdfg",
        imports=f"\n  use {library}_dace_bindings, only: {library}_dace, {library}_dace_finalize",
        call=f"{library}_dace",
        finalize=f"call {library}_dace_finalize()",
    )
    ref_driver = DRIVER.format(name="run_ref", imports=", kern", call="kern", finalize="")
    sdfg_lib, ref_lib = _link_pair(SOURCE, library, sdfg_driver, ref_driver, so_path, binding, tmp_path)

    for run in (ref_lib.run_ref, sdfg_lib.run_sdfg):
        results = np.zeros(7)
        run(results.ctypes.data_as(ctypes.c_void_p))
        np.testing.assert_array_equal(results, [3.0, 2.0, 3.0, 10.0, 1.0, 1.0, 1.0])
