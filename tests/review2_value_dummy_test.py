# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The generated wrapper takes the ``VALUE`` dummies of its entry and leaves the caller's variables alone."""

import ctypes

import numpy as np

from tests._util import build_sdfg
from tests.bindings.module_global_aos_struct_test import _build_module, _link_pair

_SOURCE = """
module value_mod
  use iso_c_binding
contains
  subroutine kern(n, x, s, k)
    integer(c_int), value :: n
    real(c_double), intent(inout) :: x(n)
    real(c_double), value :: s
    integer(c_int), value :: k
    integer :: i
    do i = 1, n
      x(i) = x(i) + s + k
    end do
    k = k + 1
    x(1) = x(1) + k
  end subroutine kern
end module value_mod
"""

# ``n`` and ``s`` are constants at the call, ``k`` a variable the kernel's assignment must not reach.
_DRIVER = """
subroutine {name}(x, k_after) bind(c, name='{name}')
  use iso_c_binding
  use {module}, only: {call}{extra}
  implicit none
  real(c_double), intent(inout) :: x(3)
  integer(c_int), intent(out) :: k_after
  k_after = 100
  call {call}(3_c_int, x, 10.0d0, k_after)
  {finalize}
end subroutine {name}
"""


def test_wrapper_takes_value_dummies_by_value(tmp_path):
    _builder, _sdfg, so_path, binding = _build_module(_SOURCE, "value_kern", "value_mod::kern", tmp_path)
    sdfg_driver = _DRIVER.format(
        name="run_sdfg",
        module="value_kern_dace_bindings",
        call="value_kern_dace",
        extra=", value_kern_dace_finalize",
        finalize="call value_kern_dace_finalize()",
    )
    ref_driver = _DRIVER.format(name="run_ref", module="value_mod", call="kern", extra="", finalize="")
    sdfg_lib, ref_lib = _link_pair(_SOURCE, "value_kern", sdfg_driver, ref_driver, so_path, binding, tmp_path)

    for run in (ref_lib.run_ref, sdfg_lib.run_sdfg):
        x = np.array([1.0, 2.0, 3.0])
        k_after = ctypes.c_int(0)
        run(x.ctypes.data_as(ctypes.c_void_p), ctypes.byref(k_after))
        np.testing.assert_array_equal(x, [212.0, 112.0, 113.0])
        assert k_after.value == 100


# Reproducer (never remove): `real, value :: s` was renamed like a local and read 0, bridge/extract_vars.cpp
def test_value_dummy_keeps_its_name_in_a_direct_call(tmp_path):
    sdfg = build_sdfg(_SOURCE, tmp_path, name="kern", entry="value_mod::kern").build()
    x = np.array([1.0, 2.0, 3.0])
    sdfg(n=3, x=x, s=10.0, k=100)
    np.testing.assert_array_equal(x, [212.0, 112.0, 113.0])
