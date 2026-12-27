# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bindings of a scalar struct global whose allocatable member the kernel allocates itself."""

import ctypes

import numpy as np

from tests.bindings.module_global_aos_struct_test import _build_module, _link_pair

SOURCE = """
module g_member_mod
  implicit none
  type :: holder
    real(8), allocatable :: k(:)
  end type holder
  type(holder) :: g
contains
  subroutine fill_member(n)
    integer, intent(in) :: n
    integer :: i
    if (.not. allocated(g%k)) allocate(g%k(n))
    do i = 1, n
      g%k(i) = 2.0d0 * i
    end do
  end subroutine fill_member
end module g_member_mod
"""
ENTRY = "g_member_mod::fill_member"

DRIVER = """
subroutine run_fill(n, kout) bind(c, name='run_fill')
  use iso_c_binding
  use g_member_mod, only: g
  use fill_member_dace_bindings, only: fill_member_dace, fill_member_dace_finalize
  implicit none
  integer(c_int), value :: n
  real(c_double), intent(out) :: kout(n)
  if (allocated(g%k)) deallocate(g%k)
  allocate(g%k(n))
  g%k = -1.0d0
  call fill_member_dace(n)
  call fill_member_dace_finalize()
  kout = g%k
end subroutine run_fill
"""

REF_DRIVER = """
subroutine run_fill_ref(n, kout) bind(c, name='run_fill_ref')
  use iso_c_binding
  use g_member_mod, only: g, fill_member
  implicit none
  integer(c_int), value :: n
  real(c_double), intent(out) :: kout(n)
  if (allocated(g%k)) deallocate(g%k)
  allocate(g%k(n))
  g%k = -1.0d0
  call fill_member(n)
  kout = g%k
end subroutine run_fill_ref
"""


def test_member_the_host_allocated_is_written_back(tmp_path):
    """The kernel's own ``allocate`` is guarded away, so its writes must reach the host's member."""
    _builder, _sdfg, so_path, binding = _build_module(SOURCE, "fill_member", ENTRY, tmp_path)
    sdfg_lib, ref_lib = _link_pair(SOURCE, "fill_member", DRIVER, REF_DRIVER, so_path, binding, tmp_path)

    n = 6
    for run in (ref_lib.run_fill_ref, sdfg_lib.run_fill):
        kout = np.zeros(n)
        run(ctypes.c_int(n), kout.ctypes.data_as(ctypes.c_void_p))
        np.testing.assert_array_equal(kout, 2.0 * np.arange(1, n + 1))


# Reproducer (never remove): one-element buffer for an unallocated member the kernel allocates, bridge/extract_vars.cpp
def test_member_the_kernel_allocates_stops_the_call_while_the_host_has_not(tmp_path):
    """Bug: an unallocated ``g%k`` got a one-element buffer for the kernel to overrun, and nothing was written back."""
    _builder, _sdfg, _so_path, binding = _build_module(SOURCE, "fill_member", ENTRY, tmp_path)
    text = binding.read_text()
    assert "error stop 'g%k is not allocated: the caller has to allocate it before the call'" in text
    assert "allocate(g_k(1))" not in text
