# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: ``g%k = expr`` allocates an unallocated member, but the binding handed the kernel a one-element buffer."""

from tests.bindings.module_global_aos_struct_test import _build_module

SOURCE = """
module g_assign_mod
  implicit none
  type :: holder
    real(8), allocatable :: k(:)
  end type holder
  type(holder) :: g
contains
  subroutine assign_member(n)
    integer, intent(in) :: n
    integer :: i
    g%k = [(2.0d0 * i, i = 1, n)]
  end subroutine assign_member
end module g_assign_mod
"""


# Reproducer (never remove): a one-element buffer for a member the assignment allocates, bridge/extract_vars.cpp
def test_assigning_an_unallocated_member_stops_the_call(tmp_path):
    _builder, _sdfg, _so_path, binding = _build_module(SOURCE, "assign_member", "g_assign_mod::assign_member", tmp_path)
    assert "error stop 'g%k is not allocated: the caller has to allocate it before the call'" in binding.read_text()
