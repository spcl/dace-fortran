# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A module array allocated and freed by a callee that is inlined at several places, always with the same extent."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg

SOURCE = """
module tab_mod
  implicit none
  integer, allocatable :: tab(:)
contains
  subroutine fill(n)
    integer, intent(in) :: n
    integer :: i
    allocate(tab(n))
    do i = 1, n
      tab(i) = i
    end do
  end subroutine
  subroutine k(n, m, out)
    integer, intent(in) :: n, m
    integer, intent(inout) :: out(3)
    integer :: it
    do it = 1, m
      call fill(n)
      out(1) = out(1) + sum(tab)
      deallocate(tab)
    end do
    if (m > 1) then
      call fill(n)
      out(2) = tab(n)
      deallocate(tab)
    end if
    call fill(n)
    out(3) = tab(1) + tab(n)
    deallocate(tab)
  end subroutine
end module
"""


# Reproducer (never remove): the extent symbol was assigned at every inlined ALLOCATE (QE h_psi's nij_type)
def test_an_extent_every_allocate_agrees_on_is_assigned_once(tmp_path: Path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="k", entry="tab_mod::k").build()

    assigned = [name for edge in sdfg.all_interstate_edges() for name in edge.data.assignments]
    assert assigned.count("tab_d0") <= 1
    out = np.zeros(3, dtype=np.int32)
    sdfg(n=4, m=3, out=out)
    np.testing.assert_array_equal(out, [30, 4, 5])


RESIZED = """
module resized_mod
  implicit none
  integer, allocatable :: tab(:)
contains
  subroutine fill(n)
    integer, intent(in) :: n
    integer :: i
    allocate(tab(n))
    do i = 1, n
      tab(i) = i
    end do
  end subroutine
  subroutine k(n, m, out)
    integer, intent(in) :: n, m
    integer, intent(inout) :: out(3)
    integer :: it
    if (m > 1) then
      call fill(n)
      out(1) = sum(tab)
      deallocate(tab)
    end if
    do it = 1, m
      call fill(it * n)
      out(2) = out(2) + sum(tab)
      deallocate(tab)
    end do
    call fill(n + m)
    out(3) = tab(1) + tab(n + m)
    deallocate(tab)
  end subroutine
end module
"""


# Reproducer (never remove): one buffer served ALLOCATEs of different sizes (QE h_psi's qgm and rmexx_d)
def test_an_array_allocated_with_several_sizes_gets_each_of_them(tmp_path: Path):
    sdfg = build_sdfg(RESIZED, tmp_path, name="k", entry="resized_mod::k").build()

    out = np.zeros(3, dtype=np.int32)
    sdfg(n=40, m=3, out=out)

    np.testing.assert_array_equal(out, [820, 820 + 3240 + 7260, 44])


SIZED_BY_A_MEMBER = """
module member_mod
  implicit none
  type :: grid
    integer :: np = 0
  end type
  type(grid) :: g
contains
  subroutine work(out)
    integer, intent(inout) :: out
    integer :: local(g%np), i
    do i = 1, g%np
      local(i) = i
    end do
    do i = 1, g%np
      out = out + local(i)
    end do
  end subroutine
  subroutine k(n, out)
    integer, intent(in) :: n
    integer, intent(inout) :: out(1)
    if (out(1) == 0) g%np = n
    call work(out(1))
  end subroutine
end module
"""


# Reproducer (never remove): the local array got the size the member had on entry (QE h_psi's ygrc(smap%nyfft))
def test_a_local_array_takes_the_member_size_the_kernel_set_before(tmp_path: Path):
    sdfg = build_sdfg(SIZED_BY_A_MEMBER, tmp_path, name="k", entry="member_mod::k").build()

    out = np.zeros(1, dtype=np.int32)
    arguments = {"n": 2000, "out": out, "g_np": 1}
    missing = {name: np.zeros(1, dtype=np.int32) for name in sdfg.arglist() if name.startswith("__return")}
    sdfg(**{name: value for name, value in {**arguments, **missing}.items() if name in sdfg.arglist()})

    assert out[0] == 2001000
