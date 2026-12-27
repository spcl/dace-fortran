# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Guard: a record member of a local struct keeps its indices, its run-time lower bound has no name after flattening."""

from pathlib import Path

from tests._util import run_passes_dump

SOURCE = """
module lib
  implicit none
  type vec
    real(8) :: x, y
  end type
  type diag
    type(vec), pointer :: v(:) => null()
  end type
contains
  subroutine inner(a, n, r)
    integer, intent(in) :: n
    type(vec), intent(in) :: a(n)
    real(8), intent(inout) :: r(n)
    integer :: j
    do j = 1, n
      r(j) = a(j)%x + a(j)%y
    end do
  end subroutine

  subroutine kern(n, r)
    integer, intent(in) :: n
    real(8), intent(inout) :: r(n)
    type(diag) :: d
    integer :: j
    allocate(d%v(n))
    do j = 1, n
      d%v(j)%x = j
      d%v(j)%y = 10 * j
    end do
    call inner(d%v, n, r)
    deallocate(d%v)
  end subroutine
end module
"""


# Guard (never remove): an unbound offset symbol for a local struct's record member, passes/FoldCopyInOut.cpp
def test_record_member_of_a_local_struct_is_folded_without_a_run_time_bound(tmp_path: Path):
    ir = run_passes_dump(SOURCE, tmp_path, pipeline="hlfir-inline-all,hlfir-fold-copy-in-out")
    assert "hlfir.copy_in" not in ir
    assert "fir.box_dims" not in ir
