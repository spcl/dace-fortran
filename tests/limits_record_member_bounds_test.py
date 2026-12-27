# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: a record member that is not split into leaves was read silently with the dummy's lower bounds."""

from pathlib import Path

import pytest

from tests._util import run_passes_dump

PIPELINE = "hlfir-inline-all,hlfir-fold-copy-in-out"

LOCAL_FROM_ZERO = """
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
      r(j) = a(j)%x
    end do
  end subroutine

  subroutine kern(n, r)
    integer, intent(in) :: n
    real(8), intent(inout) :: r(n)
    type(diag) :: d
    allocate(d%v(0:n - 1))
    d%v(:)%x = 1d0
    call inner(d%v, n, r)
    deallocate(d%v)
  end subroutine
end module
"""

DUMMY_FROM_ZERO = """
module lib
  implicit none
  type vec
    real(8) :: x(3)
  end type
  type diag
    type(vec), pointer :: v(:) => null()
  end type
contains
  subroutine inner(a, n, r)
    integer, intent(in) :: n
    type(vec), intent(in) :: a(0:n - 1)
    real(8), intent(inout) :: r(n)
    integer :: j
    do j = 1, n
      r(j) = a(j - 1)%x(2)
    end do
  end subroutine

  subroutine kern(d, n, r)
    type(diag), intent(in) :: d
    integer, intent(in) :: n
    real(8), intent(inout) :: r(n)
    call inner(d%v, n, r)
  end subroutine
end module
"""

FROM_ANOTHER_STRUCT = """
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
      r(j) = a(j)%x
    end do
  end subroutine

  subroutine kern(n, r)
    integer, intent(in) :: n
    real(8), intent(inout) :: r(n)
    type(diag) :: d, e
    allocate(e%v(0:n - 1))
    e%v(:)%x = 1d0
    d = e
    call inner(d%v, n, r)
    deallocate(e%v)
  end subroutine
end module
"""


# Reproducer (never remove): v(0:n-1) read as v(1:n), passes/FoldCopyInOut.cpp
@pytest.mark.parametrize(
    "source", [LOCAL_FROM_ZERO, DUMMY_FROM_ZERO, FROM_ANOTHER_STRUCT], ids=["member", "dummy", "struct"]
)
def test_unsplit_record_member_with_another_lower_bound_is_rejected(tmp_path: Path, capfd, source):
    with pytest.raises(RuntimeError, match="pipeline failed"):
        run_passes_dump(source, tmp_path, pipeline=PIPELINE)
    assert "unsupported unless the member and the dummy start at 1" in capfd.readouterr().err
