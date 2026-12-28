# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Verbatim port of f2dace/dev:tests/fortran/cond_type_test.py."""

import numpy as np

from tests._util import build_sdfg


def test_fortran_frontend_cond_type(tmp_path):
    """Fortran frontend parses a simple type declaration and uses it in a computation."""
    src = """
module lib
  implicit none
  type simple_type
    real :: w(5, 5, 5), z(5)
    integer :: id
    real :: name
  end type simple_type
end module lib

subroutine main(d)
  use lib
  implicit none
  real d(5, 5)
  type(simple_type) :: ptr_patch
  logical :: bla = .true.
  ptr_patch%w(1, 1, 1) = 5.5
  ptr_patch%id = 6
  if (ptr_patch%id .gt. 5) then
    d(2, 1) = 5.5 + ptr_patch%w(1, 1, 1)
  else
    d(2, 1) = 12
  end if
end subroutine main
"""
    sdfg = build_sdfg(src, tmp_path, name="main", entry="main").build()
    a = np.full([5, 5], 42, order="F", dtype=np.float32)
    sdfg(d=a)
    assert a[0, 0] == 42
    assert a[1, 0] == 11
    assert a[2, 0] == 42


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
