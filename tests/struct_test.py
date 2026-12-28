# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Verbatim port of f2dace/dev:tests/fortran/struct_test.py."""

import numpy as np

from tests._util import build_sdfg


def test_fortran_struct(tmp_path):
    src = """
module lib
  implicit none
  type test_type
    integer :: start
    integer :: end
  end type
end module lib

subroutine main(res, startidx, endidx)
  use lib
  implicit none
  integer, dimension(6) :: res
  integer, intent(in) :: startidx
  integer, intent(in) :: endidx
  type(test_type) :: indices
  indices%start = startidx
  indices%end = endidx
  call fun(res, indices)
end subroutine main

subroutine fun(res, idx)
  use lib
  implicit none
  integer, dimension(6) :: res
  type(test_type) :: idx
  res(idx%start:idx%end) = 42
end subroutine fun
"""
    sdfg = build_sdfg(src, tmp_path, name="main", entry="main").build()

    size = 6
    res = np.full([size], 42, order="F", dtype=np.int32)
    res[:] = 0
    # Scalar I/O convention: intent(in) scalar dummies surface as plain Scalars on the SDFG signature.
    sdfg(res=res, startidx=2, endidx=5)
    assert res[1] == 42 and res[4] == 42
    assert res[0] == 0 and res[5] == 0


def test_fortran_struct_lhs(tmp_path):
    src = """
module lib
  implicit none
  type test_type
    integer, dimension(6) :: res
    integer :: start
    integer :: end
  end type
  type test_type2
    type(test_type) :: var
  end type
end module lib

subroutine main(res, start, end)
  use lib
  implicit none
  integer, dimension(6) :: res
  integer, intent(in) :: start
  integer, intent(in) :: end
  type(test_type) :: indices
  type(test_type2) :: val
  indices%res=res
  indices%start = start
  indices%end = end
  val%var= indices
  call fun(val)
end subroutine main

subroutine fun(idx)
  use lib
  implicit none
  type(test_type2) :: idx
  idx%var%res(idx%var%start:idx%var%end) = 42
end subroutine fun
"""
    sdfg = build_sdfg(src, tmp_path, name="main", entry="main").build()

    size = 6
    res = np.zeros([size], order="F", dtype=np.int32)
    sdfg(res=res, start=2, end=5)
    # fun writes a copy of res inside a local derived type, never res itself
    np.testing.assert_array_equal(res, np.zeros(size, dtype=np.int32))


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
