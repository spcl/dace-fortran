# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Verbatim port of f2dace/dev:tests/fortran/view_reshape_test.py."""

import numpy as np

from tests._util import build_sdfg


def test_fortran_frontend_view_reshape(tmp_path):
    src = """
module lib1
  implicit none
  real :: outside_init = 1
end module lib1

module lib2
contains
  subroutine view_reshape_test_function(dd)
    use lib1, only: outside_init
    double precision dd(16)
    real:: bob = epsilon(1.0)

    dd(2) = 5.5 + bob

  end subroutine view_reshape_test_function
end module lib2

subroutine main(d)
  use lib2, only: view_reshape_test_function
  implicit none
  integer :: i
  integer :: j
  double precision d(4,4,2)

  i=2
  j=1
  call view_reshape_test_function(d(:,:,1))
end subroutine main
"""
    sdfg = build_sdfg(src, tmp_path, name="main", entry="main").build()
    a = np.full([4, 4, 2], 42, order="F", dtype=np.float64)
    # outside_init is a non-PARAMETER scalar global -- surfaces as a caller
    # kwarg (write-based classifier); pass length-1 array (module scalars surface as (1,)-Arrays).
    sdfg(d=a, outside_init=np.array([0.0], dtype=np.float32, order="F"))
    assert a[0, 0, 0] == 42
    assert a[1, 0, 0] == 5.5
    assert a[2, 0, 0] == 42


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
