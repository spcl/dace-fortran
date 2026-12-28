# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Verbatim port of f2dace/dev:tests/fortran/empty_test.py."""

import numpy as np

from tests._util import build_sdfg


def test_fortran_frontend_empty(tmp_path):
    """Empty subroutines and functions parse correctly."""
    src = """
module module_mpi
  integer, parameter :: process_mpi_all_size = 0
contains
  logical function fun_with_no_arguments()
    fun_with_no_arguments = (process_mpi_all_size <= 1)
  end function fun_with_no_arguments
end module module_mpi

subroutine main(d)
  use module_mpi, only: fun_with_no_arguments
  double precision d(2, 3)
  logical :: bla = .false.

  bla = fun_with_no_arguments()
  if (bla) then
    d(1, 1) = 0
    d(1, 2) = 5
    d(2, 3) = 0
  else
    d(1, 2) = 1
  end if
end subroutine main
"""
    sdfg = build_sdfg(src, tmp_path, name="main", entry="main").build()
    a = np.full([2, 3], 42, order="F", dtype=np.float64)
    sdfg(d=a)
    assert a[0, 0] == 0
    assert a[0, 1] == 5
    assert a[1, 2] == 0


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
