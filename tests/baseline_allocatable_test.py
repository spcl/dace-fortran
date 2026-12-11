# Copyright 2025-2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Baseline HLFIR coverage  --  Fortran ``ALLOCATABLE`` standalone arrays.

Pinned coverage (already supported by the bridge):
  * Local allocatable, ``ALLOCATE`` + element write/read.
  * Allocatable round-trip (``allocate; x = src; out = x; deallocate``).

What this file does NOT yet exercise (deferred):
  * Allocatable / pointer struct MEMBERS (``type t :: real, allocatable :: w(:)``)
     --  covered by ``derived_type_test.py``, currently xfailed pending the
    "allocatable + pointer struct member support" feature.
  * Array-of-struct + allocatable member with per-instance shapes
    (the padding-to-max story).  Saved memory pins the design:
    ``A_csr_rowptr[N, X1]`` with X1 = max over instances; bindings
    layer pads-to-max at the SDFG boundary.

The baseline assumes the program correctly tracks allocation state  --
no runtime ``ALLOCATED`` checks are inserted by the bridge.
"""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg


def test_allocate_then_element_writes(tmp_path: Path):
    """Local ``integer, allocatable :: data(:)``, allocate then per-element
    write through a DO loop, then read back."""
    src = """
subroutine main(n, out)
  implicit none
  integer, intent(in)  :: n
  integer, intent(out) :: out(3)
  integer, allocatable :: data(:)
  integer :: i
  allocate(data(n))
  do i = 1, n
    data(i) = i * 10
  end do
  out(1) = data(1)
  out(2) = data(n / 2 + 1)
  out(3) = data(n)
  deallocate(data)
end subroutine main
"""
    sdfg = build_sdfg(src, tmp_path, name="main", entry="main").build()
    out = np.zeros(3, order="F", dtype=np.int32)
    sdfg(n=6, out=out)
    np.testing.assert_array_equal(out, [10, 40, 60])


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
