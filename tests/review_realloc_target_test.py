# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""After a second ALLOCATE, writes to an allocatable go to the new buffer."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg


def test_constructor_and_merge_write_the_reallocated_buffer(tmp_path: Path):
    """Reproducer (never remove): array constructor and MERGE targets kept the first buffer of a re-ALLOCATE,
    and a constructor of array elements had no reads wired."""
    src = """
subroutine probe_realloc(x, mask, ctor, merged)
  double precision, intent(in) :: x(3)
  integer, intent(in) :: mask(3)
  double precision, intent(inout) :: ctor(3), merged(3)
  double precision :: other(3)
  logical :: m(3)
  double precision, allocatable :: w(:)
  other = 2d0 * x
  m = mask > 0
  allocate(w(2))
  w = 0d0
  deallocate(w)
  allocate(w(3))
  w = (/ x(3), x(2), x(1) /)
  ctor = w
  w = merge(x, other, m)
  merged = w
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="probe_realloc").build()
    ctor, merged = np.zeros(3), np.zeros(3)
    sdfg(x=np.array([1.0, 2.0, 3.0]), mask=np.array([1, 0, 1], np.int32), ctor=ctor, merged=merged)
    assert ctor.tolist() == [3.0, 2.0, 1.0]
    assert merged.tolist() == [1.0, 4.0, 3.0]
