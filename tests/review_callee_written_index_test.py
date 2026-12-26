# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``a(idx(1), k)`` reads the value ``idx(1)`` has at that point, not the one it had at entry."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg


def test_index_written_by_an_inlined_callee(tmp_path: Path):
    """Reproducer (never remove): a write through a callee's dummy was missed, so the entry value indexed ``a``."""
    src = """
subroutine probe_index(idx, a, r)
  integer, intent(inout) :: idx(1)
  double precision, intent(in) :: a(4, 2)
  double precision, intent(inout) :: r(2)
  integer :: k
  call bump(idx)
  do k = 1, 2
    r(k) = a(idx(1), k)
  end do
contains
  subroutine bump(v)
    integer, intent(inout) :: v(1)
    v(1) = v(1) + 2
  end subroutine
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="probe_index", entry="probe_index").build()
    a = np.arange(1.0, 9.0).reshape(4, 2, order="F").copy(order="F")
    idx, r = np.array([1], np.int32), np.zeros(2)
    sdfg(idx=idx, a=a, r=r)
    assert idx[0] == 3
    assert r.tolist() == [3.0, 7.0]
