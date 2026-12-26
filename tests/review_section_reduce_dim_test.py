# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``SUM(a(lo:hi, :), DIM=d)`` reduces along ``d`` only."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg


def test_reduction_of_a_section_keeps_dim(tmp_path: Path):
    """Reproducer (never remove): SUM/MAXVAL with DIM= on an array section did not compile."""
    src = """
subroutine probe_dim(a, m, s, t)
  integer, intent(in) :: m
  double precision, intent(in) :: a(4, 3)
  double precision, intent(inout) :: s(3), t(2)
  s = sum(a(2:m, :), dim=1)
  t = maxval(a(2:3, :), dim=2)
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="probe_dim").build()
    a = np.arange(1.0, 13.0).reshape(4, 3, order="F").copy(order="F")
    s, t = np.zeros(3), np.zeros(2)
    sdfg(a=a, m=np.int32(3), s=s, t=t)
    assert s.tolist() == [5.0, 13.0, 21.0]
    assert t.tolist() == [10.0, 11.0]
