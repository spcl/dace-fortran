# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A reduction of an array section leaves out the elements its MASK= rejects."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg


def test_masked_section_reductions(tmp_path: Path):
    src = """
subroutine probe_mask(x, s, p, lo, hi)
  double precision, intent(in) :: x(6)
  double precision, intent(inout) :: s, p, lo, hi
  s = sum(x(2:5), mask=x(2:5) > 0d0)
  p = product(x(2:5), mask=x(2:5) > 0d0)
  lo = minval(x(2:5), mask=x(2:5) > 0d0)
  hi = maxval(x(2:5), mask=x(2:5) < 3d0)
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="probe_mask").build()
    s, p, lo, hi = (np.zeros(1) for _ in range(4))
    sdfg(x=np.array([7.0, -2.0, 3.0, 4.0, 2.5, 5.0]), s=s, p=p, lo=lo, hi=hi)
    assert (s[0], p[0], lo[0], hi[0]) == (9.5, 30.0, 2.5, 2.5)
