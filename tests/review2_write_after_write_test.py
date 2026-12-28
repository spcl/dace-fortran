# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An array written twice in one state: the later Fortran statement wins."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg

# statement that writes all of ``y``, its expected value before the element write
WHOLE_WRITES = {
    "copy": ("y = w", [1.0, 2.0, 3.0, 4.0]),
    "reduce": ("y = sum(m, dim=1)", [3.0, 3.0, 3.0, 3.0]),
    "matmul": ("y = matmul(w, t)", [1.0, 2.0, 3.0, 4.0]),
}


@pytest.mark.parametrize("kind", WHOLE_WRITES)
def test_element_write_after_a_whole_array_write_wins(tmp_path: Path, kind):
    """Reproducer (never remove): the element write reused the access node the whole write had filled."""
    statement, expected = WHOLE_WRITES[kind]
    src = f"""
subroutine probe_{kind}(w, v, m, t, b, y)
  double precision, intent(in) :: w(4), v(4), m(3, 4), t(4, 4)
  double precision, intent(inout) :: b(4), y(4)
  b(1) = v(1)
  {statement}
  y(2) = v(2)
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name=f"probe_{kind}").build()
    w, v = np.arange(1.0, 5.0), 10.0 * np.arange(1.0, 5.0)
    m, t = np.ones((3, 4), order="F"), np.eye(4, order="F")
    b, y = np.zeros(4), np.zeros(4)
    sdfg(w=w, v=v, m=m, t=t, b=b, y=y)
    expected = list(expected)
    expected[1] = 20.0
    assert y.tolist() == expected


def test_second_write_in_a_loop_body_wins(tmp_path: Path):
    """Reproducer (never remove): the loop-body batch path checked no write-after-write, and ``a`` kept ``x``."""
    src = """
subroutine probe_loop(n, x, y, a, b)
  integer, intent(in) :: n
  double precision, intent(in) :: x(n), y(n)
  double precision, intent(inout) :: a(n), b(n)
  integer :: i
  do i = 1, n
    b(i) = y(i)
    a(i) = x(i)
    a(i) = y(i)
  end do
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="probe_loop").build()
    x = np.arange(1.0, 5.0)
    y, a, b = 10.0 * x, np.zeros(4), np.zeros(4)
    sdfg(n=4, x=x, y=y, a=a, b=b)
    assert a.tolist() == y.tolist()
