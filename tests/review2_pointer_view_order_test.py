# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A pointer view and its target share storage inside one state and across a branch."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg


def test_read_through_a_pointer_after_a_write_of_the_target(tmp_path: Path):
    """Reproducer (never remove): the view node stayed linked to the target's node from before the write."""
    src = """
subroutine probe_view(a, z, w)
  double precision, intent(inout), target :: a(8)
  double precision, intent(inout) :: z(1), w(1)
  double precision, pointer :: p(:)
  p => a(2:5)
  z(1) = p(1)
  a(2) = 0d0
  w(1) = p(1)
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="probe_view").build()
    a, z, w = np.arange(1.0, 9.0), np.zeros(1), np.zeros(1)
    sdfg(a=a, z=z, w=w)
    assert (z[0], w[0]) == (2.0, 0.0)


def test_read_of_the_target_after_a_copy_into_the_pointer(tmp_path: Path):
    """Reproducer (never remove): a whole-array copy into a view got no link back to the target."""
    src = """
subroutine probe_copy(a, w, y, z)
  double precision, intent(inout), target :: a(4)
  double precision, intent(in) :: w(4)
  double precision, intent(inout) :: y(1), z(1)
  double precision, pointer :: p(:)
  p => a(1:4)
  y(1) = a(2)
  p = w
  z(1) = a(2)
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="probe_copy").build()
    a, w = np.arange(1.0, 5.0), 10.0 * np.arange(1.0, 5.0)
    y, z = np.zeros(1), np.zeros(1)
    sdfg(a=a, w=w, y=y, z=z)
    assert (y[0], z[0]) == (2.0, 20.0)
    assert a.tolist() == w.tolist()


def test_condition_is_evaluated_again_after_a_write_through_a_pointer(tmp_path: Path):
    """Reproducer (never remove): the second ``if`` reused the first one's condition although ``p => x`` was written."""
    src = """
subroutine probe_cond(x, a, b)
  double precision, intent(inout), target :: x
  integer, intent(inout) :: a(1), b(1)
  double precision, pointer :: p
  p => x
  if (x > 0d0) a(1) = 1
  p = -1d0
  if (x > 0d0) b(1) = 1
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="probe_cond").build()
    x, a, b = np.array([2.0]), np.zeros(1, np.int32), np.zeros(1, np.int32)
    sdfg(x=x, a=a, b=b)
    assert (x[0], a[0], b[0]) == (-1.0, 1, 0)


OVERLAPS = {
    "copy": ("p => a(2:4)\n  q => a(1:3)\n  p = q", [1.0, 1.0, 2.0, 3.0]),
    "cshift": ("p => a\n  a = cshift(p, 1)", [2.0, 3.0, 4.0, 1.0]),
}


@pytest.mark.parametrize("case", OVERLAPS)
def test_right_hand_side_is_read_before_an_overlapping_target_is_written(tmp_path: Path, case):
    """Reproducer (never remove): the source reached the target's storage through a pointer."""
    statements, expected = OVERLAPS[case]
    src = f"""
subroutine probe_{case}(a)
  double precision, intent(inout), target :: a(4)
  double precision, pointer :: p(:), q(:)
  {statements}
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name=f"probe_{case}").build()
    a = np.arange(1.0, 5.0)
    sdfg(a=a)
    assert a.tolist() == expected
