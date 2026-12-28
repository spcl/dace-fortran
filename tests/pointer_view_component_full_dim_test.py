# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``p => s % comp(:)`` on an ALLOCATABLE component of a derived-type dummy
(ICON ``recv_dst_blk => p_pat % recv_dst_blk(:)``): the view's extent comes
from the component, not an empty ``()-()`` shape."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg

_SRC = """
module m
  type :: pat_t
    integer, allocatable :: blk(:)
  end type
contains
  subroutine gather(pat, a, n, out)
    type(pat_t), target, intent(in) :: pat
    integer, intent(in) :: n
    double precision, intent(in) :: a(10)
    double precision, intent(out) :: out(n)
    integer, pointer :: blk(:)
    integer :: i
    blk => pat % blk(:)
    do i = 1, n
      out(i) = a(blk(i))
    end do
  end subroutine
end module
"""


def test_pointer_view_of_allocatable_component_reads_through_indices(tmp_path: Path):
    sut = build_sdfg(_SRC, tmp_path / "sdfg", name="gather", entry="m::gather").build()
    assert sut.arrays["blk"].shape == sut.arrays["pat_blk"].shape
    n = 4
    blk = np.array([3, 1, 10, 7], dtype=np.int32)
    a = np.arange(1.0, 11.0)
    out = np.zeros(n)
    sut(pat_blk=blk, pat_blk_d0=n, a=a, n=n, out=out)
    np.testing.assert_array_equal(out, [3.0, 1.0, 10.0, 7.0])
