# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: a rank-2 allocatable member of an array-of-struct dummy was padded as if it were rank 1."""

from pathlib import Path

import pytest

from tests._util import build_sdfg

SOURCE = """
module lib
  implicit none
  type bag
    real(8), allocatable :: w(:,:)
  end type
end module

subroutine kern(a, total)
  use lib
  implicit none
  type(bag), intent(inout) :: a(2)
  real(8), intent(out) :: total
  total = a(1)%w(1, 1) + a(2)%w(2, 1)
end subroutine
"""


# Reproducer (never remove): AoS-allocatable member assumed 1-D, passes/FlattenStructs.cpp
def test_rank_2_allocatable_member_of_a_struct_array_dummy_is_rejected_by_rank(tmp_path: Path, capfd):
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(SOURCE, tmp_path, name="kern", entry="kern").build()
    assert "of rank 2 in an array-of-struct dummy is unsupported" in capfd.readouterr().err
