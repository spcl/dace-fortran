# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: ``s%p(n(1))%x`` and ``s%p(n(2))%x`` were merged into one companion named after the index array."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg

SOURCE = """
module lib
  implicit none
  type prog
    real(8) :: x(3)
  end type
  type state
    type(prog), allocatable :: p(:)
  end type
contains
  subroutine kern(s, n, k, res)
    type(state), intent(inout) :: s
    integer, intent(in) :: n(2), k
    real(8), intent(out) :: res(1)
    res(1) = 100 * s%p(n(1))%x(1) + 10 * s%p(n(2))%x(1) + s%p(k)%x(1)
  end subroutine
end module
"""

UNNAMEABLE = """
module lib
  implicit none
  type prog
    real(8) :: x(3)
  end type
  type state
    type(prog), allocatable :: p(:)
  end type
contains
  subroutine kern(s, n, k, res)
    type(state), intent(inout) :: s
    integer, intent(in) :: n(2), k
    real(8), intent(out) :: res(1)
    res(1) = s%p(k)%x(1) + s%p(n(k))%x(1)
  end subroutine
end module
"""


# Reproducer (never remove): splitDoubleBufferMembers keys on the index array, passes/FlattenStructs.cpp
def test_two_elements_of_an_index_array_stay_apart(tmp_path: Path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="kern", entry="lib::kern").build()
    first, second, third = (np.full(3, value) for value in (1.0, 2.0, 3.0))
    res = np.zeros(1)
    # ``n`` and ``k`` stay arguments of the kernel, where it keeps them.
    arguments = {"n": np.array([1, 2], dtype=np.int32), "k": np.int32(3)}
    arguments = {name: value for name, value in arguments.items() if name in sdfg.arglist()}
    sdfg(s_p_n_1_x=first, s_p_n_2_x=second, s_p_k_x=third, res=res, **arguments)
    assert res[0] == 123.0


# Reproducer (never remove): splitDoubleBufferMembers, passes/FlattenStructs.cpp
def test_time_level_at_an_unnameable_index_is_refused(tmp_path: Path):
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(UNNAMEABLE, tmp_path, name="kern", entry="lib::kern").build()
