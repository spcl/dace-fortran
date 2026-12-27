# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Positional composition of an equal-rank section of a section actual."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg, have_flang

pytestmark = pytest.mark.skipif(not have_flang(), reason="no LLVM flang on PATH")


def test_fixed_inner_index_fills_parent_triplet_positionally(tmp_path: Path):
    """``x(:, 3)`` on ``x`` bound to ``q(:, :, 2)`` reads ``q(:, 3, 2)``."""
    src = """
module compose_parent_positional_mod
  implicit none
contains
  subroutine s(x, y)
    real(8), intent(in) :: x(:, :)
    real(8), intent(out) :: y(:)
    y(:) = x(:, 3)
  end subroutine s

  subroutine run(q, y)
    real(8), intent(in) :: q(:, :, :)
    real(8), intent(out) :: y(:)
    call s(q(:, :, 2), y)
  end subroutine run
end module compose_parent_positional_mod
"""
    sdfg = build_sdfg(
        src,
        tmp_path / "sdfg",
        name="compose_parent_positional",
        entry="compose_parent_positional_mod::run",
    ).build()
    q = np.asfortranarray(np.arange(60.0).reshape((4, 5, 3)))
    y = np.zeros(4, dtype=np.float64, order="F")

    sdfg(q=q, y=y)

    assert y.ndim == 1
    assert y.shape == (q.shape[0],)
    np.testing.assert_array_equal(y, q[:, 2, 1])


def test_libcall_destination_column_of_a_section_writes_that_column(tmp_path: Path):
    """``out(:, 3) = matmul(a, b)`` on ``out`` bound to ``q(:, :, 2)`` writes ``q(:, 3, 2)`` and nothing else."""
    src = """
module compose_libcall_destination_mod
  implicit none
contains
  subroutine s(out, a, b)
    real(8), intent(inout) :: out(:, :)
    real(8), intent(in) :: a(:, :), b(:)
    out(:, 3) = matmul(a, b)
  end subroutine s

  subroutine run(q, a, b)
    real(8), intent(inout) :: q(:, :, :)
    real(8), intent(in) :: a(:, :), b(:)
    call s(q(:, :, 2), a, b)
  end subroutine run
end module compose_libcall_destination_mod
"""
    sdfg = build_sdfg(
        src,
        tmp_path / "sdfg",
        name="compose_libcall_destination",
        entry="compose_libcall_destination_mod::run",
    ).build()
    q = np.arange(60.0).reshape((4, 5, 3), order="F").copy(order="F")
    a = np.arange(1.0, 25.0).reshape((4, 6), order="F").copy(order="F")
    b = np.arange(1.0, 7.0)
    expected = q.copy(order="F")
    expected[:, 2, 1] = a @ b

    sdfg(q=q, a=a, b=b)

    np.testing.assert_array_equal(q, expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
