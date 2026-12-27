# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An element actual of a dummy of rank 2 or more maps onto consecutive elements."""

import numpy as np
import pytest

from dace_fortran.pipelines import optimize
from tests._util import build_sdfg

SOURCE = """
module m
contains
  subroutine f(x)
    real(8), intent(inout) :: x(2,2)
    x(2,1) = x(2,1) + 100.0d0
    x(1,2) = x(1,2) + 200.0d0
  end subroutine
  subroutine run(a)
    real(8), intent(inout) :: a(3,4)
    call f(a(2,2))
  end subroutine
end module
"""


def _numbered(*shape):
    """An array of ``shape`` whose elements count up in Fortran order."""
    return np.arange(1.0, np.prod(shape) + 1.0).reshape(shape, order="F").copy(order="F")


# Reproducer (never remove): sequence association was rewritten only for rank-1 dummies. x(2,2) from a(2,2) of a(3,4)
# is a(2,2), a(3,2), a(1,3), a(2,3).
def test_rank2_dummy_from_an_element(tmp_path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="run", entry="m::run").build()
    a = _numbered(3, 4)
    expected = a.copy(order="F")
    expected[2, 1] += 100.0
    expected[0, 2] += 200.0
    sdfg(a=a)
    np.testing.assert_array_equal(a, expected)


# The caller writes an element behind the first one of the dummy after the call, which must come after the callee.
def test_rank2_dummy_written_as_a_whole_from_inside_a_column(tmp_path):
    src = SOURCE.replace("x(2,1) = x(2,1) + 100.0d0", "x = x + 100.0d0").replace(
        "call f(a(2,2))", "call f(a(2,2))\n    a(1,3) = 2.0d0 * a(1,3)"
    )
    sdfg = build_sdfg(src, tmp_path, name="run", entry="m::run").build()
    a = _numbered(3, 4)
    expected = a.copy(order="F")
    expected.ravel(order="K")[4:8] += 100.0
    expected[0, 2] += 200.0
    expected[0, 2] *= 2.0
    sdfg(a=a)
    np.testing.assert_array_equal(a, expected)


COLUMNS = """
module m
contains
  subroutine f(lda, npol, m, x)
    integer, intent(in) :: lda, npol, m
    real(8), intent(inout) :: x(lda * npol, m)
    x = x + 100.0d0
    x(:, 1) = x(:, 1) + 1000.0d0
  end subroutine
  subroutine run(lda, npol, n, first, a)
    integer, intent(in) :: lda, npol, n, first
    real(8), intent(inout) :: a(lda * npol, n)
    call f(lda, npol, n - first + 1, a(1, first))
  end subroutine
end module
"""


# QE ``h_psi_bgrp``: the trailing columns of a matrix, used as a whole and by section.
def test_columns_from_an_element(tmp_path):
    sdfg = build_sdfg(COLUMNS, tmp_path, name="run", entry="m::run").build()
    a = _numbered(4, 3)
    expected = a.copy(order="F")
    expected[:, 1:] += 100.0
    expected[:, 1] += 1000.0
    sdfg(a=a, lda=np.int32(2), npol=np.int32(2), n=np.int32(3), first=np.int32(2))
    np.testing.assert_array_equal(a, expected)


# QE ``matcalc``: ``xi(1,1,k)`` passed to ``u(ninner, n)``. The dummy's leading extent differs from the parent's here,
# so its columns are not the parent's.
def test_matrix_from_a_rank3_element(tmp_path):
    src = """
module m
contains
  subroutine f(ninner, n, u)
    integer, intent(in) :: ninner, n
    real(8), intent(inout) :: u(ninner, n)
    u = u + 100.0d0
    u(:, 2) = u(:, 2) + 1000.0d0
  end subroutine
  subroutine run(ninner, n, k, a)
    integer, intent(in) :: ninner, n, k
    real(8), intent(inout) :: a(3,2,4)
    call f(ninner, n, a(1,1,k))
  end subroutine
end module
"""
    sdfg = build_sdfg(src, tmp_path, name="run", entry="m::run").build()
    a = _numbered(3, 2, 4)
    expected = a.copy(order="F")
    flat = expected.ravel(order="K")
    flat[6:12] += 100.0
    flat[8:10] += 1000.0
    sdfg(a=a, ninner=np.int32(2), n=np.int32(3), k=np.int32(2))
    np.testing.assert_array_equal(a, expected)


# The parent is itself a view (a section bound to an explicit-shape dummy): the write goes through both.
def test_rank2_dummy_from_an_element_of_a_section_dummy(tmp_path):
    src = """
module m
contains
  subroutine f(x)
    real(8), intent(inout) :: x(2,2)
    x = x + 100.0d0
  end subroutine
  subroutine g(b)
    real(8), intent(inout) :: b(4,2)
    call f(b(3,1))
  end subroutine
  subroutine run(a)
    real(8), intent(inout) :: a(4,4)
    call g(a(:, 2:3))
    a(1,3) = 2.0d0 * a(1,3)
  end subroutine
end module
"""
    sdfg = build_sdfg(src, tmp_path, name="run", entry="m::run").build()
    a = _numbered(4, 4)
    expected = a.copy(order="F")
    expected.ravel(order="K")[6:10] += 100.0
    expected[0, 2] *= 2.0
    sdfg(a=a)
    np.testing.assert_array_equal(a, expected)


# Each iteration writes two columns, the second being the next iteration's first. The link of the view named only its
# first element, so the loop became a map.
def test_loop_over_overlapping_matrices_stays_in_order(tmp_path):
    src = """
module m
contains
  subroutine f(n, x)
    integer, intent(in) :: n
    real(8), intent(inout) :: x(n,2)
    x(:,2) = x(:,1) + 1.0d0
  end subroutine
  subroutine run(n, m, a)
    integer, intent(in) :: n, m
    real(8), intent(inout) :: a(n,m)
    integer :: k
    do k = 1, m - 1
      call f(n, a(1,k))
    end do
  end subroutine
end module
"""
    sdfg = optimize(build_sdfg(src, tmp_path, name="run", entry="m::run").build())
    a = _numbered(4, 64)
    expected = a[:, :1] + np.arange(64.0)
    sdfg(a=a, n=np.int32(4), m=np.int32(64))
    np.testing.assert_array_equal(a, expected)


# The matrix starts inside a column and runs into the next one, and the caller reads the row in front of it.
def test_loop_over_matrices_from_inside_a_column(tmp_path):
    src = """
module m
contains
  subroutine f(x)
    real(8), intent(inout) :: x(2,2)
    x = x + 1.0d0
  end subroutine
  subroutine run(m, a, s)
    integer, intent(in) :: m
    real(8), intent(inout) :: a(3,m), s(m)
    integer :: k
    do k = 1, m - 1
      call f(a(2,k))
      s(k) = a(1,k)
    end do
  end subroutine
end module
"""
    sdfg = optimize(build_sdfg(src, tmp_path, name="run", entry="m::run").build())
    a, s = _numbered(3, 64), np.zeros(64)
    expected, row = a.copy(order="F"), s.copy()
    flat = expected.ravel(order="K")
    for k in range(63):
        flat[3 * k + 1 : 3 * k + 5] += 1.0
        row[k] = expected[0, k]
    sdfg(a=a, s=s, m=np.int32(64))
    np.testing.assert_array_equal(a, expected)
    np.testing.assert_array_equal(s, row)


NONCONTIGUOUS = {
    "strided_section": """
module m
contains
  subroutine f(x)
    real(8), intent(inout) :: x(2,2)
    x = x + 100.0d0
  end subroutine
  subroutine g(b)
    real(8), intent(inout) :: b(2,4)
    call f(b(1,2))
  end subroutine
  subroutine run(a)
    real(8), intent(inout) :: a(4,4)
    call g(a(1:4:2, :))
  end subroutine
end module
""",
    "record_array_member": """
module m
  type t
    real(8) :: w(3,4)
  end type
contains
  subroutine f(x)
    real(8), intent(inout) :: x(2,2)
    x = x + 100.0d0
  end subroutine
  subroutine run(p)
    type(t), intent(inout) :: p(2)
    call f(p(2)%w(1,2))
  end subroutine
end module
""",
}


# A view over the dummy's own shape needs contiguous storage.
@pytest.mark.parametrize("case", NONCONTIGUOUS)
def test_rank2_dummy_over_noncontiguous_storage_is_refused(tmp_path, case):
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(NONCONTIGUOUS[case], tmp_path, name="run", entry="m::run").build()
