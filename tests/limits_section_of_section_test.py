# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: a section of a dummy that is itself a section lost the outer offset."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg, f2py_compile

SOURCE = """
module nested_section_mod
  implicit none
contains
  subroutine reduce(x, m, n, r)
    integer, intent(in) :: n
    real(8), intent(in) :: x(n), m(n, n)
    real(8), intent(inout) :: r(5 + 3 * n)
    integer :: i
    r(1) = sum(x(2:n))
    r(2) = dot_product(x(2:n), x(1:n - 1))
    r(3) = maxval(x(2:n))
    r(4) = sum(x)
    r(6:5 + n) = matmul(m, x(1:n))
    r(6 + n:4 + 2 * n) = x(2:n)
    do i = 2, n
      r(4 + 2 * n + i) = 2.0d0 * x(i)
    end do
  end subroutine

  subroutine lower_bound(x, n, r)
    integer, intent(in) :: n
    real(8), intent(in) :: x(0:)
    real(8), intent(inout) :: r(2)
    r(1) = sum(x(1:n - 1))
    r(2) = dot_product(x(1:n - 1), x(1:n - 1))
  end subroutine

  subroutine middle(x, m, n, r)
    integer, intent(in) :: n
    real(8), intent(in) :: x(n + 1), m(n, n)
    real(8), intent(inout) :: r(5 + 3 * n)
    call reduce(x(2), m, n, r)
  end subroutine

  subroutine multiply(m, x, y, n)
    integer, intent(in) :: n
    real(8), intent(in) :: m(n, n), x(n)
    real(8), intent(out) :: y(n)
    y(1:n) = matmul(m, x(1:n))
  end subroutine

  subroutine element(w, m, n, r)
    integer, intent(in) :: n
    real(8), intent(in) :: w(2 * n), m(n, n)
    real(8), intent(inout) :: r(5 + 3 * n)
    call reduce(w(n + 1), m, n, r)
  end subroutine

  subroutine column(a, m, n, j, r)
    integer, intent(in) :: n, j
    real(8), intent(in) :: a(n, 3), m(n, n)
    real(8), intent(inout) :: r(5 + 3 * n)
    call reduce(a(1, j), m, n, r)
  end subroutine

  subroutine two_levels(w, m, n, r)
    integer, intent(in) :: n
    real(8), intent(in) :: w(2 * n + 1), m(n, n)
    real(8), intent(inout) :: r(5 + 3 * n)
    call middle(w(n + 1), m, n, r)
  end subroutine

  subroutine shifted(w, n, r)
    integer, intent(in) :: n
    real(8), intent(in) :: w(2 * n)
    real(8), intent(inout) :: r(2)
    call lower_bound(w(n + 1:2 * n), n, r)
  end subroutine

  subroutine target(w, m, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: w(2 * n)
    real(8), intent(in) :: m(n, n)
    call multiply(m, w(1), w(n + 1), n)
  end subroutine
end module
"""

N = 3
M = np.arange(1.0, 10.0).reshape(N, N).copy(order="F")
ENTRIES = ("element", "column", "two_levels", "shifted", "target")


@pytest.fixture(scope="module")
def reference(tmp_path_factory: pytest.TempPathFactory):
    out_dir = tmp_path_factory.mktemp("ref")
    return f2py_compile(SOURCE, out_dir, "nested_section_ref", only=ENTRIES).nested_section_mod


def build(tmp_path: Path, entry: str):
    return build_sdfg(SOURCE, tmp_path, name=entry, entry=f"nested_section_mod::{entry}").build()


# Reproducer (never remove): x(2:n) of a dummy bound to an element read from the start of the actual,
# passes/RewriteSequenceAssociation.cpp
@pytest.mark.parametrize(
    ("entry", "source"),
    [
        ("element", np.arange(1.0, 2 * N + 1) ** 2),
        ("column", (np.arange(1.0, 3 * N + 1) ** 2).reshape(N, 3, order="F").copy(order="F")),
        ("two_levels", np.arange(1.0, 2 * N + 2) ** 2),
    ],
)
def test_a_section_of_a_dummy_starts_where_the_actual_does(tmp_path: Path, reference, entry: str, source: np.ndarray):
    r, expected = np.zeros(5 + 3 * N), np.zeros(5 + 3 * N)
    name = "a" if entry == "column" else "w"
    extra = {"j": 2} if entry == "column" else {}

    build(tmp_path, entry)(**{name: source}, m=M, n=N, r=r, **extra)
    getattr(reference, entry)(source, M, *extra.values(), expected, n=N)

    np.testing.assert_allclose(r, expected)


# Reproducer (never remove): x(1:n-1) of an inlined x(0:) took the lower bound of the actual, bridge/ast/expressions.cpp
def test_an_inlined_dummy_keeps_its_lower_bound(tmp_path: Path, reference):
    w = np.arange(1.0, 2 * N + 1) ** 2
    r, expected = np.zeros(2), np.zeros(2)

    build(tmp_path, "shifted")(w=w, n=N, r=r)
    reference.shifted(w, expected, n=N)

    np.testing.assert_allclose(r, expected)


def test_a_target_starts_where_the_actual_does(tmp_path: Path, reference):
    w = np.arange(1.0, 2 * N + 1)
    expected = w.copy()
    reference.target(expected, M, n=N)

    build(tmp_path, "target")(w=w, m=M, n=N)

    np.testing.assert_allclose(w, expected)
