# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A ``DIM=`` reduction of an array expression assigned to a section of an array or of a struct member."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg

# a = [[1, 3], [2, 4]], so the reductions run down the columns [1, 2] and [3, 4]
REDUCTIONS = {
    "sum": ("sum(a * a, dim=1)", [5.0, 25.0]),
    "count": ("count(a > 1d0, dim=1)", [1.0, 2.0]),
}

# Logical results need a logical target
LOGICAL = {"any": ("any(a > 3d0, dim=1)", [0.0, 1.0]), "all": ("all(a > 1d0, dim=1)", [0.0, 1.0])}


def run(src: str, tmp_path: Path, name: str, entry: str | None = None) -> np.ndarray:
    sdfg = build_sdfg(src, tmp_path, name=name, entry=entry).build()
    a = np.asfortranarray([[1.0, 3.0], [2.0, 4.0]])
    w = np.full((2, 2), 9.0, order="F")
    sdfg(a=a, w=w)
    return w


@pytest.mark.parametrize("case", ["sum", "count"])
def test_reduction_writes_the_named_section(tmp_path: Path, case):
    """Reproducer (never remove): the section's bounds were read as element indices, and COUNT ignored ``DIM=``."""
    expression, expected = REDUCTIONS[case]
    src = f"""
subroutine probe_{case}(a, w)
  double precision, intent(in) :: a(2, 2)
  double precision, intent(inout) :: w(2, 2)
  w(:, 2) = {expression}
end subroutine
"""
    np.testing.assert_allclose(run(src, tmp_path, f"probe_{case}"), np.column_stack([[9.0, 9.0], expected]))


@pytest.mark.parametrize("case", LOGICAL)
def test_logical_reduction_writes_the_named_section(tmp_path: Path, case):
    """Reproducer (never remove): ANY and ALL of an expression wrote the wrong elements of a section."""
    expression, expected = LOGICAL[case]
    src = f"""
subroutine probe_{case}(a, w)
  double precision, intent(in) :: a(2, 2)
  double precision, intent(inout) :: w(2, 2)
  logical :: l(2, 2)
  integer :: i
  l = .false.
  l(:, 2) = {expression}
  do i = 1, 2
    w(i, 1) = merge(1d0, 0d0, l(i, 1))
    w(i, 2) = merge(1d0, 0d0, l(i, 2))
  end do
end subroutine
"""
    np.testing.assert_allclose(run(src, tmp_path, f"probe_{case}"), np.column_stack([[0.0, 0.0], expected]))


@pytest.mark.parametrize("case", ["sum", "count"])
def test_reduction_writes_a_section_of_a_struct_member(tmp_path: Path, case):
    """Reproducer (never remove): ``s%w(:, 2) = ...`` kept the section's bounds as element indices."""
    expression, expected = REDUCTIONS[case]
    src = f"""
module m_{case}
  type box
    double precision :: w(2, 2)
  end type
contains
  subroutine probe(a, w)
    double precision, intent(in) :: a(2, 2)
    double precision, intent(inout) :: w(2, 2)
    type(box) :: s
    s%w = w
    s%w(:, 2) = {expression}
    w = s%w
  end subroutine
end module
"""
    out = run(src, tmp_path, f"probe_{case}", entry=f"m_{case}::probe")
    np.testing.assert_allclose(out, np.column_stack([[9.0, 9.0], expected]))


def test_count_with_dim_of_an_expression(tmp_path: Path):
    """Reproducer (never remove): ``count(a > 1, dim=1)`` counted the whole array."""
    src = """
subroutine probe_count_dim(a, w)
  double precision, intent(in) :: a(2, 2)
  double precision, intent(inout) :: w(2, 2)
  integer :: c(2)
  c = count(a > 1d0, dim=1)
  w(1, :) = c
end subroutine
"""
    np.testing.assert_allclose(run(src, tmp_path, "probe_count_dim"), [[1.0, 2.0], [9.0, 9.0]])


# One value for many elements, with sum(a) = 10, maxval(a) = 4 and a(:, 1) . a(:, 2) = 11
ONE_VALUE = {
    "sum": ("sum(a)", 10.0),
    "maxval": ("maxval(a)", 4.0),
    "count": ("count(a > 1d0)", 3.0),
    "dot_product": ("dot_product(a(:, 1), a(:, 2))", 11.0),
}

# Target, and the elements of w(0:3, 2) it names
TARGETS = {
    "noncontiguous_section": ("w(0:3:2, 2)", ([0, 2], 1)),
    "whole_array": ("w", (slice(None), slice(None))),
}


def run_spread(src: str, tmp_path: Path, name: str) -> np.ndarray:
    sdfg = build_sdfg(src, tmp_path, name=name).build()
    a = np.asfortranarray([[1.0, 3.0], [2.0, 4.0]])
    w = np.full((4, 2), 9.0, order="F")
    sdfg(a=a, w=w)
    return w


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", ONE_VALUE)
def test_one_value_is_spread_over_the_target(tmp_path: Path, case, target):
    """Reproducer (never remove): the Reduce or library node of one value was wired to every element of the target."""
    expression, value = ONE_VALUE[case]
    statement, elements = TARGETS[target]
    src = f"""
subroutine probe_{case}(a, w)
  double precision, intent(in) :: a(2, 2)
  double precision, intent(inout) :: w(0:3, 2)
  {statement} = {expression}
end subroutine
"""
    expected = np.full((4, 2), 9.0)
    expected[elements] = value
    np.testing.assert_allclose(run_spread(src, tmp_path, f"probe_{case}"), expected)


@pytest.mark.parametrize("target", TARGETS)
def test_one_logical_value_is_spread_over_the_target(tmp_path: Path, target):
    """Reproducer (never remove): ``any`` of a whole mask assigned to an array was rendered inside the loop."""
    statement, elements = TARGETS[target]
    src = f"""
subroutine probe_any(a, w)
  double precision, intent(in) :: a(2, 2)
  double precision, intent(inout) :: w(0:3, 2)
  logical :: m(2, 2), w_l(0:3, 2)
  integer :: i, j
  m = a > 3d0
  w_l = .false.
  {statement.replace("w", "w_l", 1)} = any(m)
  do j = 1, 2
    do i = 0, 3
      if (w_l(i, j)) w(i, j) = 1d0
    end do
  end do
end subroutine
"""
    expected = np.full((4, 2), 9.0)
    expected[elements] = 1.0
    np.testing.assert_allclose(run_spread(src, tmp_path, "probe_any"), expected)


# m(:, i, j) = a(i, j) > 1, so count(m, dim=1) is 0 for a(1, 1) and 2 elsewhere
NESTED_COUNT = {
    "transpose": ("c = transpose(count(m, dim=1))", [[0.0, 2.0], [2.0, 2.0]]),
    "transpose_in_expression": ("c = 2 * transpose(count(m, dim=1))", [[0.0, 4.0], [4.0, 4.0]]),
    "sum": ("c = sum(count(m, dim=1))", [[6.0, 6.0], [6.0, 6.0]]),
}


@pytest.mark.parametrize("case", NESTED_COUNT)
def test_count_with_dim_inside_another_intrinsic(tmp_path: Path, case):
    """Reproducer (never remove): a nested ``count(.., dim=)`` had no array name, or passed DIM as an array."""
    statement, expected = NESTED_COUNT[case]
    src = f"""
subroutine probe_{case}(a, w)
  double precision, intent(in) :: a(2, 2)
  double precision, intent(inout) :: w(2, 2)
  logical :: m(2, 2, 2)
  integer :: c(2, 2)
  m(1, :, :) = a > 1d0
  m(2, :, :) = a > 1d0
  {statement}
  w = c
end subroutine
"""
    np.testing.assert_allclose(run(src, tmp_path, f"probe_{case}"), expected)


# Targets whose declaration states no shape
NO_SHAPE = {
    "assumed_shape": ("w(:, :)", "", "w = sum(a)"),
    "assumed_shape_scalar": ("w(:, :)", "s = 10d0", "w = s"),
    "allocatable": ("w(2, 2)", "allocate(v(0:1, 2))", "v = sum(a)\n  w = v"),
}


@pytest.mark.parametrize("case", NO_SHAPE)
def test_one_value_fills_an_array_without_a_declared_shape(tmp_path: Path, case):
    """Reproducer (never remove): the value was written to the first element only."""
    declaration, setup, statement = NO_SHAPE[case]
    src = f"""
subroutine probe_{case}(a, w)
  double precision, intent(in) :: a(2, 2)
  double precision, intent(inout) :: {declaration}
  double precision, allocatable :: v(:, :)
  double precision :: s
  {setup}
  {statement}
end subroutine
"""
    np.testing.assert_allclose(run(src, tmp_path, f"probe_{case}"), np.full((2, 2), 10.0))
