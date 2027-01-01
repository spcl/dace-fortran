# Copyright 2027 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The index of an inlined dummy counts from the lower bound the dummy declares, whatever bound its actual has."""

import numpy as np
import pytest

from tests._util import build_sdfg

_KERNEL = """
module dummy_bounds_mod
contains
subroutine dummy_bounds(a, r, n, k, lb)
  implicit none
  integer, intent(in) :: n, k, lb
  real(8), intent(in) :: a({caller})
  real(8), intent(out) :: r(8)
  call reads(a, r, n, k, lb)
end subroutine
subroutine reads(x, r, nx, k, lb)
  implicit none
  integer, intent(in) :: nx, k, lb
  real(8), intent(in) :: x({dummy})
  real(8), intent(out) :: r(8)
  r(1) = x(k)
  r(2) = sum(x(k:k+1))
  call second(x(k:k+1), r(3))
  {elements}
  r(6:7) = x(k+1:k+2)
  r(8) = lbound(x, 1)
end subroutine
subroutine second(y, res)
  implicit none
  real(8), intent(in) :: y(:)
  real(8), intent(out) :: res
  res = y(2)
end subroutine
subroutine third(y, res)
  implicit none
  real(8), intent(in) :: y(3)
  real(8), intent(out) :: res
  res = y(3)
end subroutine
subroutine square(y, res)
  implicit none
  real(8), intent(in) :: y(2, 2)
  real(8), intent(out) :: res
  res = y(2, 2)
end subroutine
end module
"""
_N = 12
_LB = 3


# Reproducer (never remove): an inlined dummy was indexed from 1 whatever it declares, ast/expressions.cpp
@pytest.mark.parametrize(
    ("caller", "dummy", "first"),
    [
        ("n", "nx", 1),
        ("n", "0:nx-1", 0),
        ("n", "0:", 0),
        ("n", "lb:", _LB),
        ("0:n-1", "nx", 1),
        ("0:n-1", ":", 1),
        ("0:n-1", "0:nx-1", 0),
        ("0:n-1", "0:", 0),
        ("-2:n-3", "5:", 5),
        ("lb:n+lb-1", ":", 1),
        ("lb:n+lb-1", "lb:", _LB),
        ("3,4", "0:nx-1", 0),
    ],
)
def test_reads_through_a_dummy_with_lower_bounds(tmp_path, caller, dummy, first):
    name = "dummy_bounds"
    if dummy.endswith(":"):  # an element of an assumed-shape array has no sequence association
        elements = "r(4) = x(k+2)\n  r(5) = x(k+3)"
    else:
        elements = "call third(x(k), r(4))\n  call square(x(k), r(5))"
    source = _KERNEL.format(caller=caller, dummy=dummy, elements=elements)
    sdfg = build_sdfg(source, tmp_path, name=name, entry=f"dummy_bounds_mod::{name}").build()
    values = 100.0 + np.arange(_N, dtype=np.float64) ** 2
    k = first + 4  # the element at position 4, counted from 0
    a = np.array(values.reshape((3, 4), order="F"), order="F") if "," in caller else values
    r = np.zeros(8)
    sdfg(a=np.asfortranarray(a), r=r, n=np.int32(_N), k=np.int32(k), lb=np.int32(_LB))
    v = values[4:]
    np.testing.assert_array_equal(r, [v[0], v[0] + v[1], v[1], v[2], v[3], v[1], v[2], first])


_ACTUALS = """
module dummy_actuals_mod
contains
subroutine dummy_actuals(r, n, k)
  implicit none
  integer, intent(in) :: n, k
  real(8), intent(out) :: r(4)
  {declare}
  {allocate}
  {fill}
  call outer({actual}, n, k)
  r(1:4) = {result}
end subroutine
subroutine outer(x, nx, k)
  implicit none
  integer, intent(in) :: nx, k
  real(8), intent(inout) :: x({dummy})
  call inner(x, nx, k)
  x(k+1) = x(k+1) + 1000.0d0
end subroutine
subroutine inner(y, nx, k)
  implicit none
  integer, intent(in) :: nx, k
  real(8), intent(inout) :: y({dummy})
  y(k) = y(k) + 100.0d0
end subroutine
end module
"""


# Reproducer (never remove): the bounds of an ALLOCATABLE or sectioned actual were lost two calls down
@pytest.mark.parametrize("dummy", [":", "0:", "0:nx-1"])
@pytest.mark.parametrize(
    ("declare", "allocate", "fill", "actual", "result"),
    [
        ("real(8), allocatable :: a(:)", "allocate(a(0:n-1))", "a = 1.0d0", "a", "a(0:3)"),
        ("real(8), allocatable :: a(:)", "allocate(a(k:n+k-1))", "a = 1.0d0", "a", "a(k:k+3)"),
        ("real(8) :: a(8, 3)", "", "a = 1.0d0", "a(:, 2)", "a(1:4, 2)"),
        ("real(8) :: a(0:7, 3)", "", "a = 1.0d0", "a(:, 2)", "a(0:3, 2)"),
    ],
    ids=["allocatable", "allocatable_symbolic", "column", "column_from_zero"],
)
def test_writes_through_two_dummies(tmp_path, declare, allocate, fill, actual, result, dummy):
    source = _ACTUALS.format(declare=declare, allocate=allocate, fill=fill, actual=actual, result=result, dummy=dummy)
    sdfg = build_sdfg(source, tmp_path, name="dummy_actuals", entry="dummy_actuals_mod::dummy_actuals").build()
    first = 1 if dummy == ":" else 0
    r = np.zeros(4)
    sdfg(r=r, n=np.int32(8), k=np.int32(first + 1))  # position 1, counted from 0
    np.testing.assert_array_equal(r, [1.0, 101.0, 1001.0, 1.0])
