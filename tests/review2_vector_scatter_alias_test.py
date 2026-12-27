# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A vector-subscript assignment reads the right-hand side before it writes."""

import numpy as np
import pytest

from tests._util import build_sdfg

CASES = {
    "whole_array": ("a(wr) = a", [3.0, 1.0, 2.0]),
    "second_operand": ("a(wr) = b + a", [33.0, 11.0, 22.0]),
    "section": ("a(wr) = a(1:3)", [3.0, 1.0, 2.0]),
}


# Reproducer (never remove): ExpandVectorSubscriptScatter made a temporary only for an elemental source whose first
# operand is the destination, so these sources were read after they were overwritten.
@pytest.mark.parametrize("case", CASES)
def test_scatter_from_the_destination(tmp_path, case):
    statement, expected = CASES[case]
    src = f"""
subroutine probe(a, b, wr)
  real(8), intent(inout) :: a(3)
  real(8), intent(in) :: b(3)
  integer, intent(in) :: wr(3)
  {statement}
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="probe", entry="probe").build()
    a = np.array([1.0, 2.0, 3.0])
    args = dict(a=a, b=np.array([10.0, 20.0, 30.0]), wr=np.array([2, 3, 1], dtype=np.int32))
    sdfg(**args)
    np.testing.assert_array_equal(a, expected)


# Reproducer (never remove): a source that is not the destination was read with 1-based indices, past its own lower
# bound.
def test_scatter_from_a_source_with_lower_bound_zero(tmp_path):
    src = """
subroutine probe(a, b, wr)
  real(8), intent(inout) :: a(3)
  real(8), intent(in) :: b(0:2)
  integer, intent(in) :: wr(3)
  a(wr) = b
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="probe", entry="probe").build()
    a = np.zeros(3)
    sdfg(a=a, b=np.array([10.0, 20.0, 30.0]), wr=np.array([2, 3, 1], dtype=np.int32))
    np.testing.assert_array_equal(a, [30.0, 10.0, 20.0])


def test_subscript_read_from_the_destination_is_refused(tmp_path):
    src = """
subroutine probe(p, q)
  integer, intent(inout) :: p(3)
  integer, intent(in) :: q(3)
  p(p) = q
end subroutine
"""
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(src, tmp_path, name="probe", entry="probe").build()
