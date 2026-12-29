# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scatter self-alias eval-order (audit crit#8).

``a(idx_w) = a(idx_r)`` is a vector-subscript scatter whose RHS gathers off the
SAME array; Fortran requires the whole RHS evaluated into a temp before any LHS
write, else an already-written element feeds a later read.  The scatter pass
(``ExpandVectorSubscriptScatter``) materialises a ``<dst>_scatter_<id>`` temp when
the LHS root aliases the RHS gather root -- the root must be the DATA array
(``a``), not the index array, or no temp is emitted and the scatter miscompiles.

Repro: a rotate (idx_w=[2,3,4,1], idx_r=[1,2,3,4]).  Without the temp the
sequential writes cascade the first value into every slot.
"""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg


# Reproducer: trace vector-subscript-scatter RHS root from the yielded value (fcb8548)
def test_scatter_self_alias_rotate(tmp_path: Path):
    src = """
subroutine rot(a, idx_w, idx_r)
  double precision, intent(inout) :: a(4)
  integer,          intent(in)    :: idx_w(4)
  integer,          intent(in)    :: idx_r(4)
  a(idx_w) = a(idx_r)
end subroutine rot
"""
    sdfg = build_sdfg(src, tmp_path, name="rot").build()
    a = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    idx_w = np.array([2, 3, 4, 1], dtype=np.int32)
    idx_r = np.array([1, 2, 3, 4], dtype=np.int32)
    # Fortran semantics: RHS fully evaluated first.  a_new[idx_w-1] = a_old[idx_r-1].
    expected = a.copy()
    expected[idx_w - 1] = a[idx_r - 1]  # -> [40, 10, 20, 30]
    sdfg(a=a, idx_w=idx_w, idx_r=idx_r)
    np.testing.assert_allclose(a, expected, rtol=1e-12)


# Reproducer: trace vector-subscript-scatter RHS root from the yielded value (fcb8548)
def test_scatter_self_alias_reverse(tmp_path: Path):
    """Full reverse ``a(4:1:-1) = a(1:4)`` via index arrays -- another overlap
    that collapses without an eval-order temp."""
    src = """
subroutine rev(a, idx_w, idx_r)
  double precision, intent(inout) :: a(4)
  integer,          intent(in)    :: idx_w(4)
  integer,          intent(in)    :: idx_r(4)
  a(idx_w) = a(idx_r)
end subroutine rev
"""
    sdfg = build_sdfg(src, tmp_path, name="rev").build()
    a = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    idx_w = np.array([4, 3, 2, 1], dtype=np.int32)
    idx_r = np.array([1, 2, 3, 4], dtype=np.int32)
    expected = a.copy()
    expected[idx_w - 1] = a[idx_r - 1]  # -> [40, 30, 20, 10]
    sdfg(a=a, idx_w=idx_w, idx_r=idx_r)
    np.testing.assert_allclose(a, expected, rtol=1e-12)


# Reproducer (never remove): an accumulation at a vector subscript got a temporary, which hid it from the parallelizer
# (Quantum ESPRESSO vexx, addusxx_g, five loops stayed sequential with 2.0.0a10)
def test_accumulation_at_a_vector_subscript_needs_no_temporary(tmp_path: Path):
    src = """
subroutine accumulate(a, b, idx, offset, column, n, m)
  integer, intent(in) :: n, m, offset, column
  double precision, intent(inout) :: a(n, 2)
  double precision, intent(in) :: b(m)
  integer, intent(in) :: idx(n)
  a(idx(offset+1:offset+m), column) = a(idx(offset+1:offset+m), column) + b(1:m)
end subroutine accumulate
"""
    sdfg = build_sdfg(src, tmp_path, name="accumulate").build()
    assert not [name for name in sdfg.arrays if "_scatter_" in name]
    a = np.asfortranarray(np.arange(10.0).reshape(5, 2))
    b = np.array([10.0, 20.0, 30.0])
    idx = np.array([1, 4, 2, 5, 3], dtype=np.int32)
    expected = a.copy()
    expected[idx[1:4] - 1, 1] += b
    sdfg(a=a, b=b, idx=idx, offset=1, column=2, n=5, m=3)
    np.testing.assert_allclose(a, expected, rtol=1e-12)


def test_accumulation_that_reads_other_elements_keeps_its_temporary(tmp_path: Path):
    src = """
subroutine mixed(a, idx_w, idx_r)
  double precision, intent(inout) :: a(4)
  integer, intent(in) :: idx_w(4), idx_r(4)
  a(idx_w) = a(idx_w) + a(idx_r)
end subroutine mixed
"""
    sdfg = build_sdfg(src, tmp_path, name="mixed").build()
    a = np.array([10.0, 20.0, 30.0, 40.0])
    idx_w = np.array([2, 3, 4, 1], dtype=np.int32)
    idx_r = np.array([1, 2, 3, 4], dtype=np.int32)
    expected = a.copy()
    expected[idx_w - 1] = a[idx_w - 1] + a[idx_r - 1]
    sdfg(a=a, idx_w=idx_w, idx_r=idx_r)
    np.testing.assert_allclose(a, expected, rtol=1e-12)


def test_same_index_array_at_another_offset_keeps_its_temporary(tmp_path: Path):
    src = """
subroutine shifted(a, idx, n)
  integer, intent(in) :: n
  double precision, intent(inout) :: a(n)
  integer, intent(in) :: idx(n)
  a(idx(2:n)) = a(idx(1:n-1)) + 1.0d0
end subroutine shifted
"""
    sdfg = build_sdfg(src, tmp_path, name="shifted").build()
    a = np.array([10.0, 20.0, 30.0, 40.0])
    idx = np.array([1, 2, 3, 4], dtype=np.int32)
    expected = a.copy()
    expected[1:] = a[:-1] + 1.0
    sdfg(a=a, idx=idx, n=4)
    np.testing.assert_allclose(a, expected, rtol=1e-12)


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
