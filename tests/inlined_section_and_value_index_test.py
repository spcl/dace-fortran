# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Two isolated facets surfaced by the QE ``vexx_bp_k_gpu`` /
``test_pointer_member_indexed_inlined_function`` work:

(a) **section-alias of an inlined FUNCTION dummy**: an inlined function whose
    array dummy binds to a caller column section (``out(j) = colsum(a(:, j))``).
    Flang boxes the section (``fir.embox``) on the FUNCTION-result inline path,
    so the bridge must peel the box to reach ``hlfir.designate`` and register
    the dummy as a ``section_alias`` (else it leaks as a free program arg).
    Fixed via the fir.embox/fir.load/fir.rebox peels in
    ``bridge/extract_vars.cpp``'s view-alias loop.

(b) **indexed read whose index is a local-array element (value-symbol) on a
    flattened POINTER struct member**: ``i = NINT(sel(:, j))`` then
    ``out(j) = t%data(i(1), i(2), i(3))``.  Each ``i(k)`` becomes a value-symbol
    rendered as ``t_data[i_atK - offset_t_data_dK, ...]``; unlike a plain array
    dummy (literal ``-1``), the flattened POINTER member routes the shift
    through ``offset_t_data_d<k>``, which had no passed array to infer from and
    auto-filled to 0 -- an off-by-one.  Fixed: ``auto_dim_symbols`` now defaults
    a free offset symbol to the Fortran 1-based lower bound (the bridge keeps
    ``offset_<arr>_d<i>`` free on purpose for dummy ALLOC/POINTER bounds the
    bindings emitter fills via ``lbound``, e.g. ICON's ``end_block(min_rl:)``).
"""

import numpy as np

from tests._util import build_sdfg

# (a) -------------------------------------------------------------------
_SRC_SECTION = """
MODULE m_seca
  IMPLICIT NONE
CONTAINS
  FUNCTION colsum(v) RESULT(r)
    REAL(8), INTENT(IN) :: v(2)
    REAL(8) :: r
    r = v(1) + 10.0D0 * v(2)
  END FUNCTION colsum

  SUBROUTINE run(a, out, n)
    IMPLICIT NONE
    INTEGER, INTENT(IN) :: n
    REAL(8), INTENT(IN) :: a(2, n)
    REAL(8), INTENT(OUT) :: out(n)
    INTEGER :: j
    DO j = 1, n
      out(j) = colsum(a(:, j))
    END DO
  END SUBROUTINE run
END MODULE m_seca
"""


# Reproducer: (a) The inlined FUNCTION dummy bound to a(:, j) reads the correct column -- regression guard... (a566f03)
def test_inlined_function_section_alias_reads_correct_column(tmp_path):
    """(a) The inlined FUNCTION dummy bound to ``a(:, j)`` reads the correct column
    -- regression guard for the box-peel section-alias fix."""
    sdfg = build_sdfg(_SRC_SECTION, tmp_path / "sdfg", name="run", entry="m_seca::run").build()
    n = 4
    # asfortranarray of a C-order reshape -> owned F-contiguous copy (reshape(order="F")
    # would be a non-owning view, which DaCe rejects as a program arg).
    a = np.asfortranarray(np.arange(1.0, 2 * n + 1).reshape((2, n)))
    out = np.zeros(n, dtype=np.float64, order="F")
    sdfg(a=a, out=out, n=np.int32(n))
    expected = a[0, :] + 10.0 * a[1, :]
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)


_SRC_REALLOC = """
SUBROUTINE realloc(out)
  IMPLICIT NONE
  REAL(8), INTENT(OUT) :: out
  REAL(8), ALLOCATABLE :: a(:)
  ALLOCATE(a(2))
  a = 1.0D0
  out = a(1)
  DEALLOCATE(a)
  ALLOCATE(a(3))
  a = 2.0D0
  out = out + a(3)
  DEALLOCATE(a)
END SUBROUTINE
"""


def test_section_alias_after_a_build_that_reallocates_the_same_name(tmp_path):
    """A prior build in the same process re-allocating ``a`` (aliased ``a_alloc1``) must not rename this build's ``a``."""
    assert "a_alloc1" in build_sdfg(_SRC_REALLOC, tmp_path / "realloc", name="realloc").build().arrays
    test_inlined_function_section_alias_reads_correct_column(tmp_path / "section")


# (b) -------------------------------------------------------------------
_SRC_VALUE_INDEX = """
MODULE m_idxb
  IMPLICIT NONE
  TYPE :: tbl
    REAL(8), POINTER :: data(:, :, :)
  END TYPE
CONTAINS
  SUBROUTINE run(t, sel, out, n)
    IMPLICIT NONE
    INTEGER, INTENT(IN) :: n
    TYPE(tbl), INTENT(IN) :: t
    REAL(8), INTENT(IN) :: sel(3, n)
    REAL(8), INTENT(OUT) :: out(n)
    INTEGER :: j, i(3)
    DO j = 1, n
      i = NINT(sel(:, j))
      out(j) = t % data(i(1), i(2), i(3))
    END DO
  END SUBROUTINE run
END MODULE m_idxb
"""


def test_value_symbol_index_on_pointer_member_is_one_based(tmp_path):
    """(b) ``i = NINT(sel(:,j))`` then ``t%data(i(1),i(2),i(3))`` -- the pointer-member
    read must map ``data(k)`` -> ``data[k-1]``."""
    sdfg = build_sdfg(_SRC_VALUE_INDEX, tmp_path / "sdfg", name="run", entry="m_idxb::run").build()
    # sz > largest selector so an off-by-one read stays in bounds -> clean value
    # mismatch, not a segfault.  Mirrors graupel/getv's data path.
    n, sz = 2, 4
    data = np.asfortranarray(np.arange(float(sz**3)).reshape((sz, sz, sz)))
    # selector j -> index (j, j, j), 1-based; j in 1..n, all < sz.
    sel = np.asfortranarray(np.array([[1.0, 2.0]] * 3, dtype=np.float64))  # (3, n)
    out = np.zeros(n, dtype=np.float64, order="F")
    # Deferred-shape POINTER member: lower bounds bind explicitly (1-based here).
    sdfg(
        t_data=data,
        sel=sel,
        out=out,
        n=np.int32(n),
        offset_t_data_d0=np.int64(1),
        offset_t_data_d1=np.int64(1),
        offset_t_data_d2=np.int64(1),
    )
    # out(j) = data(i,i,i) with i = j -> numpy data[j-1, j-1, j-1].
    expected = np.array([data[j - 1, j - 1, j - 1] for j in range(1, n + 1)])
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)


def test_whole_array_use_of_a_leading_section_alias_stops_at_its_extent(tmp_path):
    """``a(1:m)`` passed to ``x(n)`` is a section alias starting at 1; ``SUM(x)`` must stop at ``m``, not at the end of
    ``a`` (QE h_psi's ``tgwave_g2r(orbital(1 : ngk(1), ...), ...)``)."""
    src = """
subroutine inner(x, n, s)
  integer, intent(in) :: n
  real(8), intent(in) :: x(n)
  real(8), intent(out) :: s
  s = sum(x)
end subroutine
subroutine top(m, a, s)
  integer, intent(in) :: m
  real(8), intent(inout) :: a(8)
  real(8), intent(out) :: s
  call inner(a(1:m), m, s)
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="top", entry="top").build()
    s = np.zeros(1)
    sdfg(m=np.int32(2), a=np.arange(1.0, 9.0), s=s)
    assert s[0] == 3.0


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        test_inlined_function_section_alias_reads_correct_column(Path(tmp) / "a")
        test_section_alias_after_a_build_that_reallocates_the_same_name(Path(tmp) / "b")
        test_value_symbol_index_on_pointer_member_is_one_based(Path(tmp) / "c")
        test_whole_array_use_of_a_leading_section_alias_stops_at_its_extent(Path(tmp) / "d")
