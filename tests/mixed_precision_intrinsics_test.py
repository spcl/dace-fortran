# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

from tests._util import build_sdfg


def test_dot_product_mixed_real_kinds(tmp_path):
    """DOT_PRODUCT converts the lower-precision operand instead of failing validation."""
    src = """
    SUBROUTINE run(x, y, out)
      REAL(4), INTENT(IN) :: x(3)
      REAL(8), INTENT(IN) :: y(3)
      REAL(8), INTENT(OUT) :: out
      out = DOT_PRODUCT(x, y)
    END SUBROUTINE run
    """
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="run", entry="run").build()
    x = np.array([1, 2, 3], dtype=np.float32, order="F")
    y = np.array([4, 5, 6], dtype=np.float64, order="F")
    out = np.zeros(1, dtype=np.float64)
    sdfg(x=x, y=y, out=out)
    np.testing.assert_allclose(out[0], np.dot(x, y), rtol=1e-12, atol=1e-12)


def test_dot_product_equal_lower_real_kinds(tmp_path):
    """DOT_PRODUCT of two equal lower-kind operands accumulates at THAT kind, not at the destination's.

    Both operands are REAL(4), so the operand promotion kind is REAL(4) and no operand staging happens at all;
    the assignment to the REAL(8) destination converts the finished sum.  Staging both operands up to the
    destination's REAL(8) instead -- what the bridge did before promotion moved to the operand kind -- accumulates
    in float64 and gets a different answer on these inputs.
    """
    src = """
    SUBROUTINE run(x, y, out)
      REAL(4), INTENT(IN) :: x(3), y(3)
      REAL(8), INTENT(OUT) :: out
      out = DOT_PRODUCT(x, y)
    END SUBROUTINE run
    """
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="run", entry="run").build()
    # 2**25 + 1 + 1: a REAL(4) accumulator rounds every partial sum back to 2**25 (spacing there is 4), a REAL(8)
    # one keeps the ones.  Unlike cancellation, this absorption is association-order independent -- every float32
    # evaluation tree over these values yields 2**25 -- so the assertion holds for any reassociation the target
    # compiler applies to the emitted reduction.
    x = np.array([2.0**25, 1.0, 1.0], dtype=np.float32, order="F")
    y = np.ones(3, dtype=np.float32, order="F")
    out = np.zeros(1, dtype=np.float64)
    sdfg(x=x, y=y, out=out)
    # Independent REAL(4) accumulation model: products and every partial sum rounded to float32, element order.
    expected = np.float32(0.0)
    for xi, yi in zip(x, y, strict=True):
        expected = np.float32(expected + np.float32(xi * yi))
    wide = np.dot(x.astype(np.float64), y.astype(np.float64))
    assert wide != float(expected), "inputs must separate float32 from float64 accumulation"
    np.testing.assert_allclose(out[0], expected, rtol=0, atol=0)


def test_dot_product_real_and_lower_complex_kind(tmp_path):
    """REAL(8) x COMPLEX(4) is COMPLEX(8): the promotion key is the REAL-part kind, not the byte count.

    Both operands occupy 8 bytes, so a byte-keyed promotion picks COMPLEX(4) and feeds the REAL(8) operand as a
    float32 -- which cancels a large term that survives in COMPLEX(8).  Fortran promotes the pair to COMPLEX(8)
    (max real-part kind, complex because an operand is), so the sum is accumulated in complex128.
    """
    src = """
    SUBROUTINE run(x, y, out)
      REAL(8), INTENT(IN) :: x(3)
      COMPLEX(4), INTENT(IN) :: y(3)
      COMPLEX(8), INTENT(OUT) :: out
      out = DOT_PRODUCT(x, y)
    END SUBROUTINE run
    """
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="run", entry="run").build()
    # Real part 1e8*1 + 1*1 + (-1e8)*0 = 1e8 + 1: a COMPLEX(4) accumulator swallows the +1 (eps at 1e8 is 8);
    # COMPLEX(8) keeps it.  The imaginary parts are exact in both kinds, so they check the complex result is
    # carried, not just its real part.
    x = np.array([1e8, 1.0, -1e8], dtype=np.float64, order="F")
    y = np.array([1 + 2j, 1 + 2j, 0j], dtype=np.complex64, order="F")
    out = np.zeros(1, dtype=np.complex128)
    sdfg(x=x, y=y, out=out)
    # Fortran semantics: both operands promoted to COMPLEX(8) (numpy's complex128), summed in complex128.
    expected = np.dot(x.astype(np.complex128), y.astype(np.complex128))
    assert expected.real == 100000001.0
    assert out[0] == expected


def test_dot_product_lower_precision_target(tmp_path):
    """DOT_PRODUCT accumulates at the operand promotion kind before assignment."""
    src = """
    SUBROUTINE run(x, y, out)
      REAL(4), INTENT(IN) :: x(3)
      REAL(8), INTENT(IN) :: y(3)
      REAL(4), INTENT(OUT) :: out
      out = DOT_PRODUCT(x, y)
    END SUBROUTINE run
    """
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="run", entry="run").build()
    x = np.array([1e8, 1.0, -1e8], dtype=np.float32, order="F")
    y = np.ones(3, dtype=np.float64, order="F")
    out = np.zeros(1, dtype=np.float32)
    sdfg(x=x, y=y, out=out)
    expected = np.float32(np.dot(x.astype(np.float64), y))
    np.testing.assert_allclose(out[0], expected, rtol=0, atol=0)


def test_dot_product_element_of_rank_reducing_actual(tmp_path):
    """Scalar libcall destination retains the caller's fixed section index."""
    src = """
    MODULE mixed_dot_element_mod
    CONTAINS
    SUBROUTINE leaf(out, x, y)
      REAL(8), INTENT(INOUT) :: out(:, :)
      REAL(4), INTENT(IN) :: x(3)
      REAL(8), INTENT(IN) :: y(3)
      INTEGER :: i, j
      DO j = 1, 2
        DO i = 1, 2
          out(i, j) = DOT_PRODUCT(x, y)
        END DO
      END DO
    END SUBROUTINE leaf

    SUBROUTINE middle(out, x, y, j)
      REAL(8), INTENT(INOUT) :: out(:, :, :)
      REAL(4), INTENT(IN) :: x(3)
      REAL(8), INTENT(IN) :: y(3)
      INTEGER, INTENT(IN) :: j
      CALL leaf(out(:, :, j), x, y)
    END SUBROUTINE middle

    SUBROUTINE run(out, x, y, j)
      REAL(8), INTENT(INOUT) :: out(:, :, :)
      REAL(4), INTENT(IN) :: x(3)
      REAL(8), INTENT(IN) :: y(3)
      INTEGER, INTENT(IN) :: j
      CALL middle(out, x, y, j)
    END SUBROUTINE run
    END MODULE mixed_dot_element_mod
    """
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="run", entry="mixed_dot_element_mod::run").build()
    x = np.array([1, 2, 3], dtype=np.float32, order="F")
    y = np.array([4, 5, 6], dtype=np.float64, order="F")
    out = np.asfortranarray(np.full((2, 2, 3), -1.0))
    sdfg(out=out, x=x, y=y, j=np.int32(2))
    expected = np.full((2, 2, 3), -1.0)
    expected[:2, :2, 1] = np.dot(x, y)
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
