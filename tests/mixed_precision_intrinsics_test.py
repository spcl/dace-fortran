import numpy as np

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
    """Equal lower-precision DOT_PRODUCT operands retain gfortran's intrinsic semantics."""
    src = """
    SUBROUTINE run(x, y, out)
      REAL(4), INTENT(IN) :: x(3), y(3)
      REAL(8), INTENT(OUT) :: out
      out = DOT_PRODUCT(x, y)
    END SUBROUTINE run
    """
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="run", entry="run").build()
    x = np.array([1, 2, 3], dtype=np.float32, order="F")
    y = np.array([4, 5, 6], dtype=np.float32, order="F")
    out = np.zeros(1, dtype=np.float64)
    sdfg(x=x, y=y, out=out)
    np.testing.assert_allclose(out[0], np.dot(x, y), rtol=1e-12, atol=1e-12)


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
