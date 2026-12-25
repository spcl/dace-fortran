# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Whole-array reads of an OPTIONAL dummy bound to a rank-reducing section."""

import numpy as np
import pytest

from tests._util import build_sdfg

_SRC = """
MODULE optional_section_mod
CONTAINS
  SUBROUTINE leaf(opt_q, out)
    REAL(8), INTENT(IN), OPTIONAL :: opt_q(:, :)
    REAL(8), INTENT(OUT) :: out(:, :)
    REAL(8) :: z(4, 3)
    IF (PRESENT(opt_q)) THEN
      z(:, :) = opt_q(:, :)
    ELSE
      z(:, :) = 0.0D0
    END IF
    out(:, :) = z(:, :)
  END SUBROUTINE leaf

  SUBROUTINE middle(q, out, j)
    REAL(8), INTENT(IN) :: q(:, :, :)
    REAL(8), INTENT(OUT) :: out(:, :)
    INTEGER, INTENT(IN) :: j
    CALL leaf(q(:, j, :), out)
  END SUBROUTINE middle

  SUBROUTINE run(q, out, j)
    REAL(8), INTENT(IN) :: q(:, :, :)
    REAL(8), INTENT(OUT) :: out(:, :)
    INTEGER, INTENT(IN) :: j
    CALL middle(q, out, j)
  END SUBROUTINE run
END MODULE optional_section_mod
"""


def test_optional_section_actual_whole_array_read(tmp_path):
    """Splice the rank-2 dummy access into the rank-3 source, retaining j."""
    sdfg = build_sdfg(_SRC, tmp_path / "sdfg", name="run", entry="optional_section_mod::run").build()
    q = np.asfortranarray(np.arange(72.0).reshape((4, 6, 3)))
    out = np.zeros((4, 3), order="F")
    sdfg(q=q, out=out, j=np.int32(5))
    np.testing.assert_array_equal(out, q[:, 4, :])


_ZERO_SRC = """
MODULE optional_zero_section_mod
CONTAINS
  SUBROUTINE clear(opt_q)
    REAL(8), INTENT(INOUT) :: opt_q(:, :, :)
    opt_q = 0.0D0
  END SUBROUTINE clear

  SUBROUTINE section(opt_q, k1, k2)
    REAL(8), INTENT(INOUT) :: opt_q(:, :, :)
    INTEGER, INTENT(IN) :: k1, k2
    CALL clear(opt_q(:, :, k1:k2))
  END SUBROUTINE section

  SUBROUTINE middle(q, j, k1, k2)
    REAL(8), INTENT(INOUT) :: q(:, :, :, :)
    INTEGER, INTENT(IN) :: j, k1, k2
    CALL section(q(:, :, :, j), k1, k2)
  END SUBROUTINE middle

  SUBROUTINE run(q, j, k1, k2)
    REAL(8), INTENT(INOUT) :: q(:, :, :, :)
    INTEGER, INTENT(IN) :: j, k1, k2
    CALL middle(q, j, k1, k2)
  END SUBROUTINE run
END MODULE optional_zero_section_mod
"""


def test_optional_section_actual_whole_array_write(tmp_path):
    """Splice a whole-array zero fill into its rank-4 destination section."""
    sdfg = build_sdfg(_ZERO_SRC, tmp_path / "sdfg", name="run", entry="optional_zero_section_mod::run").build()
    original = np.arange(192.0).reshape((4, 3, 4, 4))
    q = np.asfortranarray(original.copy())
    sdfg(q=q, j=np.int32(2), k1=np.int32(2), k2=np.int32(3))
    np.testing.assert_array_equal(q[:, :, 1:3, 1], 0.0)
    untouched = original.copy()
    untouched[:, :, 1:3, 1] = 0.0
    np.testing.assert_array_equal(q, untouched)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
