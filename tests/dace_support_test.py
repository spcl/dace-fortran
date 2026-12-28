# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Ported from f2dace/dev:tests/fortran/dace_support_test.py."""

import numpy as np

from tests._util import build_sdfg


def test_fortran_frontend_simplify(tmp_path):
    """SDFG output from the Fortran frontend composes with DaCe's standard simplify pipeline."""
    test_string = """
                    PROGRAM symbol_test
                    implicit none
                    double precision d(2,3)
                    CALL symbol_test_function(d)
                    end

                    SUBROUTINE symbol_test_function(d)
                    double precision d(2,3)
                    integer a,b

                    a=1
                    b=2
                    d(:,:)=0.0
                    d(a,b)=5

                    END SUBROUTINE symbol_test_function
                    """
    sdfg = build_sdfg(test_string, tmp_path, name="symbol_test", entry="symbol_test_function").build()
    a = np.full([2, 3], 42, order="F", dtype=np.float64)
    sdfg(d=a)
    assert a[0, 0] == 0
    assert a[0, 1] == 5
    assert a[1, 2] == 0


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
