# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Ported from f2dace/dev:tests/fortran/call_extract_test.py."""

import numpy as np

from tests._util import build_sdfg


def test_fortran_frontend_call_extract(tmp_path):
    test_string = """
                    PROGRAM intrinsic_call_extract
                    implicit none
                    real, dimension(2) :: d
                    real, dimension(2) :: res
                    CALL intrinsic_call_extract_test_function(d,res)
                    end

                    SUBROUTINE intrinsic_call_extract_test_function(d,res)
                    real, dimension(2) :: d
                    real, dimension(2) :: res

                    res(1) = SQRT(SIGN(EXP(d(1)), LOG(d(1))))
                    res(2) = MIN(SQRT(EXP(d(1))), SQRT(EXP(d(1))) - 1)

                    END SUBROUTINE intrinsic_call_extract_test_function
                    """

    sdfg = build_sdfg(
        test_string, tmp_path, name="intrinsic_call_extract", entry="intrinsic_call_extract_test_function"
    ).build()

    inp = np.full([2], 42, order="F", dtype=np.float32)
    res = np.full([2], 42, order="F", dtype=np.float32)
    sdfg(d=inp, res=res)
    assert np.allclose(res, [np.sqrt(np.exp(inp[0])), np.sqrt(np.exp(inp[0])) - 1])


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
