# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Verbatim port of f2dace/dev:tests/fortran/while_test.py.

f2dace wraps the test in a PROGRAM + CALL idiom; the HLFIR frontend runs on the
subroutine directly (cross-subroutine PROGRAM lowering isn't implemented yet), so the
port targets ``while_test_function`` directly."""

import numpy as np

from tests._util import build_sdfg


def test_fortran_frontend_while(tmp_path):
    src = """
SUBROUTINE while_test_function(d, res)
real, dimension(2) :: d
real, dimension(2) :: res

integer :: i
i = 0
res(1) = d(1) * 2
do while (i < 10)
    res(1) = res(1) + 1
    i = i + 1
end do

END SUBROUTINE while_test_function
"""
    sdfg = build_sdfg(src, tmp_path, name="while_test_function").build()

    inp = np.full([2], 42, order="F", dtype=np.float32)
    res = np.full([2], 42, order="F", dtype=np.float32)
    sdfg(d=inp, res=res, i=0)
    assert np.allclose(res, [94, 42])


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
