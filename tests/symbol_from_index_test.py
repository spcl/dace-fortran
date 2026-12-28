# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Local scalar used only as an array index should become an SDFG symbol, so writes emit an
interstate-edge assignment. Stricter than the current bridge: shape/loop-bound scalars land
as symbols already, but an "index-only scalar" (``ix`` in ``b(i) = a(ix); ix = ix + 1``) does not.
"""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg, f2py_compile

_HERE = Path(__file__).resolve().parent
_SRC_PATH = _HERE / "symbol_from_index.f90"


def test_symbol_from_index(tmp_path):
    mod = f2py_compile(_SRC_PATH, tmp_path / "ref", "idx_sym_ref")
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(_SRC_PATH.read_text(), sdfg_dir, name="idx_sym").build()
    sdfg.validate()

    n = 8
    a = np.arange(n, dtype=np.float64) + 1.0

    b_ref = np.zeros(n, order="F", dtype=np.float64)
    mod.idx_sym(np.asfortranarray(a), b_ref)

    b_sdfg = np.zeros(n, dtype=np.float64)
    sdfg(a=np.ascontiguousarray(a), b=b_sdfg, n=n)
    np.testing.assert_allclose(b_sdfg, b_ref, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
