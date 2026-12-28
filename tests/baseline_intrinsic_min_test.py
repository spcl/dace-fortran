# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Baseline HLFIR coverage: MIN intrinsic with mixed scalar/array reads.  Split out of ``ported_from_f2dace_windmill_test.py``.

Legacy-behavior anchor (incl. the 0-size MINVAL(dt) edge case); the HLFIR lowering
is pinned by tests/intrinsic_minmaxval_test.py -- do not merge."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg, f2py_compile


def _build(src: str, tmp: Path, name: str):
    tmp.mkdir(parents=True, exist_ok=True)
    return build_sdfg(src, tmp, name=name, pipeline="hlfir-propagate-shapes").build()


def test_min_intrinsic(tmp_path):
    src = """
subroutine min_res(d, res)
  implicit none
  real(4), intent(inout) :: d(2)
  real(4), intent(inout) :: res(2)
  real(4) :: temp
  temp = 88.0
  d(1) = d(1) * 2.0
  temp = min(d(1), temp)
  res(1) = temp + 10.0
end subroutine min_res
"""
    mod = f2py_compile(src, tmp_path / "ref", "min_res")
    sdfg = _build(src, tmp_path / "sdfg", name="min_res")

    d_ref = np.full(2, 42.0, order="F", dtype=np.float32)
    r_ref = np.full(2, 42.0, order="F", dtype=np.float32)
    mod.min_res(d_ref, r_ref)

    d_sdfg = np.full(2, 42.0, dtype=np.float32)
    r_sdfg = np.full(2, 42.0, dtype=np.float32)
    sdfg(d=d_sdfg, res=r_sdfg)
    np.testing.assert_allclose(r_sdfg, r_ref)


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
