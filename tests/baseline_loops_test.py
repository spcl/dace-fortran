# Copyright 2025-2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Baseline HLFIR coverage: DO WHILE and SELECT CASE (split from ported_from_f2dace_windmill_test.py)."""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg, f2py_compile


def _build(src: str, tmp: Path, name: str):
    tmp.mkdir(parents=True, exist_ok=True)
    return build_sdfg(src, tmp, name=name, pipeline="hlfir-propagate-shapes").build()


def test_select_case(tmp_path):
    """Simple SELECT CASE on a scalar dummy."""
    src = """
subroutine case_pick(v, out)
  implicit none
  integer, intent(in)    :: v
  integer, intent(inout) :: out
  select case (v)
  case (1)
    out = 10
  case (2)
    out = 20
  case default
    out = -1
  end select
end subroutine case_pick
"""
    mod = f2py_compile(src, tmp_path / "ref", "case_pick")
    sdfg = _build(src, tmp_path / "sdfg", name="case_pick")

    o_ref = np.zeros(1, order="F", dtype=np.int32)
    mod.case_pick(2, o_ref)
    # intent(in) -> plain Scalar; intent(inout) -> stays a length-1 Array (write-back)
    o_sdfg = np.zeros(1, dtype=np.int32)
    sdfg(v=2, out=o_sdfg)
    assert int(o_sdfg[0]) == int(o_ref[0])


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
