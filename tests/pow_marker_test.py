# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Exponentiation lowering -- Flang's ``**`` becomes a Python ``**`` in the tasklet body.
All four Flang variants (``math.fpowi``/``math.powf``/``math.powi``/``math.ipowi``)
collapse to the same ``a ** b`` form; a downstream SDFG-level simplify pass rewrites
``**`` from the tasklet's types, no variant markers propagated here.

Each test pairs a structural check (``**`` surfaces, ``hlfir.no_reassoc`` passes through
transparently) with an e2e numerical check against numpy.
"""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg


def _tasklet_codes(sdfg) -> list[str]:
    from dace.sdfg import nodes as nd
    from dace.sdfg.state import ControlFlowRegion, SDFGState

    out = []

    def walk(region):
        if isinstance(region, SDFGState):
            for n in region.nodes():
                if isinstance(n, nd.Tasklet):
                    out.append(n.code.as_string)
        if isinstance(region, ControlFlowRegion):
            for n in region.nodes():
                walk(n)

    walk(sdfg)
    return out


def test_fpowi_surfaces_as_python_pow(tmp_path: Path):
    """``r = x**2`` (float**int literal, Flang emits ``math.fpowi``) lands in the tasklet
    as ``r = (x ** 2)`` and evaluates to ``x*x`` at run time."""
    src = """
subroutine pow_fpowi(x, r)
  implicit none
  real(8), intent(in)  :: x
  real(8), intent(out) :: r
  r = x**2
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="pow_fpowi", pipeline="hlfir-propagate-shapes").build()
    body = "\n".join(_tasklet_codes(sdfg))
    assert "**" in body, f"expected ** in tasklet, got: {body!r}"
    assert "?" not in body, f"bridge left a ? fallback, got: {body!r}"

    r = np.zeros(1, dtype=np.float64)
    sdfg(x=2.5, r=r)
    np.testing.assert_allclose(r[0], 2.5**2, rtol=1e-12, atol=1e-12)


def test_powf_surfaces_as_python_pow(tmp_path: Path):
    """``r = x**y`` (both float, ``math.powf``) also lowers to ``**``
    and evaluates to ``x**y`` numerically."""
    src = """
subroutine pow_powf(x, y, r)
  implicit none
  real(8), intent(in)  :: x, y
  real(8), intent(out) :: r
  r = x**y
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="pow_powf", pipeline="hlfir-propagate-shapes").build()
    body = "\n".join(_tasklet_codes(sdfg))
    assert "**" in body
    assert "?" not in body

    r = np.zeros(1, dtype=np.float64)
    sdfg(x=3.0, y=1.7, r=r)
    np.testing.assert_allclose(r[0], 3.0**1.7, rtol=1e-12, atol=1e-12)


def test_no_reassoc_wrapper_does_not_strand_inner_pow(tmp_path: Path):
    """Flang wraps parenthesised sums (``(x**2 + y**2)``) in ``hlfir.no_reassoc``; the
    bridge must recurse through it or the inner ``**`` surfaces as ``?``."""
    src = """
subroutine pow_sum(x, y, r)
  implicit none
  real(8), intent(in)  :: x, y
  real(8), intent(out) :: r
  r = 0.5d0 * (x**2 + y**2)
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="pow_sum", pipeline="hlfir-propagate-shapes").build()
    body = "\n".join(_tasklet_codes(sdfg))
    assert body.count("**") == 2, f"expected two **, got: {body!r}"
    assert "?" not in body

    r = np.zeros(1, dtype=np.float64)
    sdfg(x=3.0, y=4.0, r=r)
    np.testing.assert_allclose(r[0], 0.5 * (3.0**2 + 4.0**2), rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
