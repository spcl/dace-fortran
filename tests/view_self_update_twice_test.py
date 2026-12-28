# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Two self-updates on the same view dummy in the same block.

Minimal repro of cloudsc's lines 1369-1378 PLUDE pattern: a section-slice
INOUT dummy gets two back-to-back self-updates in one inlined-callee block.
Without the Phase I split + view-writeback cache reset, the second update
reads through the write-side view (``in=1, out=2`` -- DaCe's ``get_view_edge``
can't disambiguate). Variants: plain, and wrapped in an IF (lifts the cond to
an interstate edge). E2e against an f2py-compiled reference.
"""

import numpy as np

from tests._helpers import f2py
from tests._util import build_sdfg

_DRIVER_PROLOGUE_HEAD = """
MODULE kernel_mod
CONTAINS
"""

_DRIVER_PROLOGUE_TAIL = """
SUBROUTINE driver(t, klon, klev, nb)
integer, intent(in) :: klon, klev, nb
double precision, intent(inout) :: t(klon, klev, nb)
integer ibl
DO ibl = 1, nb
    CALL accumulate(t(:, :, ibl), klon, klev)
ENDDO
END SUBROUTINE driver
END MODULE kernel_mod
"""


def _run(tmp_path, src, name, klon=4, klev=5, nb=3, seed=7):
    ref = f2py(src, tmp_path / "ref", f"{name}_ref")
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(src, sdfg_dir, name=name, entry="driver").build()

    rng = np.random.default_rng(seed)
    t_in = np.asfortranarray(rng.random((klon, klev, nb)))

    t_ref = np.asfortranarray(t_in.copy())
    ref.kernel_mod.driver(t_ref, klon, klev, nb)

    t = np.asfortranarray(t_in.copy())
    sdfg(t=t, klon=klon, klev=klev, nb=nb)
    np.testing.assert_allclose(t, t_ref, rtol=1e-12, atol=1e-12)


def test_fortran_frontend_view_self_update_twice(tmp_path):
    """Plain back-to-back self-updates on a view dummy  --  no IF wrap."""
    src = (
        _DRIVER_PROLOGUE_HEAD
        + """
SUBROUTINE accumulate(x, klon, klev)
integer :: klon, klev
double precision x(klon, klev)
integer i, j
DO j = 1, klev
    DO i = 1, klon
        x(i, j) = x(i, j) + 10.0
        x(i, j) = x(i, j) + 100.0
    ENDDO
ENDDO
END SUBROUTINE accumulate
"""
        + _DRIVER_PROLOGUE_TAIL
    )
    _run(tmp_path, src, "view_self_update_twice")


def test_fortran_frontend_view_self_update_twice_in_if(tmp_path):
    """Same back-to-back self-updates, this time wrapped in an IF
    --  exactly the cloudsc lines 1364-1385 shape."""
    src = (
        _DRIVER_PROLOGUE_HEAD
        + """
SUBROUTINE accumulate(x, klon, klev)
integer :: klon, klev
double precision x(klon, klev)
integer i, j
DO j = 1, klev
    DO i = 1, klon
        IF (x(i, j) > 0.5) THEN
            x(i, j) = x(i, j) + 10.0
            x(i, j) = x(i, j) + 100.0
        ENDIF
    ENDDO
ENDDO
END SUBROUTINE accumulate
"""
        + _DRIVER_PROLOGUE_TAIL
    )
    _run(tmp_path, src, "view_self_update_twice_if")


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
