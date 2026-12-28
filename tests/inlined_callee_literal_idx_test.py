# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Lower-bound handling through an inlined subroutine call.

Pinpointed in ``velocity_full`` bisection: ICON passes a literal (e.g. ``-5``)
to an inlined callee, which stashes it into a local and indexes through it.
Literals never become the bound (issue #26): the offset stays free and the
caller binds the true lb, so ``arr(-5)`` can never silently lower with a
wrong default again.
"""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg

_SRC = """
module mo_callee
  implicit none
  contains
  subroutine read_end_index(arr, irl_end, out)
    integer, allocatable, intent(in) :: arr(:)
    integer, intent(in) :: irl_end
    integer, intent(out) :: out
    integer :: local
    local = irl_end
    out = arr(local)
  end subroutine read_end_index
end module mo_callee

module outer_mod
  use mo_callee, only: read_end_index
  implicit none
  contains
  subroutine outer(arr, out)
    integer, allocatable, intent(in) :: arr(:)
    integer, intent(out) :: out
    call read_end_index(arr, -5, out)
  end subroutine outer
end module outer_mod
"""


def test_inlined_callee_propagates_negative_literal(tmp_path: Path):
    """Literal ``-5`` passed to an inlined callee, stashed into a local, then indexed:
    the offset stays free (issue #26: literals never become bounds) and the caller
    binds the true lb explicitly."""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(_SRC, sdfg_dir, name="outer", entry="outer_mod::outer").build()
    sdfg.validate()

    assert "offset_arr_d0" in sdfg.arglist(), (
        f"expected offset_arr_d0 to be free on SDFG signature; arglist: {list(sdfg.arglist().keys())}"
    )

    arr = np.asfortranarray(np.array([100, 200, 300, 400, 500], dtype=np.int32))  # 5 elements
    out = np.zeros(1, dtype=np.int32, order="F")
    sdfg(arr=arr, out=out, arr_d0=np.int64(5), offset_arr_d0=np.int64(-5))
    assert out[0] == 100, f"arr(-5) (first element with lb=-5) should be 100; got {out[0]}"


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
