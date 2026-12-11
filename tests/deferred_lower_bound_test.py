# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Deferred-shape lower bounds must come from the allocation/caller, never
from the deepest literal subscript in the kernel (issue #26).

``inferLowerBoundsFromLiteralAccesses`` used to fold ``end_block(-10)`` to
``lbound == -10``. The true bound lives with the caller (ICON allocates
``-13:7`` at higher MPI rank counts), so every access was off by
``true_lb - folded_lb`` slots -- silent wrong numerics that only show at 4+
ranks. The bridge now leaves such dims free (``"?"``) and binds the true
bound at call time via ``lbound``; a direct ``sdfg()`` call without the
offset raises instead of defaulting to 1.
"""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg

# Deferred-shape ALLOCATABLE dummy read at a negative literal only. The
# literal proves lbound <= -10, never lbound == -10.
_NEG_LIT_SRC = """
subroutine k(arr, out)
  implicit none
  real(8), allocatable, intent(in) :: arr(:)
  real(8), intent(out) :: out
  out = arr(-10) * 2.0d0
end subroutine k
"""

# In-TU constant allocation beats any literal seen in the body. The allocation
# bound (-11) differs from the deepest literal touched (-10), so only the
# alloc-site bound reads correctly.
_ALLOC_SITE_SRC = """
subroutine k2(out)
  implicit none
  real(8), allocatable :: arr(:)
  real(8), intent(out) :: out(3)
  integer :: i
  allocate(arr(-11:7))
  do i = -11, 7
    arr(i) = i * 10
  end do
  out(1) = arr(-10)
  out(2) = arr(-8)
  out(3) = arr(5)
  deallocate(arr)
end subroutine k2
"""

# Positive-only literals keep the Fortran-default lb == 1.
_POS_ONLY_SRC = """
subroutine k5(arr, n, out)
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: arr(n)
  real(8), intent(out) :: out
  out = arr(1) + arr(n)
end subroutine k5
"""


def test_literal_mismatch_keeps_free_offset(tmp_path: Path):
    """Allocation (-13:7) vs deepest literal (-10): the offset must stay free
    (bound by the caller), and a run bound to the true lb must match the numpy
    reference. The old fold (offset == -10) reads three slots low."""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(_NEG_LIT_SRC, sdfg_dir, name="k", entry="k").build()
    sdfg.validate()

    assert "offset_arr_d0" in sdfg.arglist(), (
        f"offset_arr_d0 must stay free on the SDFG signature; arglist: {list(sdfg.arglist().keys())}"
    )

    # lb == -13: Fortran arr(-10) is the 4th element (0-based 3).
    buf = np.asfortranarray(np.arange(1.0, 22.0))
    out = np.zeros(1)
    sdfg(arr=buf, out=out, offset_arr_d0=np.int64(-13))
    assert out[0] == pytest.approx(2.0 * buf[3])


def test_rank_count_bound_sweep(tmp_path: Path):
    """Same kernel under several allocation lower bounds (-10/-11/-13, a stand-in
    for 2/4/8-rank decompositions): every rank count must match once bound to
    its true lb. The old fold passed only lb == -10."""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(_NEG_LIT_SRC, sdfg_dir, name="k", entry="k").build()
    sdfg.validate()

    for lb in (-10, -11, -13):
        n = 7 - lb + 1
        buf = np.asfortranarray(np.arange(1.0, n + 1.0) * 10.0)
        out = np.zeros(1)
        sdfg(arr=buf, out=out, offset_arr_d0=np.int64(lb))
        # Fortran arr(-10) sits at 0-based index -10 - lb.
        assert out[0] == pytest.approx(2.0 * buf[-10 - lb]), f"wrong value for allocation lb {lb}"


def test_direct_call_without_offset_raises(tmp_path: Path):
    """Calling the deferred-literal kernel without its offset must raise a
    meaningful error -- never silently default to 1 (which SEGVs/misreads)."""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(_NEG_LIT_SRC, sdfg_dir, name="k", entry="k").build()
    sdfg.validate()

    buf = np.asfortranarray(np.arange(1.0, 22.0))
    out = np.zeros(1)
    with pytest.raises(ValueError, match=r"offset.*unbound"):
        sdfg(arr=buf, out=out)


def test_alloc_site_beats_literal(tmp_path: Path):
    """In-TU ``allocate(arr(-11:7))`` is authoritative even though the body only
    touches -10 and deeper: a run must read the alloc-site bound, not the
    deepest literal (-10 would shift every read one slot low)."""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(_ALLOC_SITE_SRC, sdfg_dir, name="k2", entry="k2").build()
    sdfg.validate()

    out = np.zeros(3)
    sdfg(out=out)
    np.testing.assert_array_equal(out, [-100, -80, 50])


def test_positive_literal_keeps_lb_one(tmp_path: Path):
    """Positive-only literals keep lb == 1: direct calls work with no explicit
    offset and match the reference."""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(_POS_ONLY_SRC, sdfg_dir, name="k5", entry="k5").build()
    sdfg.validate()

    n = 5
    rng = np.random.default_rng(0)
    arr = np.asfortranarray(rng.random(n))
    out = np.zeros(1)
    # No offset_* argument: lb == 1 is authoritative here.
    sdfg(arr=arr, n=np.int32(n), out=out)
    assert out[0] == pytest.approx(arr[0] + arr[n - 1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
