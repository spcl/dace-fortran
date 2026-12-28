# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A whole-array SECTION actual (``call sub(arr(:,:,:))``) is the same argument as ``arr``.

Fortran says the two spellings are identical (13.7.1: an actual argument that is a whole array is the same however
it is subscripted with full ranges).  The bridge used to disagree: a callee dummy bound to ``arr`` collapsed onto the
caller's declare (``asAssumedShapeAlias``), but one bound to ``arr(:,:,:)`` stopped at the ``hlfir.designate``.
That left the dummy aliasing whatever the designate's base happened to be once ``hlfir-inline-all`` had spliced the
caller in -- often a *sibling dummy*, not storage.  A second-level section then produced a ``view_alias`` whose
``view_source`` named no SDFG descriptor at all and the build died with::

    ValueError: view_alias 'src' has no usable view source: view_source='...' is not a registered array

The fix peels a full-range section in ``asAssumedShapeAlias``'s memref walk (``isWholeArraySection``), so both
spellings reach the same root declare.
"""

from pathlib import Path

import dace
import numpy as np
import pytest

from tests._util import build_sdfg, have_flang

pytestmark = pytest.mark.skipif(not have_flang(), reason="no LLVM flang on PATH")


def _assert_view_descriptors(sdfg):
    """Every view alias must be a real, fully-resolved descriptor over its source storage.

    ``view_source`` is bridge-side ``VarInfo`` metadata and is NOT carried on ``dace.data.ArrayView``, so there is
    nothing source-side to assert here.  The original bug (no registered view source at all) is covered by the
    build succeeding -- it died in ``build()`` with ``ValueError: view_alias 'src' has no usable view source``.
    What is checkable on the SDFG side is that each view kept concrete extents, a rank consistent with its stride
    list, and symbol-free (closed-form) spans.
    """
    views = {name: desc for name, desc in sdfg.arrays.items() if isinstance(desc, dace.data.ArrayView)}
    for name, desc in views.items():
        assert "?" not in str(desc.to_json()), f"{name!r} contains an unresolved view span: {desc.to_json()}"
        assert len(desc.shape) == len(desc.strides), (name, desc.shape, desc.strides)
        # A view is storage-less by construction; a source-backed alias must not own a pool or be top-level.
        assert desc.transient, f"{name!r} is a view but not transient (it would claim its own storage)"
        assert not desc.toplevel, f"{name!r} is a view but top-level (it would be an SDFG argument)"
        assert set(map(str, desc.free_symbols)) <= set(map(str, sdfg.free_symbols)), (
            name,
            sorted(map(str, desc.free_symbols)),
            sorted(map(str, sdfg.free_symbols)),
        )
    return views


# The forwarding chain the bug needed: the OUTER actual is a whole-array section (the one that used to mis-collapse)
# and the INNER dummy forwards a sub-range of it (which mints the second-level view alias that failed to resolve).
_CHAIN = """
module whole_section_actual_mod
  implicit none
contains
  subroutine deepest(y, s)
    real(8), intent(in) :: y(:,:,:)
    real(8), intent(out) :: s
    s = sum(y)
  end subroutine

  subroutine mid(x, s)
    real(8), intent(in) :: x(:,:,:)
    real(8), intent(out) :: s
    integer :: slev, elev
    slev = 2
    elev = 9
    call deepest(x(:, slev:elev, :), s)
  end subroutine

  subroutine outer(s)
    real(8), intent(out) :: s
    real(8), target :: arr(32,10,1)
    integer :: i, j, k
    do k = 1, 1
      do j = 1, 10
        do i = 1, 32
          arr(i,j,k) = dble(i) + 100.0d0*dble(j) + 10000.0d0*dble(k)
        end do
      end do
    end do
    call mid(arr(:,:,:), s)
  end subroutine
end module
"""

# Same program, whole-array actual spelled WITHOUT the section notation: the reference lowering.
_CHAIN_PLAIN = _CHAIN.replace("call mid(arr(:,:,:), s)", "call mid(arr, s)")


def test_whole_array_section_actual_builds(tmp_path: Path):
    """``call mid(arr(:,:,:), s)`` must build -- previously a ``view_alias`` with no resolvable source."""
    builder = build_sdfg(_CHAIN, tmp_path, name="whole_section_build", entry="whole_section_actual_mod::outer")
    sdfg = builder.build()
    assert sdfg is not None
    _assert_view_descriptors(sdfg)


def test_whole_array_section_and_plain_actual_lower_identically(tmp_path: Path):
    """The two spellings must produce the same descriptor set -- that IS the bug's contract."""
    sec = build_sdfg(_CHAIN, tmp_path, name="whole_section_eq_sec", entry="whole_section_actual_mod::outer").build()
    plain = build_sdfg(
        _CHAIN_PLAIN, tmp_path, name="whole_section_eq_plain", entry="whole_section_actual_mod::outer"
    ).build()
    assert sorted(sec.arrays) == sorted(plain.arrays)
    # Both spellings must carry the same resolved view descriptors (the failure mode this guards).
    assert _assert_view_descriptors(sec).keys() == _assert_view_descriptors(plain).keys()


def test_whole_array_section_actual_numerical(tmp_path: Path):
    """``sum(x(:, 2:9, :))`` through the section-actual chain matches numpy exactly."""
    sdfg = build_sdfg(_CHAIN, tmp_path, name="whole_section_num", entry="whole_section_actual_mod::outer").build()

    arr = np.zeros((32, 10, 1), order="F")
    for k in range(1):
        for j in range(10):
            for i in range(32):
                arr[i, j, k] = (i + 1) + 100.0 * (j + 1) + 10000.0 * (k + 1)
    expect = float(arr[:, 1:9, :].sum())  # Fortran 2:9 == python 1:9

    s = np.zeros((1,), dtype=np.float64, order="F")
    sdfg(s=s)
    assert s[0] == pytest.approx(expect, rel=1e-12)


# A genuine SUB-RANGE actual must NOT be treated as a whole-array alias: it still needs its own view, sized to the
# section, or the callee would read past the slab it was given.
def test_subrange_actual_still_gets_its_own_view(tmp_path: Path):
    src = """
module subrange_actual_mod
  implicit none
contains
  subroutine sink(y, s)
    real(8), intent(in) :: y(:,:,:)
    real(8), intent(out) :: s
    s = sum(y)
  end subroutine

  subroutine outer(s)
    real(8), intent(out) :: s
    real(8), target :: arr(8,10,1)
    arr = 1.0d0
    call sink(arr(1:7,:,:), s)
  end subroutine
end module
"""
    sdfg = build_sdfg(src, tmp_path, name="subrange_actual", entry="subrange_actual_mod::outer").build()
    views = _assert_view_descriptors(sdfg).values()
    assert views, "a sub-range actual must still materialise a view"
    assert any(int(v.shape[0]) == 7 for v in views if len(v.shape) == 3), [v.shape for v in views]

    arr_val = np.full((8, 10, 1), 1.0, order="F")
    expect = float(arr_val[0:7, :, :].sum())
    s = np.zeros((1,), dtype=np.float64, order="F")
    sdfg(s=s)
    assert s[0] == pytest.approx(expect, rel=1e-12)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
