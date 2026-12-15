"""A whole-array SECTION actual (``call sub(arr(:,:,:))``) is the same argument as ``arr``.

Fortran say the two spellings are identical (13.7.1: an actual argument that is a whole array is the same however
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

import numpy as np
import pytest

from tests._util import build_sdfg, have_flang

def _no_flang() -> bool:
    return not have_flang()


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


@pytest.mark.skipif(_no_flang(), reason="needs flang")
def test_whole_array_section_actual_builds(tmp_path: Path):
    """``call mid(arr(:,:,:), s)`` must build -- previously a ``view_alias`` with no resolvable source."""
    builder = build_sdfg(_CHAIN, tmp_path, name="whole_section_build", entry="whole_section_actual_mod::outer")
    sdfg = builder.build()
    assert sdfg is not None


@pytest.mark.skipif(_no_flang(), reason="needs flang")
def test_whole_array_section_and_plain_actual_lower_identically(tmp_path: Path):
    """The two spellings must produce the same descriptor set -- that IS the bug's contract."""
    sec = build_sdfg(_CHAIN, tmp_path, name="whole_section_eq_sec", entry="whole_section_actual_mod::outer").build()
    plain = build_sdfg(
        _CHAIN_PLAIN, tmp_path, name="whole_section_eq_plain", entry="whole_section_actual_mod::outer"
    ).build()
    assert sorted(sec.arrays) == sorted(plain.arrays)
    # No alias may name a source the SDFG does not carry (the failure mode this guards).
    for name, desc in sec.arrays.items():
        src = getattr(desc, "view_source", "")
        assert not src or src in sec.arrays, f"{name!r} aliases non-existent {src!r}"


@pytest.mark.skipif(_no_flang(), reason="needs flang")
def test_whole_array_section_actual_numerical(tmp_path: Path):
    """``sum(x(:, 2:9, :))`` through the section-actual chain matches numpy exactly."""
    sdfg = build_sdfg(
        _CHAIN, tmp_path, name="whole_section_num", entry="whole_section_actual_mod::outer"
    ).build()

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
@pytest.mark.skipif(_no_flang(), reason="needs flang")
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
    views = [d for d in sdfg.arrays.values() if hasattr(d, "strides") and d.__class__.__name__ == "ArrayView"]
    assert views, "a sub-range actual must still materialise a view"
    assert any(int(v.shape[0]) == 7 for v in views if len(v.shape) == 3), [v.shape for v in views]

    arr_val = np.full((8, 10, 1), 1.0, order="F")
    expect = float(arr_val[0:7, :, :].sum())
    s = np.zeros((1,), dtype=np.float64, order="F")
    sdfg(s=s)
    assert s[0] == pytest.approx(expect, rel=1e-12)
