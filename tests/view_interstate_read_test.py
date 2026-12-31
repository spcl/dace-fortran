# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A View read by an interstate assignment: an assumed-size dummy ``ind(*)`` aliasing a rank-2 actual, read into a
scalar the next condition tests (QE h_psi's ``hpsort_eps`` on ``igk_exx``)."""

import numpy as np

from tests._util import build_sdfg

_SRC = """
MODULE view_read_mod
CONTAINS
SUBROUTINE pick(n, ind, out)
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: n
  INTEGER, INTENT(INOUT) :: ind(*)
  INTEGER, INTENT(OUT) :: out
  INTEGER :: l, iind
  out = 0
  DO l = 1, n
    iind = ind(l)
    IF (iind > 1) out = out + iind
  END DO
END SUBROUTINE
SUBROUTINE driver(igk, n, nks, out)
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: n, nks
  INTEGER, INTENT(INOUT) :: igk(n, nks)
  INTEGER, INTENT(OUT) :: out
  INTEGER :: ik, o
  out = 0
  IF (nks == 1) THEN
    CALL pick(n, igk, o)
    out = o
  END IF
  IF (nks > 1) THEN
    DO ik = 1, nks
      CALL pick(n, igk(1, ik), o)
      out = out + o
    END DO
  END IF
END SUBROUTINE
END MODULE
"""


def test_assumed_size_view_read_on_an_interstate_edge(tmp_path):
    """Both calls: the whole actual (the View read on an interstate edge) and a column of it."""
    sdfg = build_sdfg(_SRC, tmp_path / "sdfg", name="view_interstate_read", entry="view_read_mod::driver").build()
    csdfg = sdfg.compile()
    for nks in (1, 2):
        igk = np.array(np.arange(1, 3 * nks + 1, dtype=np.int32).reshape(3, nks, order="F"), order="F")
        out = np.zeros(1, np.int32)
        csdfg(igk=igk, n=np.int32(3), nks=np.int32(nks), out=out)
        assert out[0] == sum(v for v in igk.ravel(order="F") if v > 1)


_SRC_KNOWN_BOUNDS = """
subroutine run(n, k, w, out)
  implicit none
  integer, intent(in) :: n, k
  real(8), intent(in) :: w(4)
  real(8), intent(out) :: out
  integer, allocatable :: g(:, :)
  allocate (g(n, 3))
  g = 1
  g(2, k) = 4
  out = 0.0d0
  call pick(g(2, k))
contains
  subroutine pick(x)
    integer, intent(in) :: x(2, 2)
    integer :: i
    do i = 1, 2
      if (x(i, 1) > 1) out = out + w(x(i, 1))
    end do
  end subroutine pick
end subroutine run
"""


def test_view_of_an_array_with_known_bounds(tmp_path):
    """The staged read names the source's bounds by their values: as symbols they would be free (QE's ``igk_exx``)."""
    sdfg = build_sdfg(_SRC_KNOWN_BOUNDS, tmp_path / "sdfg", name="view_known_bounds", entry="run").build()
    assert not [s for s in map(str, sdfg.free_symbols) if s.startswith("offset_")]
    out = np.zeros(1)
    sdfg(n=np.int32(3), k=np.int32(1), w=np.array([1.0, 2.0, 4.0, 8.0]), out=out)
    assert out[0] == 8.0


_SRC_VIEW_OF_A_VIEW = """
subroutine run(n, k, g, w, out)
  implicit none
  integer, intent(in) :: n, k
  integer, intent(in) :: g(n, 3)
  real(8), intent(in) :: w(4)
  real(8), intent(out) :: out
  out = 0.0d0
  call outer(g(2, k))
contains
  subroutine outer(x)
    integer, intent(in) :: x(2, 2)
    call inner(x)
  end subroutine outer
  subroutine inner(y)
    integer, intent(in) :: y(4)
    integer :: i, j
    do i = 1, 4
      j = y(i)
      if (j > 1) out = out + w(j)
    end do
  end subroutine inner
end subroutine run
"""


def test_view_of_a_view_is_linked_down_to_the_array(tmp_path):
    """A source view without its own link makes each of the two the viewed data of the other (QE's ``h_psi``)."""
    sdfg = build_sdfg(_SRC_VIEW_OF_A_VIEW, tmp_path / "sdfg", name="view_of_a_view", entry="run").build()
    g = np.asfortranarray(np.array([[1, 1, 1], [2, 3, 1], [1, 4, 1]], dtype=np.int32))
    out = np.zeros(1)
    sdfg(n=np.int32(3), k=np.int32(1), g=g, w=np.array([1.0, 2.0, 4.0, 8.0]), out=out)
    assert out[0] == 6.0  # g(2:3, 1), g(1:2, 2): 2, 1, 1, 3


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        test_assumed_size_view_read_on_an_interstate_edge(Path(tmp))
