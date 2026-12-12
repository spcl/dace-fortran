# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""RED front (pass layer): ``hlfir-lift-aos-pointer-records`` assumes 1-based
lower bounds for the rebind targets and the AoS itself.

``LiftAosPointerRecords.cpp`` mints the flat ``q_<member>`` concat with a plain
``fir.shape`` (lower bound 1), copies each target with a ``1..extent`` loop
(``emitCopyLoop``) and rewrites every access with the inner indices verbatim
(``rewriteAccess``).  When a rebind target (or the AoS outer array) has a
non-default lower bound, the copy misses the first element / reads out of
bounds and every access is off by ``lb - 1``.

Evidence on 9837d2f (before fix):

* ``test_inner_nondefault_lower_bound_targets``: SDFG builds and runs, but
  returns ``99.0`` instead of ``110.0`` (drops ``a1(0) + a2(0)`` and reads the
  out-of-bounds ``a1(4)``/``a2(4)`` as zero).
* ``test_inner_nondefault_lower_bound_lbound``: ``LBOUND(q(1)%p, 1)`` answers
  ``1`` instead of ``0`` (``answerShapeQueries`` hard-codes the lower bound).
* ``test_outer_nondefault_lower_bound``: the build itself dies with
  ``InvalidSDFGEdgeError: Memlet subset negative out-of-bounds (...
  edge q_p_0[-1, ...])`` -- the pass prepends the verbatim 0-based outer
  index onto its 1-based concat.
"""

import numpy as np

from tests._util import build_sdfg

_INNER_LB_SRC = """
module m
  implicit none
  type tp
    real(8), pointer :: p(:)
  end type
contains
  subroutine run(n, a1, a2, out, lb)
    integer :: n, i, lb
    real(8), target :: a1(0:n), a2(0:n)
    real(8), intent(out) :: out
    type(tp) :: q(2)
    q(1) % p => a1
    q(2) % p => a2
    out = 0.0d0
    do i = 0, n
      out = out + q(1) % p(i) + q(2) % p(i)
    end do
    lb = lbound(q(1) % p, 1)
  end subroutine
end module
"""


def _run_inner(tmp_path):
    sdfg = build_sdfg(_INNER_LB_SRC, tmp_path, name="aos_lb", entry="m::run").build()
    sdfg.validate()
    a1 = np.asfortranarray(np.array([1.0, 2.0, 3.0, 4.0]))
    a2 = np.asfortranarray(np.array([10.0, 20.0, 30.0, 40.0]))
    out = np.zeros(1)
    lb = np.zeros(1, dtype=np.int32)
    sdfg(n=np.int32(3), a1=a1, a2=a2, out=out, lb=lb)
    return float(out[0]), int(lb[0])


def test_inner_nondefault_lower_bound_targets(tmp_path):
    """Reads through ``q(c)%p`` of 0-based targets sum every element."""
    got, _ = _run_inner(tmp_path)
    assert got == 110.0


def test_inner_nondefault_lower_bound_lbound(tmp_path):
    """``LBOUND`` of the lifted member reports the target's lower bound."""
    _, lb = _run_inner(tmp_path)
    assert lb == 0


_OUTER_LB_SRC = """
module m
  implicit none
  type tp
    real(8), pointer :: p(:)
  end type
contains
  subroutine run(n, a0, a1, out)
    integer :: n, i, idx
    real(8), target :: a0(n), a1(n)
    real(8), intent(out) :: out
    type(tp) :: q(0:1)
    q(0) % p => a0
    q(1) % p => a1
    out = 0.0d0
    do idx = 0, 1
      do i = 1, n
        out = out + q(idx) % p(i)
      end do
    end do
  end subroutine
end module
"""


def test_outer_nondefault_lower_bound(tmp_path):
    """A 0-based AoS outer array builds and reads back both members."""
    sdfg = build_sdfg(_OUTER_LB_SRC, tmp_path, name="aos_outer_lb", entry="m::run").build()
    sdfg.validate()
    a0 = np.asfortranarray(np.array([1.0, 2.0, 3.0]))
    a1 = np.asfortranarray(np.array([10.0, 20.0, 30.0]))
    out = np.zeros(1)
    sdfg(n=np.int32(3), a0=a0, a1=a1, out=out)
    assert float(out[0]) == 66.0


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
