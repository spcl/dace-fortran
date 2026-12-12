# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""RED front (pass layer): ``hlfir-rewrite-pointer-assigns`` tags a
*conditional* rebind as an unconditional DaCe View.

``RewritePointerAssigns.cpp`` (P3 path) tags a whole-array rebind ``p => a``
with ``hlfir_bridge.pointer_view`` so ``extract_vars`` emits a View of the
target.  Unlike the interleaved-multi-rebind guard in the same function --
which loudly rejects reads no single rebind dominates -- the tag path never
checks that the rebind store dominates the loads it re-targets.  A rebind
inside ``IF (c)`` is therefore presented as unconditional: when the branch
is not taken the program must still read the caller's association, but the
SDFG reads the rebind target.

Evidence on 9837d2f (before fix): with ``c = .false.`` (branch untaken, ``p``
still associated with the caller's ``[1, 2, 3]``) the SDFG returns ``30.0``
(``a(1) + a(2)``) instead of ``3.0``.  The post-pass IR still carries the
rebind ``fir.store`` inside the ``fir.if`` while the declare carries the
unconditional ``pointer_view`` tag.  The ``c = .true.`` leg passes (30.0),
pinning the taken branch as unaffected.
"""

import numpy as np

from tests._util import build_sdfg

_SRC = """
module m
contains
  subroutine run(p, c, y)
    real(8), pointer, intent(inout) :: p(:)
    logical, intent(in) :: c
    real(8), intent(out) :: y
    real(8), target :: a(3)
    a(1) = 10.0d0
    a(2) = 20.0d0
    a(3) = 30.0d0
    if (c) p => a
    y = p(1) + p(2)
  end subroutine
end module
"""


def _run(tmp_path, c):
    sdfg = build_sdfg(_SRC, tmp_path, name="cond_rebind", entry="m::run").build()
    sdfg.validate()
    pv = np.asfortranarray(np.array([1.0, 2.0, 3.0]))
    y = np.zeros(1)
    # The incoming pointer association is p(1:3); conditional rebinding cannot make its caller bound known statically.
    sdfg(p=pv, c=np.bool_(c), y=y, offset_p_d0=1)
    return float(y[0])


def test_conditional_rebind_taken_branch(tmp_path):
    """Rebind taken: reads see the rebind target."""
    assert _run(tmp_path, True) == 30.0


def test_conditional_rebind_untaken_branch(tmp_path):
    """Rebind not taken: reads still see the caller's association."""
    assert _run(tmp_path, False) == 3.0


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
