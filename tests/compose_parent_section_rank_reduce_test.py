# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Rank-reducing parent sections must compose, not bail: the ICON ``zq_ubc(:,:) = opt_q_ubc(:,:)`` guard.

Regression anchor for the ``composeParentSection`` hard-throw introduced by 1addda94::

    RuntimeError: section "zq_ubc = q_ubc": parent section slices a dim the inner section
    does not cover (the composed subset would out-rank the loop nest)

THE TRIGGER (as in ICON ``mo_advection_vflux.f90`` + ``mo_advection_stepping.f90``) needs
the full three-layer chain, and the class of shapes it exercises:

1. ``run`` calls ``vflux(q_ubc = q_ubc(:,:,:))`` -- a whole-array SECTION actual;
2. ``vflux`` forwards a rank-reducing section ``q_ubc(:,jt,:)`` (rank-3 -> rank-2, middle
   dim addressed at the single index ``jt``);
3. ``upwind`` assigns over the full dummy layout: ``zq_ubc(:,:) = opt_q_ubc(:,:)``.

Inlined into a single translation unit, the assignment's source chain composes through
TWO parent hops.  The first collapses ``jt`` and splices it at its source position
(``[t0, jt, t1]``); the second replays that composed view over the outer whole-array
section (``[T,T,T]``).  Rank-(N-M) inner sections over N-D parents with M single-index
collapses are LEGAL and must compose to the surviving dims' extents -- ``jt`` stays at
its own position.  Only genuinely-inconsistent ranges (a rank mismatch, or a parent
closure provably out of bounds) may still throw.

A two-layer reduction of this pattern builds fine: the second hop is what turns the
first hop's splice into a rank-count mismatch for the old barrier.  Keep all three layers.
"""

import numpy as np
import pytest

from tests._util import build_sdfg

_SRC = """
MODULE compose_rank_reduce_mod
CONTAINS
  SUBROUTINE upwind(opt_q_ubc, zq)
    REAL(8), INTENT(IN), OPTIONAL :: opt_q_ubc(:, :)
    REAL(8), INTENT(OUT) :: zq(:, :)
    IF (PRESENT(opt_q_ubc)) THEN
      zq(:, :) = opt_q_ubc(:, :)
    ELSE
      zq(:, :) = 0.0D0
    END IF
  END SUBROUTINE upwind

  SUBROUTINE vflux(q_ubc, zq, jt)
    REAL(8), INTENT(IN) :: q_ubc(:, :, :)
    REAL(8), INTENT(OUT) :: zq(:, :)
    INTEGER, INTENT(IN) :: jt
    CALL upwind(opt_q_ubc = q_ubc(:, jt, :), zq = zq)
  END SUBROUTINE vflux

  SUBROUTINE run(q_ubc, zq, jt)
    REAL(8), INTENT(IN) :: q_ubc(:, :, :)
    REAL(8), INTENT(OUT) :: zq(:, :)
    INTEGER, INTENT(IN) :: jt
    CALL vflux(q_ubc = q_ubc(:, :, :), zq = zq, jt = jt)
  END SUBROUTINE run
END MODULE compose_rank_reduce_mod
"""


def test_optional_rank_reducing_section_actual_composes(tmp_path):
    """A rank-2 actual ``q_ubc(:,jt,:)`` forwarded over a whole-array section must compose.

    Mirrors ICON's ``zq_ubc(:,:) = opt_q_ubc(:,:)`` with ``opt_q_ubc = q_ubc(:,jt,:)``, with
    ``run`` passing ``q_ubc(:,:,:)`` as in ``mo_advection_stepping``.  The surviving dims'
    extents address the source, and ``jt`` collapses to its own index in the parent's
    index space -- exactly the element the caller selects.
    """
    sdfg = build_sdfg(_SRC, tmp_path / "sdfg", name="run", entry="compose_rank_reduce_mod::run").build()
    q_ubc = np.asfortranarray(np.arange(72.0).reshape((4, 6, 3)))
    zq = np.zeros((4, 3), order="F")
    sdfg(q_ubc=q_ubc, zq=zq, jt=np.int32(5))
    np.testing.assert_array_equal(zq, q_ubc[:, 4, :])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
