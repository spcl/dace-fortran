! Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
! SPDX-License-Identifier: GPL-3.0-or-later
! SPREAD 1-D source -> 2-D destination, inserting a new axis at DIM=1.
MODULE spread_1d_to_2d_mod
  IMPLICIT NONE
CONTAINS
  SUBROUTINE spread_1d_to_2d(n, v, out)
    IMPLICIT NONE
    INTEGER, INTENT(IN) :: n
    REAL(8), INTENT(IN) :: v(n)
    REAL(8), INTENT(OUT) :: out(3, n)
    out = SPREAD(v, DIM=1, NCOPIES=3)
  END SUBROUTINE spread_1d_to_2d
END MODULE spread_1d_to_2d_mod
