! Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
! SPDX-License-Identifier: GPL-3.0-or-later
SUBROUTINE run(rhoc, prhoc, n, m)
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: n, m
  COMPLEX(8), TARGET, INTENT(INOUT) :: rhoc(n, m)
  COMPLEX(8), POINTER :: prhoc(:, :)
  prhoc => rhoc
  prhoc(1, 1) = (1.0d0, 0.0d0)
END SUBROUTINE
