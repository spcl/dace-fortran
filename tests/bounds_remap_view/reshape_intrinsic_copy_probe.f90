! Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
! SPDX-License-Identifier: GPL-3.0-or-later
SUBROUTINE run(rhoc, prhoc, n, m, k)
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: n, m, k
  COMPLEX(8), INTENT(IN) :: rhoc(n, m)
  COMPLEX(8), INTENT(OUT) :: prhoc(n*k)
  prhoc = RESHAPE(rhoc(:, 1:k), [n*k])
END SUBROUTINE
