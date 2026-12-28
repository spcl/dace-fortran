! Copyright 2026 ETH Zurich and the dace-fortran authors.
! SPDX-License-Identifier: GPL-3.0-or-later
!
! The call shapes of ICON's ``exchange_data_mult_mixprec`` in solve_nh: rebinds
! under a ``PRESENT`` chain of OPTIONAL dummies, one call with the third field
! absent (``w``, ``z_dwdz_dd``) and one with all three (``rho``, ``exner``, ``w``).
MODULE m
  IMPLICIT NONE
  TYPE t_ptr_3d
    REAL(8), POINTER :: p(:,:,:)
  END TYPE
CONTAINS
  SUBROUTINE xchg(nf, sizes, r1, r2, r3)
    INTEGER, INTENT(IN) :: nf
    INTEGER, INTENT(INOUT) :: sizes(:)
    REAL(8), TARGET, OPTIONAL, INTENT(INOUT) :: r1(:,:,:), r2(:,:,:), r3(:,:,:)
    TYPE(t_ptr_3d) :: f(nf)
    INTEGER :: n, i, k, j
    IF (PRESENT(r1)) THEN
      f(1)%p => r1
      IF (PRESENT(r2)) THEN
        f(2)%p => r2
        IF (PRESENT(r3)) f(3)%p => r3
      END IF
    END IF
    DO n = 1, nf
      sizes(n) = SIZE(f(n)%p, 2)
      DO j = 1, SIZE(f(n)%p, 3)
        DO k = 1, SIZE(f(n)%p, 2)
          DO i = 1, SIZE(f(n)%p, 1)
            f(n)%p(i, k, j) = f(n)%p(i, k, j) + REAL(1000 * n + k, 8)
          END DO
        END DO
      END DO
    END DO
  END SUBROUTINE xchg

  SUBROUTINE run(w, z, rho, ex, sizes2, sizes3)
    REAL(8), INTENT(INOUT) :: w(4, 6, 3), z(4, 3:5, 3), rho(4, 5, 3), ex(4, 5, 3)
    INTEGER, INTENT(INOUT) :: sizes2(2), sizes3(3)
    CALL xchg(2, sizes2, r1=w, r2=z)
    CALL xchg(3, sizes3, r1=rho, r2=ex, r3=w)
  END SUBROUTINE run
END MODULE m
