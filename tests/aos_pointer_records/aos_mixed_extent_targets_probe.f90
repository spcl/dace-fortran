! Copyright 2026 ETH Zurich and the dace-fortran authors.
! SPDX-License-Identifier: GPL-3.0-or-later
!
! Rebind targets of different extents, the shape of ICON's
! ``exchange_data_mult_mixprec``: ``recv_dp(1)%p => w`` (nlev+1 levels) and
! ``recv_dp(2)%p => z_dwdz_dd`` (``kstart:nlev``), then a runtime field loop
! that sizes each field with ``SIZE(recv_dp(n)%p, 2)``.
MODULE m
  IMPLICIT NONE
  TYPE t_ptr_3d
    REAL(8), POINTER :: p(:,:,:)
  END TYPE
CONTAINS
  SUBROUTINE xchg(a, b, nf, sizes)
    REAL(8), TARGET, INTENT(INOUT) :: a(:,:,:), b(:,:,:)
    INTEGER, INTENT(IN) :: nf
    INTEGER, INTENT(OUT) :: sizes(:)
    TYPE(t_ptr_3d) :: f(2)
    INTEGER :: n, i, k, j
    f(1)%p => a
    f(2)%p => b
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

  SUBROUTINE run(w, z, nf, sizes)
    REAL(8), INTENT(INOUT) :: w(4, 6, 3), z(4, 3:5, 3)
    INTEGER, INTENT(IN) :: nf
    INTEGER, INTENT(OUT) :: sizes(2)
    CALL xchg(w, z, nf, sizes)
  END SUBROUTINE run
END MODULE m
