! Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
! SPDX-License-Identifier: GPL-3.0-or-later
! MPI_Alltoall frontend-recognition probe.
!
! Standard 8-arg MPI Fortran ABI; the bridge maps this to
! :class:`dace.libraries.comm.nodes.alltoall.Alltoall`.
!
! Uses ``external``-declared MPI symbols + ``parameter`` constants so
! the file lowers viflang without ``mpi.mod`` -- same
! convention as ``mpi_sendrecv_test.py`` (the bridge sees an opaque
! ``fir.call @_QPmpi_alltoall`` either way).
MODULE run_alltoall_mod
  IMPLICIT NONE
CONTAINS
SUBROUTINE run_alltoall(n, sendbuf, recvbuf)
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: n
  REAL(8), INTENT(IN)  :: sendbuf(n)
  REAL(8), INTENT(OUT) :: recvbuf(n)
  INTEGER :: ierr, sendcount, recvcount
  INTEGER, PARAMETER :: MPI_COMM_WORLD = 0
  INTEGER, PARAMETER :: MPI_DOUBLE_PRECISION = 17
  EXTERNAL :: MPI_Alltoall
  sendcount = n
  recvcount = n
  CALL MPI_Alltoall(sendbuf, sendcount, MPI_DOUBLE_PRECISION, &
                    recvbuf, recvcount, MPI_DOUBLE_PRECISION, &
                    MPI_COMM_WORLD, ierr)
END SUBROUTINE run_alltoall
END MODULE run_alltoall_mod
