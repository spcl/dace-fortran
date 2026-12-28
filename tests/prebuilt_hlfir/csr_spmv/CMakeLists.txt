# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
# CSR sparse matrix-vector multiplication -- second mock project
# for the prebuilt-HLFIR pipeline test.  Deliberately tiny + no
# external deps (no MPI, no netCDF) so the helper's general path
# is exercised on a structurally-different project than the
# jacobi sibling.

cmake_minimum_required(VERSION 3.18)
project(prebuilt_hlfir_csr_spmv Fortran)

add_executable(csr_demo
    mod_csr.f90
    main.f90)
