#!/bin/bash
# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
#
# The ICON atmosphere solve_nh end-to-end check (scripts/run_icon_solve_nh_atmosphere_e2e.py: stock ICON vs ICON with
# the DaCe solve_nh, EXCLAIM aquaplanet R02B04, dycore fields compared) inside the CI image (containers/ci-ubuntu.def),
# on one node at several MPI rank counts, one rank per core (OpenMPI binding through MCA variables, reported in the
# run logs). The first rank count builds ICON and the binding; later ones reuse both.
#
# Usage, from the repository root on a compute node:
#   scripts/icon_mpi_e2e_apptainer.sh <image.sif> <work-dir> [ranks ...]      (default ranks: 2 4 8)
set -euo pipefail

sif=$1
work=$2
shift 2
ranks=("${@:-2 4 8}")
read -r -a ranks <<< "${ranks[*]}"
jobs=${JOBS:-$(nproc)}
mkdir -p "$work"

# osc=ucx: ICON asks for MPI_THREAD_MULTIPLE; on its grid-reading window osc/rdma declines and pt2pt refuses that
# thread level, so MPI_Win_create aborts with MPI_ERR_WIN in stock and DaCe ICON alike (ault 933346, 933582).
apptainer exec --cleanenv --bind "$PWD" --bind "$work" \
  --env "OMPI_MCA_rmaps_base_mapping_policy=core,OMPI_MCA_hwloc_base_binding_policy=core,OMPI_MCA_osc=ucx" \
  --env "OMPI_MCA_hwloc_base_report_bindings=1,OMP_NUM_THREADS=1,MPICC=mpicc,UV_CACHE_DIR=$work/uv-cache" \
  "$sif" bash -euo pipefail -c '
    work=$1; jobs=$2; shift 2
    uv sync --frozen --no-default-groups --group testing --group mpi --group icon
    source .venv/bin/activate
    python -c "import dace_fortran; dace_fortran.SDFGBuilder"  # builds the HLFIR bridge when stale
    reuse=()
    for n in "$@"; do
      echo "===== ICON solve_nh e2e, $n ranks, $(date)"
      python -m scripts.run_icon_solve_nh_atmosphere_e2e --icon-src tests/icon/full/icon-model \
        --work-dir "$work" --nranks "$n" --jobs "$jobs" "${reuse[@]}"
      reuse=(--reuse-build --skip-dace-build)
    done
  ' bash "$work" "$jobs" "${ranks[@]}"
