# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The solve_nh ICON driver must run ICON with the thread count it was asked for."""

import sys
import types
from pathlib import Path

import pytest

_SCRIPT = """with_openmp=yes
export OMP_NUM_THREADS=2
export ICON_THREADS=2
export MODEL="${basedir}/bin/icon"
"""


@pytest.fixture
def e2e(monkeypatch):
    """The driver, which imports netCDF4 for the comparison alone."""
    monkeypatch.setitem(sys.modules, "netCDF4", types.ModuleType("netCDF4"))
    from scripts import run_icon_solve_nh_atmosphere_e2e

    return run_icon_solve_nh_atmosphere_e2e


# Reproducer (never remove): the script's own count replaced OMP_NUM_THREADS, so every run had 2 threads
def test_the_run_script_gets_the_model_and_the_thread_count(e2e):
    script = e2e._point_run_script_at(_SCRIPT, Path("/b/icon.dace"), "8").splitlines()
    assert script[1:] == ["export OMP_NUM_THREADS=8", "export ICON_THREADS=8", 'export MODEL="/b/icon.dace"']
    with pytest.raises(RuntimeError, match="OMP_NUM_THREADS"):
        e2e._point_run_script_at('export MODEL="${basedir}/bin/icon"', Path("/b/icon.dace"), "8")


def test_another_thread_count_in_the_log_is_an_error(tmp_path: Path, e2e):
    log = tmp_path / "icon.log"
    log.write_text(" mo_mpi::start_mpi global_no_of_threads is 2\n")
    e2e._check_thread_count(log, "2")
    with pytest.raises(RuntimeError, match="asked for 8"):
        e2e._check_thread_count(log, "8")
