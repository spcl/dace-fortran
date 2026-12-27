# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The solve_nh ICON comparison must notice every difference between the output of the two runs."""

import contextlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

_STOCK = {"a_2d.nc": {"t_2m": [1.0, np.nan]}, "atm.mfr/patch1_0.nc": {"vn": [1.0, 2.0], "cells": [1, 2]}}


def _compare(tmp_path: Path, monkeypatch, dace: dict, stock: dict = _STOCK) -> tuple[set, set, int]:
    """What the comparison returns for the runs ``stock`` and ``dace``, netCDF files held in memory."""
    data: dict = {}
    fake = types.ModuleType("netCDF4")
    fake.Dataset = lambda path, mode="r": contextlib.nullcontext(types.SimpleNamespace(variables=data[str(path)]))
    monkeypatch.setitem(sys.modules, "netCDF4", fake)
    from scripts import run_icon_solve_nh_atmosphere_e2e as e2e

    monkeypatch.setattr(e2e, "netCDF4", fake)
    for run, files in (("stock", stock), ("dace", dace)):
        (tmp_path / run).mkdir()
        for name, variables in files.items():
            (tmp_path / run / name).parent.mkdir(exist_ok=True)
            (tmp_path / run / name).touch()
            data[str(tmp_path / run / name)] = {var: np.array(values) for var, values in variables.items()}
    return e2e._compare_output_files(tmp_path / "stock", tmp_path / "dace")


def test_equal_runs_have_no_mismatch(tmp_path: Path, monkeypatch):
    assert _compare(tmp_path, monkeypatch, _STOCK)[2] == 0


# Reproducer (never remove): a DaCe run that wrote no dycore file passed the ICON comparison
@pytest.mark.parametrize(
    "dace",
    [
        {"a_2d.nc": _STOCK["a_2d.nc"]},
        _STOCK | {"a_2d.nc": {}},
        _STOCK | {"atm.mfr/patch1_0.nc": {"vn": [1.0, 2.5], "cells": [1, 2]}},
    ],
    ids=["file_missing", "variable_missing", "restart_value_differs"],
)
def test_difference_between_the_runs_is_a_mismatch(tmp_path: Path, monkeypatch, dace: dict):
    assert _compare(tmp_path, monkeypatch, dace)[2] == 1


def test_fields_without_information_are_reported(tmp_path: Path, monkeypatch):
    run = {"a.nc": {"flat": [0.0, 0.0], "missing": [np.nan, np.nan], "w_concorr_c": [0.0, 0.5]}}
    compared, constant, _ = _compare(tmp_path, monkeypatch, run, stock=run)
    assert (compared, constant) == ({"flat", "missing", "w_concorr_c"}, {"flat", "missing"})
