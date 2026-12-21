# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``--transform MODULE:FUNCTION`` of the solve_nh library build resolves the function or says what is wrong."""

import json

import dace
import pytest

from scripts.build_icon_solve_nh_libs import load_transform
from scripts.solve_nh_transforms import timed


def test_transform_resolves_module_function() -> None:
    assert load_transform("json:dumps") is json.dumps
    assert load_transform("scripts.solve_nh_transforms:timed") is timed


@pytest.mark.parametrize("spec", ["json", "json:", ":dumps", "json:no_such_function"])
def test_transform_rejects_bad_spec(spec: str) -> None:
    with pytest.raises(ValueError, match="--transform"):
        load_transform(spec)


def test_timed_enables_one_timer_event_per_call() -> None:
    """``timed`` turns on SDFG-level Timer instrumentation: one Timer event per __program_solve_nh call."""
    sdfg = dace.SDFG("solve_nh")
    sdfg.add_state("compute")
    assert sdfg.instrument is dace.InstrumentationType.No_Instrumentation
    timed(sdfg)
    assert sdfg.instrument is dace.InstrumentationType.Timer
    body = sdfg.generate_code()[0].clean_code.split("__program_solve_nh_internal")[1].split("__program_solve_nh(")[0]
    assert body.count("auto __dace_tbegin_0") == 1
    assert body.count('__state->report.add_completion("SDFG solve_nh", "Timer"') == 1
