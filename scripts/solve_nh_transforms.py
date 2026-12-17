# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Transforms for ``build_icon_solve_nh_libs --transform scripts.solve_nh_transforms:<name>``."""

import dace


def timed(sdfg: dace.SDFG) -> None:
    """Time every solve_nh call: one Timer event per call, in the report DaCe writes under the build folder's
    ``perf/`` when ICON finalizes the binding after its time loop."""
    sdfg.instrument = dace.InstrumentationType.Timer
