# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Transforms for ``build_icon_solve_nh_libs --transform scripts.solve_nh_transforms:<name>``."""

import dace

from dace_fortran.pipelines import optimize


def timed(sdfg: dace.SDFG) -> None:
    """Time every solve_nh call: one Timer event per call, in the report DaCe writes under the build folder's
    ``perf/`` when ICON finalizes the binding after its time loop."""
    sdfg.instrument = dace.InstrumentationType.Timer


def optimized(sdfg: dace.SDFG) -> None:
    """Parallelize solve_nh with ``dace_fortran.pipelines.optimize`` and time every call."""
    optimize(sdfg)
    timed(sdfg)


def canonical(sdfg: dace.SDFG) -> None:
    """Parallelize solve_nh with DaCe's own pipeline and time every call (measurement on this branch only)."""
    from dace.transformation.passes.canonicalize import canonicalize
    from dace.transformation.passes.finalize.finalize import finalize_for_target

    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu", validate=True)
    timed(sdfg)
