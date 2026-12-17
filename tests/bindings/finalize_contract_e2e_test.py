# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Runtime contract of the generated binding's one-shot finalize.

Every generated binding shares one save-scoped handle: the first ``<entry>_dace`` allocates it, the first
``<entry>_dace_finalize`` calls ``__dace_exit_<entry>`` and nulls it, all later finalizes are no-ops.  A
``bind(c)`` shim callback finalizes after its own ``<entry>_dace`` call, so call sites can interleave.
"""

import ctypes
import json
import time
from pathlib import Path

import dace
import numpy as np
import pytest

from dace_fortran.bindings import FlattenPlan, emit_bind_c_shim, emit_bindings
from tests._util import build_sdfg, gfortran_compile_so
from tests.bindings.simple_and_flatten_bindings_e2e_test import _SIMPLE_IFACE, _SIMPLE_SRC

# Explicit call site (no finalize), an explicit finalize call site, and the emitted bind(c) shim's
# callback (which finalizes per call) all drive the very same binding module.
_DRIVER = """
subroutine contract_call(n, x, y) bind(c, name='contract_call')
  use iso_c_binding
  use saxpy2_dace_bindings, only: saxpy2_dace
  implicit none
  integer(c_int), value :: n
  real(c_double), intent(in) :: x(n)
  real(c_double), intent(inout) :: y(n)
  call saxpy2_dace(n, x, y)
end subroutine contract_call

subroutine contract_finalize() bind(c, name='contract_finalize')
  use saxpy2_dace_bindings, only: saxpy2_dace_finalize
  implicit none
  call saxpy2_dace_finalize()
end subroutine contract_finalize
"""


def _build_contract_lib(tmp_path: Path):
    """Compile the generated binding, its emitted shim and the two explicit call sites; return (lib, perf dir)."""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    builder = build_sdfg(_SIMPLE_SRC, sdfg_dir, name="saxpy2", entry="saxpy2")
    plan = FlattenPlan.from_dict(builder.module.get_flatten_plan())
    sdfg = builder.build()
    sdfg.name = "saxpy2"  # match __dace_{init,exit}_saxpy2 in the generated binding
    sdfg.build_folder = str(tmp_path / "dacecache")
    sdfg.instrument = dace.InstrumentationType.Timer
    # One report spanning the handle's lifetime: __dace_exit writes it, so a report IS the exit evidence.
    with dace.config.set_temporary("instrumentation", "report_each_invocation", value=False):
        compiled = sdfg.compile()
    sdfg_so = Path(compiled._lib._library_filename)

    bindings = tmp_path / "saxpy2_bindings.f90"
    emit_bindings(sdfg._frozen_signature, _SIMPLE_IFACE, plan, str(bindings))
    shim = emit_bind_c_shim(_SIMPLE_IFACE, str(tmp_path / "saxpy2_c.f90"))
    driver = tmp_path / "contract_driver.f90"
    driver.write_text(_DRIVER)
    build_dir = tmp_path / "driver_build"
    build_dir.mkdir(parents=True, exist_ok=True)
    out_so = build_dir / "contract.so"
    gfortran_compile_so(out_so, bindings, shim, driver, mod_dir=build_dir, link_so=sdfg_so)
    return ctypes.CDLL(str(out_so)), tmp_path / "dacecache" / "perf"


@pytest.fixture(scope="module")
def contract(tmp_path_factory):
    """One library for the whole module: the binding's handle is save-scoped inside its own .so, so a
    second load of the same SONAME in one process would reuse the first library instead."""
    tmp_path = tmp_path_factory.mktemp("finalize_contract")
    lib, perf = _build_contract_lib(tmp_path)
    lib.contract_call.restype = None
    lib.contract_call.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.contract_finalize.restype = None
    lib.contract_finalize.argtypes = []
    lib.saxpy2_c.restype = None
    lib.saxpy2_c.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    return lib, perf


def _start(contract):
    """Start each test with no live handle and no reports from the previous test."""
    lib, perf = contract
    lib.contract_finalize()
    for report in _reports(perf):
        report.unlink()
    return lib, perf


def _args(n: int = 8):
    x = np.asfortranarray(np.arange(1, n + 1, dtype=np.float64))
    return x, np.ones(n, dtype=np.float64)


def _reports(perf: Path) -> list[Path]:
    return sorted(perf.glob("*.json")) if perf.is_dir() else []


def _timer_events(report: Path) -> list[dict]:
    events = json.loads(report.read_text())["traceEvents"]
    return [e for e in events if e["cat"] == "Timer" and e["name"] == "SDFG saxpy2"]


def _next_lifetime():
    """DaCe names reports by wall-clock milliseconds; separate two exiting lifetimes so their filenames differ."""
    time.sleep(0.005)


def test_first_finalize_releases_the_handle_and_second_is_a_noop(contract):
    """N calls share one state: one finalize exits it (one report, N Timer events), a second cannot
    double-free or write another report, and a later call starts a fresh, usable state."""
    lib, perf = _start(contract)
    x, y = _args()

    for _ in range(3):
        lib.contract_call(len(x), x.ctypes.data, y.ctypes.data)
    np.testing.assert_allclose(y, 1.0 + 3 * (2.0 * x), rtol=0, atol=0)
    assert not _reports(perf), "no __dace_exit before the first finalize"

    _next_lifetime()
    lib.contract_finalize()
    reports = _reports(perf)
    assert len(reports) == 1, f"one finalize must exit the state exactly once: {reports}"
    assert len(_timer_events(reports[0])) == 3, "one Timer event per __program_saxpy2 call in the one report"

    lib.contract_finalize()
    assert _reports(perf) == reports, "second finalize re-exited the handle"

    lib.contract_call(len(x), x.ctypes.data, y.ctypes.data)
    np.testing.assert_allclose(y, 1.0 + 4 * (2.0 * x), rtol=0, atol=0)
    _next_lifetime()
    lib.contract_finalize()
    assert len(_reports(perf)) == 2, "a call after finalize must allocate a fresh state"
    assert len(_timer_events(_reports(perf)[1])) == 1


def test_shim_callback_after_finalize_does_not_resurrect_or_corrupt_state(contract):
    """Mixed call sites: finalize before any call is a no-op, the emitted shim's callback starts and
    finalizes its own state, an explicit finalize afterwards finds no live handle, and interleaving a
    shim callback with a live explicit state still leaves every call numerically correct."""
    lib, perf = _start(contract)
    x, y = _args()
    n = len(x)

    lib.contract_finalize()
    assert not _reports(perf), "finalizing a never-allocated handle must not call __dace_exit"

    _next_lifetime()
    lib.saxpy2_c(n, x.ctypes.data, y.ctypes.data)
    np.testing.assert_allclose(y, 1.0 + 2.0 * x, rtol=0, atol=0)
    reports = _reports(perf)
    assert len(reports) == 1, "shim callback must finalize the state it created"
    assert len(_timer_events(reports[0])) == 1

    lib.contract_finalize()
    assert _reports(perf) == reports, "shim callback left a live handle behind"

    _next_lifetime()
    lib.contract_call(n, x.ctypes.data, y.ctypes.data)
    lib.saxpy2_c(n, x.ctypes.data, y.ctypes.data)
    lib.contract_call(n, x.ctypes.data, y.ctypes.data)
    np.testing.assert_allclose(y, 1.0 + 2.0 * x + 3 * (2.0 * x), rtol=0, atol=0)
    _next_lifetime()
    lib.contract_finalize()
    assert len(_reports(perf)) == 3, "one exit report per completed handle lifetime"
    assert len(_timer_events(_reports(perf)[2])) == 1
