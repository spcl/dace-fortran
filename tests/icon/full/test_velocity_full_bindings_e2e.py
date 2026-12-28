# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""f90-binding e2e for the full ICON velocity_tendencies kernel.

Derived-type counterpart of icon_loopnest_bindings_e2e_test /
cloudsc_flux_bindings_e2e_test: drives the real velocity_tendencies, whose
interface is five ICON derived types (t_nh_prog/t_patch/t_int_state/
t_nh_metrics/t_nh_diag) plus three rank-3 arrays and scalars.
OriginalInterface is hand-authored (bridge has no get_fortran_interface);
the emitter consumes it + the bridge's FlattenPlan to generate a struct-typed
velocity_tendencies_dace wrapper that c_f_pointer-aliases every flattened
struct member to a flat SDFG companion.

Reference: proven flat caller run_velocity_flat_c in velocity_full_caller.f90
(calls the un-transformed kernel directly). SDFG side: a sibling shim from
the same caller, targeting velocity_tendencies_dace instead. Both driven from
one flat ctypes buffer set for an apples-to-apples comparison.

Binding is gfortran-compiled, linked against the compiled SDFG .so, and
executed; outputs compared against the gfortran reference.
"""

import ctypes
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from dace_fortran.bindings import (
    FlattenPlan,
    OriginalArg,
    OriginalInterface,
    build_fortran_library,
    emit_bindings,
)
from dace_fortran.bindings.frozen_signature import ModuleOrigin
from tests._util import build_sdfg
from tests.icon.full._harness import _INIT_ARRAY_ORDER, _OUTPUT_NAMES, _allocate

#: Single source for the Fortran compiler that builds BOTH the reference .so and the .so that
#: links the SDFG.  ICON and the binding it dispatches into must be the same compiler, so the
#: timing harness sets this once and nothing below may hard-code a compiler name.
_FC = os.environ.get("VELO_FC", "gfortran")


_HERE = Path(__file__).resolve().parent
_DRIVER_PATH = _HERE / "velocity_full.f90"
_CALLER_PATH = _HERE / "velocity_full_caller.f90"
_ENTRY = "mo_velocity_advection::velocity_tendencies"

#: The (istep, lvn_only) configuration ICON's ``solve_nh`` would be at for this call.
#: Defaults reproduce the historical hard-coded pair, so CI behaviour is unchanged; the
#: ``VELO_TIMER`` timing harness (samples/velocity_tendencies/run_icon_velo_timing.sh)
#: sweeps all four.
_ISTEP = int(os.environ.get("VELO_ISTEP", "1"))
_LVN = int(os.environ.get("VELO_LVN", "0"))
#: Extra timing-only invocations after the correctness compare (0 = CI behaviour, no replay).
_REPS = int(os.environ.get("VELO_REPS", "0"))


# caller flat-array dummy order matches velocity_full_caller.f90 (see _harness.py::_INIT_ARRAY_ORDER)
def _scalar(name, ftype, intent, stype=None):
    return OriginalArg(name=name, fortran_type=ftype, rank=0, shape=(), intent=intent, struct_type=stype)


def _arr3(name, intent):
    return OriginalArg(
        name=name, fortran_type="real(8)", rank=3, shape=(":", ":", ":"), intent=intent, struct_type=None
    )


_IFACE = OriginalInterface(
    entry="velocity_tendencies",
    args=(
        _scalar("p_prog", "type(t_nh_prog)", "inout", "t_nh_prog"),
        _scalar("p_patch", "type(t_patch)", "in", "t_patch"),
        _scalar("p_int", "type(t_int_state)", "in", "t_int_state"),
        _scalar("p_metrics", "type(t_nh_metrics)", "inout", "t_nh_metrics"),
        _scalar("p_diag", "type(t_nh_diag)", "inout", "t_nh_diag"),
        _arr3("z_w_concorr_me", "inout"),
        _arr3("z_kin_hor_e", "inout"),
        _arr3("z_vt_ie", "inout"),
        _scalar("ntnd", "integer", "in"),
        _scalar("istep", "integer", "in"),
        _scalar("lvn_only", "logical", "in"),
        _scalar("dtime", "real(8)", "in"),
        _scalar("dt_linintp_ubc", "real(8)", "in"),
        _scalar("ldeepatmo", "logical", "in"),
    ),
    struct_types={},
    used_modules={
        "mo_model_domain": ("t_patch",),
        "mo_intp_data_strc": ("t_int_state",),
        "mo_nonhydro_types": ("t_nh_prog", "t_nh_metrics", "t_nh_diag"),
    },
    # free symbols the kernel reads from Fortran module data (no dummy to
    # query); emitter use-imports each under a __mod alias and assigns it.
    module_symbol_sources={
        "nproma": ModuleOrigin("mo_parallel_config", "nproma"),
        "timers_level": ModuleOrigin("mo_run_config", "timers_level"),
        "nrdmax": ModuleOrigin("mo_vertical_grid", "nrdmax"),
        "nflatlev": ModuleOrigin("mo_init_vgrid", "nflatlev"),
        "i_am_accel_node": ModuleOrigin("mo_mpi", "i_am_accel_node"),
        "lextra_diffu": ModuleOrigin("mo_nonhydrostatic_config", "lextra_diffu"),
        "lvert_nest": ModuleOrigin("mo_run_config", "lvert_nest"),
        "timer_intp": ModuleOrigin("mo_timer", "timer_intp"),
        "timer_solve_nh_veltend": ModuleOrigin("mo_timer", "timer_solve_nh_veltend"),
    },
)


def _make_sdfg_driver(caller_src: str) -> str:
    """Derive the SDFG-side shim from the flat caller: rename
    run_velocity_flat_c -> run_velocity_flat_sdfg, pull in the generated
    binding module, retarget the call to velocity_tendencies_dace (+finalize)."""
    m = re.search(r"(?is)(SUBROUTINE\s+run_velocity_flat_c\b.*?END\s+SUBROUTINE\s+run_velocity_flat_c)", caller_src)
    if not m:
        raise RuntimeError("run_velocity_flat_c not found in caller source")
    shim = m.group(1)
    shim = shim.replace("run_velocity_flat_c", "run_velocity_flat_sdfg")
    shim = shim.replace(
        "USE mo_velocity_advection,  ONLY: velocity_tendencies",
        "USE velocity_tendencies_dace_bindings, ONLY: velocity_tendencies_dace, velocity_tendencies_dace_finalize",
    )
    # retarget the kernel call (reference call spans continuation lines; swap just the callee name)
    shim = shim.replace("CALL velocity_tendencies(p_prog, p_patch", "CALL velocity_tendencies_dace(p_prog, p_patch")
    # finalize the ref-counted SDFG handle before returning
    return re.sub(
        r"(?i)\bEND\s+SUBROUTINE\s+run_velocity_flat_sdfg",
        "  CALL velocity_tendencies_dace_finalize()\nEND SUBROUTINE run_velocity_flat_sdfg",
        shim,
    )


def _gfortran(out_so: Path, *sources, mod_dir: Path, link_so: Path | None = None):
    cmd = [
        _FC,
        "-shared",
        "-fPIC",
        "-O0",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-ffree-line-length-none",
        f"-J{mod_dir}",
    ]
    cmd += [str(s) for s in sources]
    cmd += ["-o", str(out_so)]
    if link_so is not None:
        cmd += [f"-L{link_so.parent}", f"-Wl,-rpath,{link_so.parent}", f"-l:{link_so.name}"]
    subprocess.check_call(cmd, cwd=mod_dir)


def _run(lib, fn, dims, bufs, z_arrays):
    f = getattr(lib, fn)
    f.restype = None
    f.argtypes = (
        [ctypes.c_int] * 6  # dims
        + [ctypes.c_int, ctypes.c_int]  # ntnd, istep
        + [ctypes.c_int8, ctypes.c_int8]  # lvn_only, ldeepatmo
        + [ctypes.c_double, ctypes.c_double]  # dtime, dt_linintp_ubc
        + [ctypes.c_void_p, ctypes.c_void_p]  # nrdmax_in, nflatlev_in
        + [ctypes.c_int8, ctypes.c_int8, ctypes.c_int]  # lvert_nest, lextra_diffu, timers_level
        + [ctypes.c_void_p] * (len(_INIT_ARRAY_ORDER) + 3)
    )
    nproma, nlev, nlevp1, nblks_c, nblks_e, nblks_v = dims
    nrdmax_in = np.full(10, nlev, dtype=np.int32, order="F")
    nflatlev_in = np.ones(10, dtype=np.int32, order="F")
    f(
        nproma,
        nlev,
        nlevp1,
        nblks_c,
        nblks_e,
        nblks_v,
        1,
        _ISTEP,
        _LVN,
        0,
        60.0,
        0.0,
        nrdmax_in.ctypes.data,
        nflatlev_in.ctypes.data,
        0,
        0,
        0,
        *[bufs[k].ctypes.data for k in _INIT_ARRAY_ORDER],
        *[z.ctypes.data for z in z_arrays],
    )


@pytest.mark.parametrize("build_path", ["inline", "build_fortran_library"])
def test_velocity_full_f90_bindings_e2e(tmp_path: Path, build_path: str):
    """Hand-authored OriginalInterface + bridge FlattenPlan must yield a
    velocity_tendencies_dace binding that, linked against the compiled SDFG,
    reproduces the gfortran reference of the un-transformed kernel.

    Verified two ways: explicit inline (compile -> emit_bindings -> gfortran-
    link) and build_fortran_library (same, + frozen-signature drift gate)."""
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    builder = build_sdfg(_DRIVER_PATH.read_text(), sdfg_dir, name="velocity_tendencies", entry=_ENTRY)
    plan = FlattenPlan.from_dict(builder.module.get_flatten_plan())
    sdfg = builder.build()
    sdfg.validate()
    sdfg.name = "velocity_tendencies"
    # per-parametrisation build dir: both variants compile an SDFG of the same
    # name; without this they'd collide in shared .dacecache under xdist.
    sdfg.build_folder = str(tmp_path / "dacecache")

    sdfg_build = tmp_path / "sdfg_build"
    sdfg_build.mkdir(parents=True, exist_ok=True)
    shim_path = sdfg_build / "velocity_sdfg_shim.f90"
    shim_path.write_text(_make_sdfg_driver(_CALLER_PATH.read_text()))

    if build_path == "build_fortran_library":
        lib = build_fortran_library(
            sdfg,
            _IFACE,
            plan,
            str(sdfg_build),
            name="velocity_sdfg",
            prelude_sources=[_DRIVER_PATH, _CALLER_PATH],
            extra_sources=[shim_path],
        )
        sdfg_lib = lib.load()
    else:
        compiled = sdfg.compile()
        so_path = Path(compiled._lib._library_filename)
        bindings_path = tmp_path / "velocity_tendencies_bindings.f90"
        emit_bindings(sdfg._frozen_signature, _IFACE, plan, str(bindings_path))
        # SDFG .so: driver + caller (init only) + generated binding + SDFG shim, linked against the compiled SDFG.
        sdfg_so = sdfg_build / "libvelocity_sdfg.so"
        _gfortran(sdfg_so, _DRIVER_PATH, _CALLER_PATH, bindings_path, shim_path, mod_dir=sdfg_build, link_so=so_path)
        sdfg_lib = ctypes.CDLL(str(sdfg_so))

    # Reference .so: driver + the proven flat caller (un-transformed).
    ref_build = tmp_path / "ref_build"
    ref_build.mkdir(parents=True, exist_ok=True)
    ref_so = ref_build / "libvelocity_ref.so"
    _gfortran(ref_so, _DRIVER_PATH, _CALLER_PATH, mod_dir=ref_build)
    ref_lib = ctypes.CDLL(str(ref_so))

    nproma, nlev, nblks_c, nblks_e, nblks_v = 8, 6, 4, 4, 4
    nlevp1 = nlev + 1
    dims = (nproma, nlev, nlevp1, nblks_c, nblks_e, nblks_v)

    bufs_ref = _allocate(*dims)
    init = ref_lib.init_inputs_random_c
    init.restype = None
    init.argtypes = [ctypes.c_int] * 7 + [ctypes.c_void_p] * len(_INIT_ARRAY_ORDER)
    init(42, nproma, nlev, nlevp1, nblks_c, nblks_e, nblks_v, *[bufs_ref[k].ctypes.data for k in _INIT_ARRAY_ORDER])
    bufs_sdfg = {k: v.copy(order="F") for k, v in bufs_ref.items()}
    pristine = {k: v.copy(order="F") for k, v in bufs_ref.items()} if _REPS else {}

    zshape = ((nproma, nlev, nblks_e), (nproma, nlev, nblks_e), (nproma, nlevp1, nblks_e))
    z_ref = [np.zeros(s, dtype=np.float64, order="F") for s in zshape]
    z_sdfg = [np.zeros(s, dtype=np.float64, order="F") for s in zshape]

    # pristine snapshots to prove the kernel mutated outputs (guards against a vacuous "both untouched" pass)
    pre = {nm: bufs_ref[nm].copy() for nm in _OUTPUT_NAMES if nm in bufs_ref}

    _run(ref_lib, "run_velocity_flat_c", dims, bufs_ref, z_ref)
    _run(sdfg_lib, "run_velocity_flat_sdfg", dims, bufs_sdfg, z_sdfg)

    extras = dict(zip(("z_w_concorr_me", "z_kin_hor_e", "z_vt_ie"), zip(z_sdfg, z_ref, strict=False), strict=False))
    mismatches = []
    mutated = False
    for nm in _OUTPUT_NAMES:
        sd, rf = extras[nm] if nm in extras else (bufs_sdfg[nm], bufs_ref[nm])
        if nm in pre and not np.array_equal(rf, pre[nm], equal_nan=True):
            mutated = True
        if not np.allclose(sd, rf, rtol=1e-10, atol=1e-10, equal_nan=True):
            d = np.abs(sd - rf)
            mismatches.append(f"{nm}: max_abs_diff={d.max():.3e} (n_diff={np.count_nonzero(d > 1e-10)})")
    # reference must have done real work, and SDFG side must agree to 1e-10 on all 12 outputs
    assert mutated, "reference left every output untouched -- kernel did not run"
    assert not mismatches, "\n".join(mismatches)

    # Timing-only replay, always AFTER the correctness verdict and always from the pristine
    # inputs, so the VELO_TIMER medians never feed a mutated state back into the kernel and
    # the differential above is byte-identical to the un-instrumented run.
    for _ in range(_REPS):
        for lib_, sym in ((ref_lib, "run_velocity_flat_c"), (sdfg_lib, "run_velocity_flat_sdfg")):
            replay = {k: v.copy(order="F") for k, v in pristine.items()}
            z_replay = [np.zeros(s, dtype=np.float64, order="F") for s in zshape]
            _run(lib_, sym, dims, replay, z_replay)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
