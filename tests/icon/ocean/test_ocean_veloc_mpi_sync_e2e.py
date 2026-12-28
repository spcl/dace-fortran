# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""REAL ocean coriolis kernel + real-MPI vertex halo exchange, 2 ranks/pair.

Step up from ``tests/icon/full/test_ocean_mpi_sync_e2e.py`` (a hand-written dummy dycore):
here the DUT is the real extracted ICON-O kernel
``mo_scalar_product::nonlinear_coriolis_3d_fast_scalar`` (same single-TU the single-rank
``test_ocean_numerical_e2e.py`` drives bit-exact), reached through its auto-generated
struct-flattened ``bind(c)`` shim. Proves the multi-rank seam: a struct-heavy SDFG kernel
whose in-body halo sync is a ``keep_external`` library node issuing a real ``MPI_Sendrecv``
against the partner rank.

The kernel's real sync (``mo_sync::sync_patch_array_3d_dp``) takes a non-marshalable
``t_patch`` struct and carries no communicator, so the sync CALL is rewritten to the
patch-free, comm-carrying ``vort_v_halo_sync`` (``vort_sync_mpi.f90``), registered as a
``keep_external`` routed to a real-MPI ``.so``. ``comm`` threads through as a plain
``INTEGER`` (Fortran ``MPI_Fint``, from ``mpi4py.MPI.Comm.py2f()``).

DUT and REF share the same rewritten TU and ``.so``: DUT routes the sync through the SDFG
library node, REF calls ``vort_v_halo_sync`` directly. Both run the real exchange on
identical per-rank inputs, compared bit-exact per rank. A second check re-runs the DUT on
``COMM_SELF`` (the sync's ``size <= 1`` no-op path) and asserts ``vort_v`` changed -- proving
the real ``MPI_Sendrecv`` moved neighbour data in.

Runs under ``mpirun --oversubscribe`` at any even rank count (CI: ``-n 4``); COMM_WORLD splits
into adjacent 2-rank pairs. Skipped at odd/<2 rank count.
"""

import ctypes
import subprocess
from pathlib import Path

import dace
import numpy as np
import pytest

from dace_fortran.bindings import build_fortran_library
from dace_fortran.bindings.frozen_signature import get_frozen_signature
from dace_fortran.build import build_sdfg
from dace_fortran.external import Arg, ArgKind, Intent, clear_external_registry, keep_external
from tests._util import build_on_root
from tests.icon.ocean._ocean_e2e import (
    _invoke,
    _module_dim_seeds,
    _resolve_module_seeds,
    _retarget_shim,
    _size_derived_module_dims,
    synth_call_inputs,
)

pytestmark = pytest.mark.mpi

_HERE = Path(__file__).resolve().parent
_ENTRY = "mo_scalar_product::nonlinear_coriolis_3d_fast_scalar"
# FP-conservative flags across every build layer so the SDFG and gfortran round
# bit-for-bit -- same convention as the single-rank ocean e2e + the dummy 2-rank.
_O0_FFLAGS = ("-O0", "-fno-fast-math", "-ffp-contract=off", "-ffree-line-length-none")
_N = 8  # mesh size: every array extent is n (nblks_v = 8, so block 1 = owned, block 2 = halo)


def _rewrite_coriolis_tu(src: str) -> str:
    """Thread ``comm`` through the kernel and rewrite its ``t_patch``-taking sync CALL to the
    patch-free, comm-carrying ``vort_v_halo_sync``. Same three edits the single-rank harness
    would need to make the kernel halo-aware."""
    sig = (
        "SUBROUTINE nonlinear_coriolis_3d_fast_scalar(patch_3d, vn, p_vn_dual, "
        "vort_v, operators_coefficients, vort_flux, lacc)"
    )
    if src.count(sig) != 1:
        raise RuntimeError(f"coriolis signature anchor not unique (found {src.count(sig)})")
    src = src.replace(
        sig,
        "SUBROUTINE nonlinear_coriolis_3d_fast_scalar(patch_3d, vn, p_vn_dual, "
        "vort_v, operators_coefficients, vort_flux, comm, lacc)\n"
        "    USE mo_vort_sync, ONLY: vort_v_halo_sync",
    )
    decl = "    REAL(KIND = 8) :: vort_flux_old(nproma, n_zlev, patch_3d % p_patch_2d(1) % nblks_e)"
    if src.count(decl) != 1:
        raise RuntimeError("coriolis vort_flux_old decl anchor not unique")
    src = src.replace(decl, "    INTEGER, INTENT(IN) :: comm\n" + decl)
    synccall = "    CALL sync_patch_array_3d_dp_deconiface_38(3, patch_2d, vort_v, lacc = lzacc)"
    if src.count(synccall) != 1:
        raise RuntimeError("coriolis sync CALL anchor not unique")
    # explicit extents so the sync takes vort_v explicit-shape: an assumed-shape dummy would
    # make gfortran drop the halo writeback (see vort_sync_mpi.f90)
    return src.replace(
        synccall, "    CALL vort_v_halo_sync(3, nproma, n_zlev, patch_3d % p_patch_2d(1) % nblks_v, vort_v, comm)"
    )


def _build_artifacts(tmp_path: Path) -> dict:
    """Build (rank 0 only) the real-MPI sync ``.so``, the coriolis DUT (SDFG + struct-flat
    shim, sync as a ``keep_external`` lib node), and the gfortran REF (retargeted shim).
    Returns a picklable dict every rank needs to re-derive the ABI (:func:`build_on_root`
    broadcasts it)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    # 1. real-MPI sync library (shared by DUT lib node + REF direct call).
    sync_src = (_HERE / "vort_sync_mpi.f90").read_text()
    sync_f90 = tmp_path / "vort_sync_mpi.f90"
    sync_f90.write_text(sync_src)
    sync_so = tmp_path / "libvort_sync.so"
    subprocess.check_call(
        ["mpifort", "-shared", "-fPIC", *_O0_FFLAGS, f"-J{tmp_path}", str(sync_f90), "-o", str(sync_so)],
        cwd=str(tmp_path),
    )

    # 2. rewrite the coriolis TU (comm thread + halo-sync CALL).
    tu = _rewrite_coriolis_tu((_HERE / "coriolis_pv_single_tu.f90").read_text())
    rewritten_tu = tmp_path / "coriolis_comm_tu.f90"
    rewritten_tu.write_text(tu)

    # 3. DUT: keep_external the sync -> SDFG -> struct-flat bind(c) library.
    clear_external_registry()
    keep_external(
        "vort_v_halo_sync",
        c_name="vort_v_halo_sync_c",
        args=(
            Arg(kind=ArgKind.SCALAR, dtype="int32", intent=Intent.IN),  # typ
            Arg(kind=ArgKind.SCALAR, dtype="int32", intent=Intent.IN),  # n1 = nproma
            Arg(kind=ArgKind.SCALAR, dtype="int32", intent=Intent.IN),  # n2 = n_zlev
            Arg(kind=ArgKind.SCALAR, dtype="int32", intent=Intent.IN),  # n3 = nblks_v
            Arg(kind=ArgKind.ARRAY, dtype="float64", intent=Intent.INOUT),  # vort_v
            Arg(kind=ArgKind.SCALAR, dtype="int32", intent=Intent.IN),  # comm
        ),
        libraries=(str(sync_so),),
        dynamic_extents_abi=False,
    )
    cpu = dace.Config.get("compiler", "cpu", "args").replace("-ffast-math", "")
    if "-ffp-contract" not in cpu:
        cpu += " -ffp-contract=off"
    dace.Config.set("compiler", "cpu", "args", value=cpu)
    try:
        sdfg = build_sdfg(sync_src + "\n" + tu, entry=_ENTRY, name="coriolis_comm", out_dir=str(tmp_path / "sdfg"))
        dace_name = sdfg.name
        lib = build_fortran_library(
            sdfg, out_dir=str(tmp_path / "lib"), prelude_sources=[sync_f90, rewritten_tu], bind_c_shim=True
        )
    finally:
        clear_external_registry()  # AFTER compile has linked libvort_sync.so
    shim = Path(lib.bind_c_shim_f90).read_text()
    binding_files = list((tmp_path / "lib").glob("*bindings.f90"))
    binding_text = binding_files[0].read_text() if binding_files else ""

    # 4. REF: retarget the shim to the original kernel, seeding the grid-dim module globals n_zlev/nproma
    module_dims = _size_derived_module_dims(binding_text, get_frozen_signature(sdfg)) if binding_text else []
    ref_shim = tmp_path / f"{dace_name}_ref_c.f90"
    ref_shim.write_text(_retarget_shim(shim, dace_name, _ENTRY, module_dims, _N))
    ref_so = tmp_path / f"lib{dace_name}_ref.so"
    r = subprocess.run(
        [
            "gfortran",
            "-shared",
            "-fPIC",
            "-ffree-line-length-none",
            "-ffp-contract=off",
            "-fno-fast-math",
            "-o",
            str(ref_so),
            str(sync_f90),
            str(rewritten_tu),
            str(ref_shim),
            f"-L{sync_so.parent}",
            f"-Wl,-rpath,{sync_so.parent}",
            f"-l:{sync_so.name}",
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
    )
    if r.returncode != 0:
        raise RuntimeError(f"REF .so compile failed:\n{r.stderr[-3000:]}")

    return {
        "sync_so": str(sync_so),
        "dut_so": str(lib.so_path),
        "sdfg_so": str(lib.sdfg_so),
        "ref_so": str(ref_so),
        "dace_name": dace_name,
        "shim": shim,
        "binding_text": binding_text,
        "module_dims": module_dims,
    }


@pytest.mark.mpi
def test_coriolis_with_real_mpi_halo_2rank(tmp_path: Path):
    """2-rank real coriolis kernel + real-MPI ``vort_v`` halo: SDFG vs gfortran per-rank bit-exact, plus a pair-vs-COMM_SELF check that ``MPI_Sendrecv`` moved neighbour data in."""
    from mpi4py import MPI

    world = MPI.COMM_WORLD
    rank, size = world.Get_rank(), world.Get_size()
    assert size >= 2 and size % 2 == 0, "needs an even rank count >= 2 (mpirun --oversubscribe -n 2 / -n 4 ...)"
    pair = world.Split(color=rank // 2, key=rank)

    # Pin every rank to rank 0's tmp_path so the .so artefacts are shared.
    tmp_path = Path(world.bcast(str(tmp_path) if rank == 0 else None, root=0))
    art = build_on_root(world, lambda: _build_artifacts(tmp_path))
    world.Barrier()

    shim = art["shim"]
    binding_text = art["binding_text"]
    dace_name = art["dace_name"]
    seed_specs = _resolve_module_seeds(binding_text, {}) if binding_text else []
    seed_specs += _module_dim_seeds(art["module_dims"], _N)

    # RTLD_GLOBAL preload so the DUT lib node and REF direct call resolve to the SAME .so instance
    ctypes.CDLL(art["sync_so"], mode=ctypes.RTLD_GLOBAL)

    # distinct per-rank seeds so the exchange surfaces a real swap; comm is the live pair handle
    handle = pair.py2f()
    call_plan, inputs, ptr_args, ptr_local = synth_call_inputs(
        shim, n=_N, seed=42 + rank, scalar_overrides={"comm": handle}
    )
    # vort_v: (nproma, n_zlev, nblks_v); numpy block 0 = Fortran block 1 (owned), block 1 = block 2 (halo)
    vort_v_key = next(h for h, local in ptr_local.items() if local == "vort_v")

    dut_bufs = {k: v.copy() for k, v in inputs.items()}
    _invoke(art["dut_so"], call_plan, dut_bufs, f"{dace_name}_c", sdfg_so=art["sdfg_so"], module_seeds=seed_specs)
    ref_bufs = {k: v.copy() for k, v in inputs.items()}
    _invoke(art["ref_so"], call_plan, ref_bufs, f"{dace_name}_ref_c", module_seeds=seed_specs)

    # (1) CORRECTNESS -- per-rank bit-exact DUT vs REF on every output buffer (NaN==NaN),
    # including the halo block the real MPI_Sendrecv fills. The deliverable: multi-rank SDFG
    # correct against the original.
    n_changed = 0
    for k in ptr_args:
        d = dut_bufs[k].astype(np.float64)
        rf = ref_bufs[k].astype(np.float64)
        equal = (d == rf) | (np.isnan(d) & np.isnan(rf))
        assert equal.all(), f"{k}: DUT diverged from REF at {(~equal).sum()} position(s)"
        if not np.array_equal(dut_bufs[k], inputs[k]):
            n_changed += 1
    assert n_changed > 0, "no output buffer changed -- the kernel did no work (test is vacuous)"

    # (2) REAL 2-RANK EXCHANGE -- re-run the DUT on COMM_SELF (sync's size<=1 no-op path,
    # matching real ICON single-rank). The only difference between the two runs is whether the
    # sync had a neighbour, so a changed vort_v proves the real MPI_Sendrecv moved partner data
    # in (a silently no-op'd sync or dropped comm would leave the runs identical).
    #
    # Note: the flat-ABI shim's gfortran copy-in/copy-out only partially survives the whole-
    # block halo writeback -- reproduced identically in the REF, so not an SDFG defect and
    # absent from a real in-ICON build. Doesn't affect the differential above; a fully-faithful
    # per-element check is deferred to the in-ICON 2-node run.
    self_plan = synth_call_inputs(shim, n=_N, seed=42 + rank, scalar_overrides={"comm": MPI.COMM_SELF.py2f()})[0]
    self_bufs = {k: v.copy() for k, v in inputs.items()}
    _invoke(art["dut_so"], self_plan, self_bufs, f"{dace_name}_c", sdfg_so=art["sdfg_so"], module_seeds=seed_specs)
    assert not np.array_equal(dut_bufs[vort_v_key], self_bufs[vort_v_key]), (
        f"rank {rank}: vort_v identical on the pair communicator and COMM_SELF -- the real 2-rank "
        "MPI_Sendrecv moved no neighbour data (sync no-op'd or comm was dropped)"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
