#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end integration: DaCe-backed ``solve_nh`` inside a real ICON atmosphere run.

Workflow (mirrors ``run_icon_e2e.sh`` for velocity, adapted to ``solve_nh``):

  1. Build a stock ICON atmosphere binary (unpatched) for reference.
  2. Lower the ``solve_nh`` translation unit to an SDFG and emit
     ``libsolve_nh_fortran.so`` + the ``solve_nh_dace_icon`` wrapper.
  3. Patch ``mo_solve_nonhydro.f90`` to dispatch to ``solve_nh_dace_icon``.
  4. Configure + build the patched ICON, linking ``libsolve_nh_fortran.so``.
  5. Run both binaries on the experiment ``--exp`` on ``--nranks`` MPI ranks, for ``--end-seconds`` of model time:
     the EXCLAIM aquaplanet (no terrain), or the Jablonowski-Williamson test with an analytic mountain
     (``testcase_jabw`` run as ``jabw_m``), which makes the dycore's terrain terms nonzero.  Both on an R02B04 grid.
  6. Compare every variable of every NetCDF file either run wrote (output on
     pressure and model levels, restart files), bit for bit.

By default the patched binary runs the SDFG dycore only and the script
compares the resulting model output against the stock run.  With
``--diff-driver`` the patched binary runs both the SDFG and the original
Fortran body on a deep clone and reports bit-exact differences per call
(this is expensive and mainly useful for debugging).

All work happens under a configurable scratch root; the ICON source tree is
restored to pristine on exit so the live submodule is not left patched.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import netCDF4
import numpy as np

from tests.icon.full import _icon_binding_access
from tests.icon.full._icon_solve_nh_patch import (
    SOLVE_NH_RAN_MARKER,
    with_dace_finalize,
    write_patched_solve_nh,
)

_HERE = Path(__file__).resolve().parent
_DACE_FORTRAN = _HERE.parent
_TESTS_ICON_FULL = _DACE_FORTRAN / "tests" / "icon" / "full"


#: Default experiment from the ICON source tree.
_EXP = "exclaim_ape_R02B04"

#: Public R02B04 grid of both experiments.
_GRID_R02B04 = "http://icon-downloads.mpimet.mpg.de/grids/public/edzw/icon_grid_0012_R02B04_G.nc"


@dataclass(frozen=True)
class _Experiment:
    """What running one experiment template of ICON needs on top of what every run gets."""

    #: Public grid file, fetched into the grid cache.
    grid_url: str
    #: Shell assignments pointing the template at the cached grid; ``{grid_dir}`` and ``{grid_file}`` are filled in.
    grid_settings: Mapping[str, str]
    #: Atmosphere namelist values by group, overriding the template's.
    namelist: Mapping[str, Mapping[str, str]]
    #: Tracers the run carries, added to the model-level output (ICON aborts on a variable it does not have).
    tracers: tuple[str, ...] = ()
    #: Fields the runs must write and which must not be one value everywhere, else the run tests nothing it is for.
    nonconstant: tuple[str, ...] = ()

    @property
    def grid_file(self) -> str:
        """File name of the grid."""
        return self.grid_url.rsplit("/", 1)[1]


_EXPERIMENTS = {
    "exclaim_ape_R02B04": _Experiment(
        grid_url=_GRID_R02B04,
        grid_settings={"atmo_dyn_grid": "{grid_dir}/{grid_file}"},
        namelist={
            # A nonzero seed segfaults on the unallocated soil temperature perturbation.
            "initicon_nml": {"pinit_seed": "0"},
            # The CPU-only ICON build has no ecRad, which the template selects.
            "nwp_phy_nml": {"inwp_radiation": "0"},
        },
        tracers=("qv", "qc", "qi"),
    ),
    # Dry dycore-only run over the Jablonowski-Williamson topography with a Gaussian mountain on top.
    "testcase_jabw": _Experiment(
        grid_url=_GRID_R02B04,
        # The run script links grids by file name from grids_folder; RBF coefficients are computed, not read.
        grid_settings={"grids_folder": "{grid_dir}", "atmo_dyn_grids": "{grid_file}", "lrbf_read": ".FALSE."},
        namelist={
            "nh_testcase_nml": {"nh_test_name": "'jabw_m'", "mount_height": "2000.0"},
            "run_nml": {"dtime": "2"},
            # Without it the output is single precision and hides differences.
            "io_nml": {"lnetcdf_flt64_output": ".TRUE."},
        },
        # The contravariant correction of w, computed from the terrain slopes.
        nonconstant=("w_concorr_c",),
    ),
}

#: The dycore's prognostic fields, which the comparison requires.
_PROGNOSTIC_VARS = ("vn", "w", "rho", "theta_v", "exner")

#: Fields on model levels and the native grid, written by every experiment: the prognostic state and the half-level and
#: flux fields the dycore hands on.  The arrays of ``prep_adv`` ICON cannot write, so tracers stand in for them.
_MODEL_LEVEL_VARS = (*_PROGNOSTIC_VARS, "exner_pr", "vt", "vn_ie", "w_concorr_c", "rho_ic", "theta_v_ic", "mass_fl_e")

#: Output namelist of those fields, completed by ``ml_varlist``.
_MODEL_LEVEL_OUTPUT = """&output_nml
 output_filename             =              '${EXPNAME}_atm_3d_ml'
 filetype                    =                               5
 filename_format             = "<output_filename>_<datetime2>"
 output_start                =               "${start_output}"
 output_end                  =                   "${end_date}"
 output_interval             =     "${atm_output_interval}"
 file_interval               =      "${atm_file_interval}"
 include_last                =                          .TRUE.
 remap                       =                               0
 output_grid                 =                          .TRUE.
"""
#: The here-document that writes the atmosphere namelist of the experiment script; group 1 is the namelist.
_ATMO_NAMELIST = re.compile(r"^cat > [^\n]*\$\{atmo_namelist\} *<< *EOF\n(.*?)^EOF$", re.MULTILINE | re.DOTALL)


def _run(cmd: list, cwd: Path | None = None, env: dict | None = None, check: bool = True):
    """Run a command, printing it first."""
    print(f"+ {' '.join(str(c) for c in cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=check)


def _stage_runscript_helpers(icon_src: Path, build_dir: Path):
    """Symlink source/run helpers into the build's run/ directory.

    Also repoint ``icon_src/run/set-up.info`` at this build's
    ``run/set-up.info`` so ``make_runscripts`` hardcodes ``basedir`` to
    ``build_dir``.
    """
    run_src = icon_src / "run"
    run_dst = build_dir / "run"
    run_dst.mkdir(parents=True, exist_ok=True)
    src_setup = run_src / "set-up.info"
    src_setup.unlink(missing_ok=True)
    src_setup.symlink_to(run_dst / "set-up.info")
    for entry in run_src.iterdir():
        dst = run_dst / entry.name
        if not dst.exists():
            dst.symlink_to(entry)


#: ICON's atmosphere driver, patched in the DaCe build to finalize the solve_nh binding after the time loop.
_ATMO_NONHYDROSTATIC = Path("src") / "drivers" / "mo_atmo_nonhydrostatic.f90"

#: Sources whose ``.f90.bak`` backups are the recovery path after a hard kill (CI timeout/cancel, SIGKILL, OOM).
_PATCHED_SOURCES = (
    Path("src") / "atm_dyn_iconam" / "mo_solve_nonhydro.f90",
    _ATMO_NONHYDROSTATIC,
)


def _restore_backup(f90: Path) -> None:
    """Move the backup back over the source: atomic restore and removal of the backup in one step."""
    bak = f90.with_suffix(".f90.bak")
    if not bak.is_file():
        return
    shutil.move(bak, f90)
    print(f"[main] restored pristine {f90.name}", flush=True)


def _build_icon(
    label: str,
    icon_src: Path,
    build_dir: Path,
    dace_libs_dir: Path | None = None,
    patched: bool = False,
    dace_only: bool = True,
    fresh: bool = False,
    jobs: int = 1,
    reuse: bool = False,
):
    """Configure + build ICON; ``patched`` applies the solve_nh patch first."""
    solve_nh_f90 = icon_src / "src" / "atm_dyn_iconam" / "mo_solve_nonhydro.f90"
    solve_nh_bak = solve_nh_f90.with_suffix(".f90.bak")
    atmo_f90 = icon_src / _ATMO_NONHYDROSTATIC
    atmo_bak = atmo_f90.with_suffix(".f90.bak")

    if patched:
        if not solve_nh_bak.is_file():
            shutil.copy2(solve_nh_f90, solve_nh_bak)
        else:
            shutil.copy2(solve_nh_bak, solve_nh_f90)
        write_patched_solve_nh(solve_nh_bak, solve_nh_f90, dace_only=dace_only)
        print(f"[build_icon:{label}] patched {solve_nh_f90}", flush=True)
        # Finalize the binding after the time loop, so DaCe writes its instrumentation reports.
        if not atmo_bak.is_file():
            shutil.copy2(atmo_f90, atmo_bak)
        atmo_f90.write_text(with_dace_finalize(atmo_bak.read_text()))
        print(f"[build_icon:{label}] patched {atmo_f90}", flush=True)

    if reuse and (build_dir / "bin" / f"icon.{label}").is_file():
        print(f"[build_icon:{label}] reusing existing binary", flush=True)
        return

    if fresh and build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    if dace_libs_dir is not None:
        env["DACE_LIBS_DIR"] = str(dace_libs_dir)
    else:
        env.pop("DACE_LIBS_DIR", None)
    env["BUILD_DIR"] = str(build_dir)
    env["ICON_SRC"] = str(icon_src)

    _run(["bash", str(_HERE / "configure_icon_solve_nh_cpu.sh")], cwd=build_dir, env=env)
    _run(["make", f"-j{jobs}"], cwd=build_dir, env=env)
    src_bin = build_dir / "bin" / "icon"
    dst_bin = build_dir / "bin" / f"icon.{label}"
    dst_bin.unlink(missing_ok=True)
    shutil.copy2(src_bin, dst_bin)


def _make_experiment(
    icon_src: Path, build_dir: Path, exp_name: str, grid_dir: Path, end_seconds: int, output_seconds: int
) -> Path:
    """Create the lane-specific experiment file from the source template.

    Shell assignments placed before the atmosphere namelist override the template's earlier ones, and a namelist value
    placed at the end of its group overrides the template's.
    """
    experiment = _EXPERIMENTS[exp_name]
    text = (icon_src / "run" / f"exp.{exp_name}").read_text()
    here_document = _ATMO_NAMELIST.search(text)
    if here_document is None:
        raise ValueError(f"exp.{exp_name}: no atmosphere namelist here-document")

    namelist = here_document[1]
    for group, values in experiment.namelist.items():
        added = "".join(f" {key} = {value}\n" for key, value in values.items())
        namelist, found = re.subn(
            rf"(^[ \t]*&{group}\b.*?)(^[ \t]*/[ \t]*$)",
            lambda m: f"{m[1]}{added}{m[2]}",
            namelist,
            count=1,
            flags=re.MULTILINE | re.DOTALL,
        )
        if not found:
            raise ValueError(f"exp.{exp_name}: the atmosphere namelist has no &{group}")
    ml_varlist = ", ".join(f"'{name}'" for name in (*_MODEL_LEVEL_VARS, *experiment.tracers))
    namelist += f"{_MODEL_LEVEL_OUTPUT} ml_varlist                  = {ml_varlist}\n/\n"

    # Short run with frequent output, so the test finishes quickly and has dumps.
    start = np.datetime64("2000-01-01T00:00:00")
    start_date, end_date, start_output = (f"{start + offset}Z" for offset in (0, end_seconds, output_seconds))
    settings = {"start_date": start_date, "end_date": end_date, "start_output": start_output}
    settings |= {
        f"atm_{kind}_interval{suffix}": f"PT{output_seconds}S"
        for kind in ("output", "file")
        for suffix in ("", "_1d", "_2d", "_3d", "_pl")
    }
    settings |= {
        name: value.format(grid_dir=grid_dir, grid_file=experiment.grid_file)
        for name, value in experiment.grid_settings.items()
    }
    assignments = "".join(f'{name}="{value}"\n' for name, value in settings.items())

    exp_dst = build_dir / "run" / f"exp.{exp_name}"
    # A reused build dir links every template of the source tree here: never write through such a link.
    exp_dst.unlink(missing_ok=True)
    exp_dst.write_text(
        text[: here_document.start()]
        + assignments
        + text[here_document.start() : here_document.start(1)]
        + namelist
        + text[here_document.end(1) :]
    )
    return exp_dst


def _point_run_script_at(script: str, icon_bin: Path, threads: str | None) -> str:
    """ICON's generated run script with ``icon_bin`` as the model and, if given, ``threads`` OpenMP threads per rank: the
    script exports a count of its own, which replaces the one in the environment.
    """
    lines = {r'MODEL=.*bin/icon".*': f'MODEL="{icon_bin}"'}
    if threads is not None:
        lines |= {rf"{name}=.*": f"{name}={threads}" for name in ("OMP_NUM_THREADS", "ICON_THREADS")}
    for pattern, line in lines.items():
        script, found = re.subn(
            rf"^export {pattern}$", lambda _, line=line: f"export {line}", script, flags=re.MULTILINE
        )
        if not found:
            raise RuntimeError(f"ICON's run script has no line 'export {pattern}' to replace by 'export {line}'")
    return script


def _check_thread_count(log: Path, threads: str) -> None:
    """Raise unless ICON reports that it ran with ``threads`` OpenMP threads per rank."""
    reported = set(re.findall(r"global_no_of_threads is\s+(\d+)", log.read_text(errors="replace")))
    if reported != {threads}:
        raise RuntimeError(f"asked for {threads} OpenMP threads per rank, ICON reports {sorted(reported)} in {log}")


def _run_icon(label: str, build_dir: Path, icon_src: Path, exp_name: str, nranks: int) -> tuple[Path, int]:
    """Run the labelled ICON binary on the experiment; returns its log and exit code."""
    icon_bin = (build_dir / "bin" / f"icon.{label}").resolve()

    exp_dir = build_dir / "experiments" / exp_name
    exp_label_dir = build_dir / "experiments" / f"{exp_name}.{label}"
    if exp_dir.exists():
        shutil.rmtree(exp_dir)
    if exp_label_dir.exists():
        shutil.rmtree(exp_label_dir)

    _stage_runscript_helpers(icon_src=icon_src, build_dir=build_dir)

    # make_runscripts reads the experiment file from icon_src/run.  Substitute
    # our locally-modified copy temporarily, then restore the original template.
    src_exp = icon_src / "run" / f"exp.{exp_name}"
    local_exp = build_dir / "run" / f"exp.{exp_name}"
    saved_exp = icon_src / "run" / f"exp.{exp_name}.orig"
    if saved_exp.exists():
        saved_exp.unlink()
    shutil.copy2(src_exp, saved_exp)
    shutil.copy2(local_exp, src_exp)
    try:
        _run(["bash", str(icon_src / "make_runscripts"), exp_name], cwd=icon_src)
    finally:
        shutil.copy2(saved_exp, src_exp)
        saved_exp.unlink()

    # make_runscripts writes into icon_src/run and hardcodes basedir from the
    # current set-up.info.  Copy the generated script into this build's run/
    # directory so stock and dace builds do not share (and overwrite) one script.
    src_run_script = icon_src / "run" / f"exp.{exp_name}.run"
    run_script = build_dir / "run" / f"exp.{exp_name}.run"
    run_script.unlink(missing_ok=True)
    shutil.copy2(src_run_script, run_script)
    # The generated script names ${basedir}/bin/icon; point it at the labelled
    # binary so we never overwrite a running executable (text file busy).
    threads = os.environ.get("OMP_NUM_THREADS")
    run_script.write_text(_point_run_script_at(run_script.read_text(), icon_bin, threads))
    log = build_dir / f"icon_run.{label}.log"

    # The run script itself calls the MPI launcher via $START; do not wrap it
    # in another mpirun.  Export the rank count so the script recomputes
    # mpi_total_procs = no_of_nodes * mpi_procs_pernode.
    env = os.environ.copy()
    env["no_of_nodes"] = "1"
    env["mpi_procs_pernode"] = str(nranks)

    with open(log, "w") as lf:
        rc = subprocess.call(
            ["bash", str(run_script)],
            cwd=build_dir / "run",
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    print(f"[run_icon:{label}] rc={rc}", flush=True)
    if rc == 0 and threads is not None:
        _check_thread_count(log, threads)

    if exp_dir.exists():
        shutil.move(exp_dir, exp_label_dir)
    return log, rc


def _check_diff_log(log: Path) -> tuple[int, int]:
    """``(solve_nh calls seen, calls with a nonzero diff)`` from the patched run's log."""
    pattern = re.compile(r"\[diff\] solve_nh TOTAL:\s*(\d+)")
    calls = 0
    bad = 0
    # A rank that aborts can leave non-UTF-8 bytes (a corrupted heap's backtrace) in the log.
    with open(log, errors="replace") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                calls += 1
                total = int(m.group(1))
                if total != 0:
                    bad += 1
                    print(f"  BIT-EXACT FAILURE: {line.strip()}", flush=True)
    print(f"[check_diff_log] observed {calls} solve_nh differential call(s), {bad} non-zero", flush=True)
    return calls, bad


def _netcdf_files(exp_dir: Path) -> dict[str, Path]:
    """Every NetCDF file of an experiment, restart directories included, by its path inside ``exp_dir``."""
    return {str(p.relative_to(exp_dir)): p for p in sorted(exp_dir.rglob("*.nc"))}


def _compare_output_files(stock_dir: Path, dace_dir: Path) -> tuple[set[str], set[str], int]:
    """Compare the NetCDF files of the two runs: every floating-point variable bit for bit, NaN (or a fill value) at
    the same place in both being equal.  A file or a variable on one side only is a mismatch.  Variables that are NaN
    or one constant throughout the stock run are listed, as they cannot tell the runs apart much.

    Returns ``(names of the compared variables, those of them NaN or one value in the stock run, mismatches)``.
    """
    stock_files = _netcdf_files(stock_dir)
    dace_files = _netcdf_files(dace_dir)
    mismatches = 0
    for name in sorted(set(stock_files) ^ set(dace_files)):
        print(f"  ONLY IN {'stock' if name in stock_files else 'dace'}: {name}", flush=True)
        mismatches += 1
    common = sorted(set(stock_files) & set(dace_files))
    compared = 0
    # Per variable of the stock run: its smallest and largest finite value and its element count.
    stock_range: dict[str, tuple[float, float, int]] = {}
    for name in common:
        with netCDF4.Dataset(stock_files[name], "r") as ds_s, netCDF4.Dataset(dace_files[name], "r") as ds_d:
            for var in sorted(set(ds_s.variables) ^ set(ds_d.variables)):
                print(f"  ONLY IN {'stock' if var in ds_s.variables else 'dace'}: {name}:{var}", flush=True)
                mismatches += 1
            for var in sorted(set(ds_s.variables) & set(ds_d.variables)):
                if np.dtype(ds_s.variables[var].dtype).kind != "f":
                    continue
                a = np.ma.filled(ds_s.variables[var][...], np.nan)
                b = np.ma.filled(ds_d.variables[var][...], np.nan)
                compared += 1
                finite = a[np.isfinite(a)]
                low, high, size = stock_range.get(var, (np.inf, -np.inf, 0))
                if finite.size:
                    low, high = min(low, float(finite.min())), max(high, float(finite.max()))
                stock_range[var] = (low, high, size + a.size)
                if a.shape != b.shape or a.dtype != b.dtype:
                    print(f"  MISMATCH: {name}:{var} {a.dtype}{a.shape} vs {b.dtype}{b.shape}", flush=True)
                    mismatches += 1
                    continue
                differ = ~((a == b) | (np.isnan(a) & np.isnan(b)))
                if differ.any():
                    max_diff = float(np.abs(a[differ].astype(np.float64) - b[differ]).max())
                    print(
                        f"  MISMATCH: {name}:{var} {int(differ.sum())} element(s), max_abs_diff={max_diff:.6e}",
                        flush=True,
                    )
                    mismatches += 1
    constant = set()
    for var, (low, high, size) in sorted(stock_range.items()):
        if low > high or (low == high and size > 1):
            constant.add(var)
        if low > high:
            print(f"  NOTE: {var} is NaN or missing everywhere in the stock run", flush=True)
        elif low == high and size > 1:
            print(f"  NOTE: {var} is {low:g} everywhere in the stock run", flush=True)
    print(f"[compare_outputs] variables: {', '.join(sorted(stock_range))}", flush=True)
    for var in (*_PROGNOSTIC_VARS, "w_concorr_c"):
        if var in stock_range:
            low, high, _ = stock_range[var]
            print(f"[compare_outputs] {var} in the stock run: {low:.6g} to {high:.6g}", flush=True)
    print(
        f"[compare_outputs] compared {compared} floating-point variable(s) ({len(stock_range)} names) across "
        f"{len(common)} file(s), {mismatches} mismatch(es)",
        flush=True,
    )
    return set(stock_range), constant, mismatches


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--icon-src",
        type=Path,
        default=_TESTS_ICON_FULL / "icon-model",
        help="ICON source tree (checked-out submodule).",
    )
    ap.add_argument("--work-dir", type=Path, required=True, help="Scratch root for builds, grids, and artifacts.")
    ap.add_argument("--grid-dir", type=Path, default=None, help="Grid cache directory.")
    ap.add_argument(
        "--exp", choices=sorted(_EXPERIMENTS), default=_EXP, help="Experiment template under icon-model/run/."
    )
    ap.add_argument("--nranks", type=int, default=2, help="MPI rank count for both runs.")
    ap.add_argument("--end-seconds", type=int, default=10, help="Model time of both runs, in seconds (dtime is 2 s).")
    ap.add_argument("--output-seconds", type=int, default=2, help="Model time between two outputs, in seconds.")
    ap.add_argument("--jobs", type=int, default=1, help="Parallel make jobs for ICON builds.")
    ap.add_argument(
        "--release", action="store_true", help="Use -O3 for the solve_nh binding (default -O0 for bit-exactness)."
    )
    ap.add_argument(
        "--real-source",
        action="store_true",
        help="Lower the run's own ICON mo_solve_nonhydro.f90 (default: the pre-merged single-TU checkpoint).",
    )
    ap.add_argument(
        "--transform",
        default=None,
        metavar="MODULE:FUNCTION",
        help="Passed to build_icon_solve_nh_libs: FUNCTION(sdfg) from MODULE changes the lifted SDFG.",
    )
    ap.add_argument(
        "--skip-stock", action="store_true", help="Skip the stock reference run (use existing stock binary)."
    )
    ap.add_argument(
        "--skip-dace-build",
        action="store_true",
        help="Skip the solve_nh SDFG + binding build (use existing DACE_LIBS_DIR).",
    )
    ap.add_argument(
        "--reuse-build", action="store_true", help="Skip ICON configure/make if bin/icon.<label> already exists."
    )
    ap.add_argument(
        "--diff-driver",
        action="store_true",
        help=(
            "Use the expensive differential driver (runs original + SDFG in one binary and "
            "compares per-call).  Default compares model output files after separate runs."
        ),
    )
    ap.add_argument(
        "--dace-libs-dir",
        type=Path,
        default=None,
        help="Directory with an existing libsolve_nh_fortran.so + .mod files.  Overrides the default work-dir location.",
    )
    args = ap.parse_args()
    if not 0 < args.output_seconds <= args.end_seconds:
        ap.error("need 0 < --output-seconds <= --end-seconds, else no output is written and nothing is compared")

    icon_src = args.icon_src.resolve()
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    dace_libs_dir = (args.dace_libs_dir or work_dir / "solve_nh_dace_libs").resolve()
    stock_build = work_dir / "icon_build_stock"
    dace_build = work_dir / "icon_build_dace"
    grid_dir = (args.grid_dir or work_dir / "icon_grids").resolve()

    try:
        # 0. Recover from a hard kill before ANY build: a leftover .f90.bak means the previous run never reached
        #    its finally, so the stock build would otherwise compile the still-patched sources.  The patched build
        #    below recreates fresh backups from the now-pristine sources.
        for source in _PATCHED_SOURCES:
            _restore_backup(icon_src / source)

        # 0b. Make the state the binding reads public (no result changes), in both builds.
        _icon_binding_access.apply(icon_src)

        # 1. Stock ICON build (also produces the .mod files the DaCe binding needs).
        if not args.skip_stock:
            _build_icon(
                "stock",
                icon_src,
                stock_build,
                dace_libs_dir=None,
                patched=False,
                jobs=args.jobs,
                reuse=args.reuse_build,
            )
        else:
            print("[main] skipping stock build", flush=True)

        # 2. Build the solve_nh SDFG + binding from the pristine source.
        if not args.skip_dace_build:
            _run(
                [
                    sys.executable,
                    "-m",
                    "scripts.build_icon_solve_nh_libs",
                    "--icon-src",
                    str(icon_src),
                    "--icon-build",
                    str(stock_build),
                    "--out-dir",
                    str(dace_libs_dir),
                ]
                + (["--release"] if args.release else [])
                + (["--real-source"] if args.real_source else [])
                + (["--transform", args.transform] if args.transform else []),
                cwd=_DACE_FORTRAN,
            )
        else:
            print("[main] skipping DaCe solve_nh build", flush=True)

        # 3. Patched ICON build linking the DaCe solve_nh library.
        _build_icon(
            "dace",
            icon_src,
            dace_build,
            dace_libs_dir=dace_libs_dir,
            patched=True,
            dace_only=not args.diff_driver,
            jobs=args.jobs,
            reuse=args.reuse_build,
        )

        # 4. Fetch / cache the grid.
        experiment = _EXPERIMENTS[args.exp]
        grid_dir.mkdir(parents=True, exist_ok=True)
        grid_file = grid_dir / experiment.grid_file
        if not grid_file.is_file():
            print(f"[main] fetching grid from {experiment.grid_url}", flush=True)
            _run(["wget", "-q", "-O", str(grid_file), experiment.grid_url])
        else:
            print(f"[main] using cached grid {grid_file}", flush=True)

        # 5. Generate the lane experiment file.
        for build_dir in (stock_build, dace_build):
            _make_experiment(icon_src, build_dir, args.exp, grid_dir, args.end_seconds, args.output_seconds)

        # 6. Run both binaries.
        _, stock_rc = _run_icon("stock", stock_build, icon_src, args.exp, args.nranks)
        dace_log, dace_rc = _run_icon("dace", dace_build, icon_src, args.exp, args.nranks)
        if stock_rc or dace_rc:
            print(f"ERROR: ICON run failed (stock rc={stock_rc}, dace rc={dace_rc})", file=sys.stderr)
            return 1

        # 7. Verify the patched run went through the SDFG and matches the stock run.
        if SOLVE_NH_RAN_MARKER not in dace_log.read_text(errors="replace"):
            print(f"ERROR: the patched run never returned from the DaCe solve_nh ({dace_log})", file=sys.stderr)
            return 1
        if args.diff_driver:
            calls, bad = _check_diff_log(dace_log)
            if calls == 0:
                print(
                    "ERROR: no solve_nh differential calls observed -- did the patched run reach solve_nh?",
                    file=sys.stderr,
                )
                return 1
            if bad:
                print(f"ERROR: {bad} solve_nh call(s) diverged from stock", file=sys.stderr)
                return 1
        else:
            stock_exp_dir = stock_build / "experiments" / f"{args.exp}.stock"
            dace_exp_dir = dace_build / "experiments" / f"{args.exp}.dace"
            compared, constant, bad = _compare_output_files(stock_exp_dir, dace_exp_dir)
            required = (*_PROGNOSTIC_VARS, *experiment.nonconstant)
            if missing := [name for name in required if name not in compared]:
                print(f"ERROR: the runs wrote no {', '.join(missing)} to compare", file=sys.stderr)
                return 1
            if flat := [name for name in experiment.nonconstant if name in constant]:
                print(f"ERROR: {', '.join(flat)} is one value or NaN throughout the stock run", file=sys.stderr)
                return 1
            if bad:
                print(f"ERROR: {bad} file(s) or variable(s) differ from stock", file=sys.stderr)
                return 1

        print("=== solve_nh ICON atmosphere e2e PASSED ===")
        return 0
    finally:
        # Restore the pristine source so the shared tree is not left patched.  Each source gets its own attempt:
        # one failed restore must neither skip the other nor mask the build/run exception from the try block.
        # A backup that survives a failed restore is the recovery path for the next run's step 0.
        _icon_binding_access.restore(icon_src)
        for source in _PATCHED_SOURCES:
            f90 = icon_src / source
            try:
                _restore_backup(f90)
            except OSError as exc:
                print(f"[main] ERROR restoring pristine {f90.name}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
