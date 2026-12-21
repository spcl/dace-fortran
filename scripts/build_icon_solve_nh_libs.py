#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone driver: build the DaCe-backed ``libsolve_nh_fortran.so``
(and ICON-side wrapper) that a patched ICON atmosphere model links against.

Lifts the build steps out of ``tests/icon/full/test_dycore_from_icon_source.py``
and ``test_icon_solve_nh_swap.py`` so they can be run outside ``pytest``.

Two SDFG sources are supported:

* ``--single-tu`` (default): the pre-merged single-file checkpoint
  ``tests/icon/atmosphere/solve_nonhydro_inlined_velocity_single_tu.f90``, the
  whole dycore step with ``velocity_tendencies`` inlined.  It carries
  stub modules whose type layouts match ICON's real types, so the generated
  binding can be linked into the real model.  This path is fast and stable
  enough for CI.

* ``--real-source``: lower ICON's real ``mo_solve_nonhydro.f90`` so the
  binding's flattened struct layout is derived from the actual
  ``t_nh_state`` / ``t_patch`` / ``t_int_state`` / ``t_prepare_adv`` types.
  ``velocity_tendencies`` is kept as an external and resolves at ICON link time
  to the stock Fortran implementation.  This path is more faithful but slower
  and currently fragile in the local environment.

``--transform MODULE:FUNCTION`` calls ``FUNCTION(sdfg)`` from ``MODULE`` on the lifted
SDFG before the binding is generated, e.g. a layout or precision variant for an
experiment.  The function changes the SDFG in place and must keep the argument
arrays' shapes and types, since the Fortran interface is derived from them.

Usage::

    python -m scripts.build_icon_solve_nh_libs \
        --icon-src tests/icon/full/icon-model \
        --icon-build tests/icon/full/icon-model/build/stock_cpu \
        --out-dir $WORK/solve-nh-dace-libs

See ``docs/ICON_INTEGRATION.md`` for the surrounding workflow.
"""

import argparse
import importlib
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import dace

import dace_fortran
from dace_fortran.bindings import FlattenPlan, build_fortran_library
from dace_fortran.bindings.fortran_interface import build_auto_interface
from dace_fortran.flang_codebase import _DEFINE_RE, _INCLUDE_RE
from tests._util import build_sdfg, have_flang
from tests.icon.full._icon_solve_nh_patch import SOLVE_NH_FINALIZE_NAME, SOLVE_NH_WRAPPER_NAME
from tests.icon.full.test_dycore_from_icon_source import (
    _ICON_DEFINES_FALLBACK,
    _ICON_EXTERNAL_STUBS,
)

_DACE_FORTRAN = Path(__file__).resolve().parent.parent

_RELEASE_FFLAGS = (
    "-O3",
    "-fno-fast-math",
    "-ffp-contract=off",
    "-ffree-line-length-none",
)

_DEBUG_FFLAGS = (
    "-O0",
    "-g",
    "-fno-fast-math",
    "-ffp-contract=off",
    "-ffree-line-length-none",
)

_RELEASE_CXX_FLAGS = (
    "-O3",
    "-fno-fast-math",
    "-ffp-contract=off",
    "-fPIC",
    "-Wno-unused-parameter",
    "-Wno-unused-label",
)

_DEBUG_CXX_FLAGS = (
    "-O0",
    "-g",
    "-fno-fast-math",
    "-ffp-contract=off",
    "-fPIC",
    "-Wno-unused-parameter",
    "-Wno-unused-label",
)

#: Fortran object target used to extract ICON's real compile flags.
_SOLVE_NH_TARGET = "src/atm_dyn_iconam/mo_solve_nonhydro.o"

#: ``module::procedure`` entry passed to ``build_sdfg_from_hlfir``.
_SOLVE_NH_ENTRY = "mo_solve_nonhydro::solve_nh"


def _real_source(icon_src: Path) -> Path:
    """Pristine ``mo_solve_nonhydro.f90``; prefer ``.bak`` when the live file
    has been patched."""
    src = icon_src / "src" / "atm_dyn_iconam" / "mo_solve_nonhydro.f90"
    bak = src.with_suffix(".f90.bak")
    return bak if bak.is_file() else src


def _icon_search_dirs(icon_src: Path) -> list:
    """Roots for the ``merge_used_modules`` search closure."""
    return [
        icon_src / "src",
        icon_src / "externals/fortran-support/src",
        icon_src / "externals/mtime/src",
        icon_src / "externals/iconmath/src",
        icon_src / "externals/cdi/src",
        icon_src / "externals/memman/src/bindings/fortran",
        icon_src / "support",
    ]


def _icon_compile_args(icon_src: Path, icon_build: Path) -> dict:
    """ICON's real ``-D`` / ``-I`` set when a configured build exists.

    Falls back to the canonical fallback defines + ``src/include`` when the
    build is missing or ``make -n`` does not produce a recognizable command.
    """
    fallback_incs = [icon_src / "src/include", icon_src / "externals" / "iconmath" / "include"]
    fallback_incs = [p for p in fallback_incs if p.is_dir()]
    if not (icon_build / "Makefile").is_file():
        return {
            "defines": list(_ICON_DEFINES_FALLBACK),
            "include_dirs": fallback_incs,
        }

    try:
        extracted = dace_fortran.extract_make_compile_args(makefile_dir=icon_build, target=_SOLVE_NH_TARGET)
    except (RuntimeError, subprocess.CalledProcessError):
        return {
            "defines": list(_ICON_DEFINES_FALLBACK),
            "include_dirs": fallback_incs,
        }

    # ``make -n`` for an ICON target emits prerequisite builds first; the helper
    # can grab a dependency's compile line instead of ``mo_solve_nonhydro.f90``.
    # Re-scan the full dry-run output for the actual source file and merge.
    real_src = _real_source(icon_src).name
    if extracted.get("source") is None or extracted["source"].name != real_src:
        artefact = icon_build / _SOLVE_NH_TARGET
        if artefact.is_file():
            artefact.unlink()
        out = subprocess.check_output(
            ["make", "-n", _SOLVE_NH_TARGET], cwd=str(icon_build), stderr=subprocess.STDOUT, text=True
        )
        for ln in out.splitlines():
            if real_src in ln and (" -c " in ln or ln.lstrip().startswith("mpifort") or "gfortran" in ln):
                extracted = {
                    "defines": sorted(set(_DEFINE_RE.findall(ln))),
                    "include_dirs": [Path(p) for p in _INCLUDE_RE.findall(ln)],
                    "source": _real_source(icon_src),
                    "command": ln.strip(),
                }
                break

    # Always include the fallback defines and the key include directories; ICON's
    # Makefile may express some of these through wrapper defaults or environment
    # variables that ``extract_make_compile_args`` does not capture.
    defines = sorted(set(list(_ICON_DEFINES_FALLBACK) + extracted.get("defines", [])))
    include_dirs = list(dict.fromkeys([*fallback_incs, *extracted.get("include_dirs", [])]))
    return {
        "defines": defines,
        "include_dirs": include_dirs,
        "source": extracted.get("source", _real_source(icon_src)),
        "command": extracted.get("command", ""),
    }


def _icon_mod_dirs(icon_build: Path) -> list:
    """Every directory under the ICON build holding compiled ``.mod`` files."""
    return sorted({p.parent.resolve() for p in icon_build.rglob("*.mod")})


def render_icon_wrapper() -> str:
    """Render a Fortran wrapper ``solve_nh_dace_icon`` that forwards to the
    SDFG-generated ``solve_nh_dace`` inside ``solve_nh_dace_bindings``.

    The wrapper signature matches ``tests/icon/full/_icon_solve_nh_patch.py``
    exactly so the patched ``mo_solve_nonhydro.f90`` INTERFACE block resolves.
    """
    name = SOLVE_NH_WRAPPER_NAME
    lines = [
        "! ICON-side wrapper: forwards to the SDFG-generated",
        "! ``solve_nh_dace`` under the free-standing name ``solve_nh_dace_icon``.",
        "! Generated by scripts/build_icon_solve_nh_libs.py -- do not edit.",
        f"SUBROUTINE {name}(p_nh, p_patch, p_int, prep_adv, &",
        "                                  nnow, nnew, &",
        "                                  l_init, l_recompute, lsave_mflx, &",
        "                                  lprep_adv, lclean_mflx, &",
        "                                  idyn_timestep, jstep, dtime, lacc)",
        "  USE iso_c_binding,     ONLY: c_int, c_double",
        "  USE solve_nh_dace_bindings, ONLY: solve_nh_dace",
        "  USE mo_model_domain,   ONLY: t_patch",
        "  USE mo_intp_data_strc, ONLY: t_int_state",
        "  USE mo_nonhydro_types, ONLY: t_nh_state",
        "  USE mo_prepadv_types,  ONLY: t_prepare_adv",
        "  TYPE(t_nh_state),    TARGET, INTENT(INOUT) :: p_nh",
        "  TYPE(t_int_state),   TARGET, INTENT(IN)    :: p_int",
        "  TYPE(t_patch),       TARGET, INTENT(INOUT) :: p_patch",
        "  TYPE(t_prepare_adv), TARGET, INTENT(INOUT) :: prep_adv",
        "  INTEGER(c_int),              INTENT(IN)    :: nnow, nnew",
        "  LOGICAL,                     INTENT(IN)    :: l_init",
        "  LOGICAL,                     INTENT(IN)    :: l_recompute",
        "  LOGICAL,                     INTENT(IN)    :: lsave_mflx",
        "  LOGICAL,                     INTENT(IN)    :: lprep_adv",
        "  LOGICAL,                     INTENT(IN)    :: lclean_mflx",
        "  INTEGER(c_int),              INTENT(IN)    :: idyn_timestep",
        "  INTEGER(c_int),              INTENT(IN)    :: jstep",
        "  REAL(c_double),              INTENT(IN)    :: dtime",
        "  LOGICAL,                     INTENT(IN)    :: lacc",
        "  CALL solve_nh_dace(p_nh, p_patch, p_int, prep_adv, &",
        "                   nnow, nnew, &",
        "                   l_init, l_recompute, lsave_mflx, &",
        "                   lprep_adv, lclean_mflx, &",
        "                   idyn_timestep, jstep, dtime, lacc)",
        f"END SUBROUTINE {name}",
        "",
        "! Frees the DaCe state and writes its instrumentation reports; ICON calls it once after the time loop.",
        f"SUBROUTINE {SOLVE_NH_FINALIZE_NAME}()",
        "  USE solve_nh_dace_bindings, ONLY: solve_nh_dace_finalize",
        "  CALL solve_nh_dace_finalize()",
        f"END SUBROUTINE {SOLVE_NH_FINALIZE_NAME}",
        "",
    ]
    return "\n".join(lines)


def build_solve_nh_sdfg(icon_src: Path, icon_build: Path, sdfg_dir: Path):
    """Lower ICON's REAL ``mo_solve_nonhydro.f90`` to an SDFG."""
    args = _icon_compile_args(icon_src, icon_build)
    print(
        f"[build_icon_solve_nh_libs] ICON defines from {icon_build}: {len(args['defines'])} -D, "
        f"{len(args['include_dirs'])} -I",
        flush=True,
    )
    entry_src = _real_source(icon_src)
    print(f"[build_icon_solve_nh_libs] real ICON solve_nh source: {entry_src}", flush=True)

    hlfir = dace_fortran.emit_hlfir_from_codebase(
        entry_source=entry_src.read_text(),
        out_path=sdfg_dir / "solve_nh.hlfir",
        search_dirs=_icon_search_dirs(icon_src),
        library_stubs=["mpi", "netcdf"],
        defines=args["defines"] + ["NO_MPI_CHOICE_ARG"],
        include_dirs=args["include_dirs"],
        cache_dir=Path(os.environ.get("DACE_FORTRAN_CACHE", str(Path.home() / ".cache" / "dace-fortran"))),
    )
    dace_fortran.clear_external_registry()
    dace_fortran.apply_external_functions(do_not_emit=_ICON_EXTERNAL_STUBS)
    try:
        return dace_fortran.build_sdfg_from_hlfir(hlfir, entry=_SOLVE_NH_ENTRY)
    finally:
        dace_fortran.clear_external_registry()


_SINGLE_TU = _DACE_FORTRAN / "tests" / "icon" / "atmosphere" / "solve_nonhydro_inlined_velocity_single_tu.f90"


def build_solve_nh_sdfg_single_tu(sdfg_dir: Path):
    """Lower the pre-merged single-file ``solve_nonhydro`` checkpoint to an SDFG.

    The checkpoint contains stub modules used only during DaCe lowering.  The
    generated binding is compiled against ICON's real module files.  The
    checkpoint inlines ``velocity_tendencies`` and the halo exchange, so the SDFG
    is the whole step: the other solve_nh checkpoints leave ``velocity_tendencies``
    an empty stub, which lowers to nothing and leaves the advection tendencies stale.
    """
    # HLFIR emission with flang uses the *original* single-TU; the stub modules
    # are not compiled into the binding library because their type definitions
    # would shadow the real ICON modules.
    sdfg = build_sdfg(_SINGLE_TU.read_text(), out_dir=sdfg_dir / "sdfg", name="solve_nh", entry=_SOLVE_NH_ENTRY).build()
    sdfg.name = "solve_nh"
    return sdfg


#: Patch members ICON declares ``CLASS(t_comm_pattern), POINTER``; the single-TU checkpoint the SDFG is built from
#: declares their concrete type, whose components the inlined halo exchange reads.
_POLYMORPHIC_MEMBERS = {
    "p_patch%comm_pat_c": ("mo_communication_orig", "t_comm_pattern_orig"),
    "p_patch%comm_pat_e": ("mo_communication_orig", "t_comm_pattern_orig"),
}


def load_transform(spec: str) -> Callable[[dace.SDFG], None]:
    """The function ``FUNCTION`` of module ``MODULE`` named by ``spec`` (``MODULE:FUNCTION``)."""
    module, sep, function = spec.partition(":")
    if not sep or not module or not function:
        raise ValueError(f"--transform expects MODULE:FUNCTION, got {spec!r}")
    namespace = vars(importlib.import_module(module))
    if function not in namespace:
        raise ValueError(f"--transform: module {module!r} has no {function!r}")
    return namespace[function]


def build_solve_nh_binding(
    icon_src: Path,
    icon_build: Path,
    out_dir: Path,
    release: bool = False,
    single_tu: bool = True,
    transform: Callable[[dace.SDFG], None] | None = None,
):
    """Build ``libsolve_nh_fortran.so`` from either the single-TU checkpoint or real source.

    ``transform``, when given, changes the lifted SDFG in place before the binding is
    generated; it must keep the argument arrays' shapes and types.

    The output directory receives the .so, the .mod
    (``solve_nh_dace_bindings.mod``), and the wrapper source.
    """
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    fflags = _RELEASE_FFLAGS if release else _DEBUG_FFLAGS
    cxx_flags = _RELEASE_CXX_FLAGS if release else _DEBUG_CXX_FLAGS

    print(f"[build_icon_solve_nh_libs] ICON source: {icon_src}", flush=True)
    print(f"[build_icon_solve_nh_libs] ICON build:  {icon_build}", flush=True)
    print(f"[build_icon_solve_nh_libs] output dir:  {out_dir}", flush=True)
    print(f"[build_icon_solve_nh_libs] mode:        {'release' if release else 'debug'}", flush=True)
    print(f"[build_icon_solve_nh_libs] SDFG source: {'single-TU' if single_tu else 'real ICON'}", flush=True)

    sdfg_dir = out_dir / "_sdfg_build"
    sdfg_dir.mkdir(parents=True, exist_ok=True)

    wrapper_f90 = out_dir / "solve_nh_icon_wrapper.f90"
    diff_f90 = _DACE_FORTRAN / "tests" / "icon" / "full" / "mo_solve_nh_diff.f90"

    orig_cxx_args = dace.Config.get("compiler", "cpu", "args")
    dace.Config.set("compiler", "cpu", "args", value=" ".join(cxx_flags))
    try:
        if single_tu:
            sdfg = build_solve_nh_sdfg_single_tu(sdfg_dir)
            sdfg.build_folder = str(sdfg_dir / "dacecache")
            # The wrapper reads ICON's own module state (the e2e makes it public, see
            # tests/icon/full/_icon_binding_access.py); no single-TU stub module or object
            # enters the library, so every module symbol resolves to ICON's at link time.
            prelude_sources = [diff_f90]
            extra_sources = [wrapper_f90]
            bind_c_shim = True
        else:
            sdfg = build_solve_nh_sdfg(icon_src.resolve(), icon_build.resolve(), sdfg_dir)
            sdfg.name = "solve_nh"
            sdfg.build_folder = str(sdfg_dir / "dacecache")
            prelude_sources = [diff_f90]
            extra_sources = [wrapper_f90]
            bind_c_shim = False

        if transform is not None:
            transform(sdfg)
            sdfg.validate()

        iface = build_auto_interface(sdfg._fortran_interface_raw, "solve_nh")
        plan = FlattenPlan.from_dict(sdfg._flatten_plan_raw or {})

        wrapper_f90.write_text(render_icon_wrapper())
        icon_incs = tuple(f"-I{d}" for d in _icon_mod_dirs(icon_build))

        lib = build_fortran_library(
            sdfg,
            iface=iface,
            plan=plan,
            out_dir=str(out_dir),
            name="solve_nh",
            prelude_sources=prelude_sources,
            extra_sources=extra_sources,
            bind_c_shim=bind_c_shim,
            flags=(*fflags, *icon_incs),
            downcasts=_POLYMORPHIC_MEMBERS,
        )
    finally:
        dace.Config.set("compiler", "cpu", "args", value=orig_cxx_args)

    print(f"[build_icon_solve_nh_libs] artifact: {lib.so_path}", flush=True)
    return lib


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--icon-src", type=Path, required=True, help="ICON source tree (e.g. tests/icon/full/icon-model).")
    ap.add_argument(
        "--icon-build",
        type=Path,
        required=True,
        help="Build dir of the ICON CONFIGURATION this lib will be linked into.",
    )
    ap.add_argument("--out-dir", type=Path, required=True, help="Where libsolve_nh_fortran.so + .mod files go.")
    ap.add_argument("--release", action="store_true", help="Use -O3 -fno-fast-math -ffp-contract=off instead of -O0.")
    ap.add_argument(
        "--single-tu",
        action="store_true",
        default=True,
        help="Build the SDFG from the pre-merged single-TU checkpoint (default).",
    )
    ap.add_argument("--real-source", action="store_true", help="Build the SDFG from ICON's real mo_solve_nonhydro.f90.")
    ap.add_argument(
        "--transform",
        type=load_transform,
        default=None,
        metavar="MODULE:FUNCTION",
        help="Call FUNCTION(sdfg) from MODULE on the lifted SDFG before the binding is generated.",
    )
    args = ap.parse_args()

    if not shutil.which("gfortran") or not have_flang():
        print("error: need gfortran + an LLVM flang on PATH", file=sys.stderr)
        return 1
    if not (args.icon_build / "Makefile").is_file():
        print(f"error: no ICON build at {args.icon_build} (expected a configured Makefile)", file=sys.stderr)
        return 1

    single_tu = args.single_tu and not args.real_source
    build_solve_nh_binding(
        args.icon_src,
        args.icon_build,
        args.out_dir,
        release=args.release,
        single_tu=single_tu,
        transform=args.transform,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
