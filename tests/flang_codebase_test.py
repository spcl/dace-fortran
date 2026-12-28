# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for :mod:`dace_fortran.flang_codebase`. Headline test exercises
``extract_make_compile_args`` + ``prepare_flang_translation_unit`` end-to-end against
ICON's real ``mo_velocity_advection.f90``, asserting the merged TU lowers to HLFIR
cleanly under flang. Skipped if no ICON checkout, flang, or OpenMPI.
"""

import os
import subprocess
import tempfile
from pathlib import Path

import pytest

import dace_fortran
from dace_fortran.flang_codebase import (
    FLANG_BUG_PATCHES,
    LIBRARY_STUBS,
    extract_make_compile_args,
    mpi_stub_source,
    patch_mpi_sizeof,
    prepare_flang_translation_unit,
)
from tests._util import flang_binary

# ICON source: in-repo submodule by default, override with ICON_SRC. Build dir is owned
# by the icon_build fixture (root conftest.py), built into TMP storage on demand.
_ICON_SRC = Path(os.environ.get("ICON_SRC", str(Path(__file__).resolve().parent / "icon" / "full" / "icon-model")))
_VELOCITY_SRC = _ICON_SRC / "src" / "atm_dyn_iconam" / "mo_velocity_advection.f90"
_VELOCITY_BAK = _VELOCITY_SRC.with_suffix(".f90.bak")

_CACHE_DIR = Path(os.environ.get("DACE_FORTRAN_CACHE", str(Path(tempfile.gettempdir()) / "dace-fortran-cache")))

# Prefer a pristine .bak if a developer left one; else the submodule's own source.
_VELOCITY_REF = _VELOCITY_BAK if _VELOCITY_BAK.is_file() else _VELOCITY_SRC

# icon_build session fixture (root conftest.py) configures+builds ICON on demand;
# no .mod tree required upfront here.

# ---------------------------------------------------------------------------
# Stand-alone tests for the individual helpers.
# ---------------------------------------------------------------------------


def test_library_stubs_registry_keys():
    """Every built-in library stub name should resolve to a
    :class:`LibraryStub` with ``source`` and ``flags`` callables."""
    assert set(LIBRARY_STUBS) >= {"mpi", "netcdf"}
    for stub in LIBRARY_STUBS.values():
        assert callable(stub.source)
        assert callable(stub.flags)


def test_flang_bug_patches_registry_keys():
    """The patch registry exposes at least the safe default."""
    assert "mpi_sizeof" in FLANG_BUG_PATCHES


def test_mpi_stub_source_and_flags():
    """The MPI stub source is plain Fortran and the include flag
    points at a directory containing ``mpif-config.h``."""
    src = mpi_stub_source()
    assert "MODULE mpi" in src
    assert "INCLUDE 'mpif-config.h'" in src
    inc_flag = LIBRARY_STUBS["mpi"].flags()[0]
    assert inc_flag.startswith("-I")
    assert (Path(inc_flag[2:]) / "mpif-config.h").is_file()


# Reproducer (never remove): patch_mpi_sizeof guessed 4 or 8 bytes from the argument's name
def test_patch_mpi_sizeof_takes_the_size_from_the_declared_type(tmp_path):
    """The patched call gives the byte size of one element, whatever the argument is called."""
    source = """
program p
  implicit none
  integer :: n
  real(8) :: rsp(3)
  integer :: sz(2), err
  CALL MPI_SIZEOF(n, sz, err)
  print *, sz(1), err
  CALL MPI_SIZEOF(rsp, sz, err)
  print *, sz(1), err
end program p
"""
    patched = tmp_path / "p.F90"
    patched.write_text(patch_mpi_sizeof(source))
    assert "CALL MPI_SIZEOF" not in patched.read_text()
    subprocess.check_call(["gfortran", str(patched), "-o", "a.out"], cwd=tmp_path)
    out = subprocess.check_output([str(tmp_path / "a.out")], text=True).split()
    assert out == ["4", "0", "8", "0"]


def test_patch_mpi_sizeof_noop_on_unrelated_source():
    """The patch leaves any non-matching code untouched."""
    src = "    CALL some_other_proc(a, b, c)\n    x = y + 1\n"
    assert patch_mpi_sizeof(src) == src


def test_prepare_translation_unit_rejects_unknown_stub():
    """Asking for an unregistered library stub is a programming error."""
    with pytest.raises(KeyError, match="not_a_real_stub"):
        prepare_flang_translation_unit("module m; end module", library_stubs=["not_a_real_stub"])


def test_prepare_translation_unit_rejects_unknown_patch():
    """Asking for an unregistered patch is also a programming error."""
    with pytest.raises(KeyError, match="bogus_patch"):
        prepare_flang_translation_unit("module m; end module", patches=["bogus_patch"])


# ---------------------------------------------------------------------------
# End-to-end ICON integration -- the real proof.
# ---------------------------------------------------------------------------


def test_extract_make_compile_args_takes_the_compile_line_not_the_preprocessor_line(tmp_path: Path) -> None:
    """A ``-cpp`` preprocessing line also names the source; only the line with the ``-c`` flag is the compile line."""
    (tmp_path / "Makefile").write_text(
        "mo_x.o:\n\tgfortran -cpp -E -DSKIP=1 mo_x.f90 -o mo_x.i\n\tgfortran -c -DKEEP=1 -Iinc mo_x.f90 -o mo_x.o\n"
    )
    args = extract_make_compile_args(tmp_path, "mo_x.o")
    assert args["defines"] == ["KEEP=1"]
    assert args["include_dirs"] == [Path("inc")]
    assert args["source"] == Path("mo_x.f90")


def test_extract_make_compile_args_for_icon_velocity(icon_build):
    """``make -n`` against an ICON build dir yields the same ``-D``/``-I`` set ICON's own
    gfortran uses for the velocity object; ``icon_build`` fixture builds ICON on demand."""
    args = extract_make_compile_args(makefile_dir=icon_build, target="src/atm_dyn_iconam/mo_velocity_advection.o")
    # ICON's recognisable feature-disable defines.
    assert "__ICON__" in args["defines"]
    assert "__NO_JSBACH__" in args["defines"]
    assert "__NO_RAGNAROK__" in args["defines"]
    assert args["source"].name == "mo_velocity_advection.f90"
    # The build's own include layout includes ``src/include``.
    src_include = _ICON_SRC / "src/include"
    assert src_include in args["include_dirs"]


def test_prepare_translation_unit_flang_clean_on_icon_velocity(tmp_path: Path, icon_build):
    """Compose a TU for ICON's real mo_velocity_advection.f90 and verify flang lowers it
    to HLFIR with zero errors -- pins the entire merge+stubs+patches+defines recipe as a gate."""
    args = extract_make_compile_args(makefile_dir=icon_build, target="src/atm_dyn_iconam/mo_velocity_advection.o")
    entry = _VELOCITY_REF.read_text()
    tu, flang_flags = prepare_flang_translation_unit(
        entry,
        search_dirs=[
            _ICON_SRC / "src",
            _ICON_SRC / "externals/fortran-support/src",
            _ICON_SRC / "externals/mtime/src",
            _ICON_SRC / "externals/iconmath/src",
            _ICON_SRC / "externals/cdi/src",
            _ICON_SRC / "externals/memman/src/bindings/fortran",
            _ICON_SRC / "support",
        ],
        library_stubs=["mpi", "netcdf"],
        patches=["mpi_sizeof"],
        defines=args["defines"] + ["NO_MPI_CHOICE_ARG"],
        include_dirs=[_ICON_SRC / "src/include"],
        cache_dir=_CACHE_DIR,
    )
    tu_path = tmp_path / "velocity_merged.F90"
    tu_path.write_text(tu)
    hlfir_path = tmp_path / "velocity.hlfir"

    # cwd=tmp_path avoids a stale .mod in the repo root (a prior flang run can leak
    # iso_c_binding.mod there, which flang then rejects).
    result = subprocess.run(
        [
            flang_binary(),
            "-fc1",
            "-cpp",
            "-U_OPENMP",
            "-U_OPENACC",
            *flang_flags,
            "-emit-hlfir",
            str(tu_path),
            "-o",
            str(hlfir_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
    )
    err_lines = [ln for ln in result.stderr.splitlines() if "error:" in ln]
    assert not err_lines, f"flang reported {len(err_lines)} error(s); first 5:\n" + "\n".join(err_lines[:5])
    assert hlfir_path.is_file()
    # 753 MB empirically; >100 MB just confirms the full closure lowered (no premature truncation).
    assert hlfir_path.stat().st_size > 100 * 1024 * 1024


def test_concurrent_netcdf_vendoring_publishes_one_complete_tree(tmp_path: Path, monkeypatch):
    """xdist workers vendor netcdf-fortran into one cache at once: none may read another's half-written tarball."""
    import tarfile
    import threading

    import dace_fortran.flang_codebase as fc

    version = "0.0.0"
    src = tmp_path / "src" / f"netcdf-fortran-{version}" / "fortran"
    src.mkdir(parents=True)
    (src / "netcdf4.F90").write_text("module netcdf\nend module netcdf\n")
    tarball = tmp_path / "netcdf-fortran.tar.gz"
    with tarfile.open(tarball, "w:gz") as t:
        t.add(src.parent, arcname=src.parent.name)
    monkeypatch.setattr(fc, "_NETCDF_FORTRAN_URL", tarball.as_uri().replace(version, "{version}"))

    cache = tmp_path / "cache"
    results: list[Path] = []
    errors: list[BaseException] = []

    def vendor() -> None:
        try:
            results.append(fc.vendor_netcdf_fortran(cache, version))
        except BaseException as e:
            errors.append(e)

    workers = [threading.Thread(target=vendor) for _ in range(8)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    assert not errors, errors
    assert {r.resolve() for r in results} == {(cache / f"netcdf-fortran-{version}" / "fortran").resolve()}
    assert (results[0] / "netcdf4.F90").is_file()
    assert sorted(p.name for p in cache.iterdir()) == [f"netcdf-fortran-{version}"]


def test_lazy_import_surface():
    """The headline helpers are re-exported from the package root for
    the documented ``import dace_fortran; dace_fortran.foo`` use."""
    assert callable(dace_fortran.prepare_flang_translation_unit)
    assert callable(dace_fortran.extract_make_compile_args)
    assert callable(dace_fortran.vendor_netcdf_fortran)
    assert callable(dace_fortran.mpi_stub_source)
    assert "mpi" in dace_fortran.LIBRARY_STUBS
    assert "mpi_sizeof" in dace_fortran.FLANG_BUG_PATCHES


if __name__ == "__main__":
    from tests.icon.full._icon_build import default_build_dir, ensure_icon_built

    icon = ensure_icon_built(_ICON_SRC, default_build_dir())
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        test_library_stubs_registry_keys()
        test_flang_bug_patches_registry_keys()
        test_mpi_stub_source_and_flags()
        test_patch_mpi_sizeof_takes_the_size_from_the_declared_type(Path(tempfile.mkdtemp(dir=tmp)))
        test_patch_mpi_sizeof_noop_on_unrelated_source()
        test_prepare_translation_unit_rejects_unknown_stub()
        test_prepare_translation_unit_rejects_unknown_patch()
        test_extract_make_compile_args_for_icon_velocity(icon)
        test_prepare_translation_unit_flang_clean_on_icon_velocity(Path(tempfile.mkdtemp(dir=tmp)), icon)
        test_concurrent_netcdf_vendoring_publishes_one_complete_tree(Path(tempfile.mkdtemp(dir=tmp)), mp)
        test_lazy_import_surface()
