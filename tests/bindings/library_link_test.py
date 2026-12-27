# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A Fortran program links the built library the way ICON does.

ICON links the Fortran library by path, with the library's directory first
on its run path.  A Fortran library file named like the SDFG library
(``lib<sdfg>.so``) then shadows the SDFG library at load time, and the first
kernel call dies with ``undefined symbol: __dace_init_<sdfg>``.
"""

import subprocess
from pathlib import Path

from dace_fortran.bindings import build_fortran_library
from tests._util import build_sdfg

_KERNEL = """
subroutine scale2(n, x)
  use iso_c_binding
  implicit none
  integer(c_int), intent(in)    :: n
  real(c_double), intent(inout) :: x(n)
  integer :: i
  do i = 1, n
     x(i) = x(i) * 2.0_c_double
  end do
end subroutine scale2
"""

_PROGRAM = """
program main
  use iso_c_binding
  use scale2_dace_bindings
  implicit none
  real(c_double) :: x(3) = [1.0_c_double, 2.0_c_double, 3.0_c_double]
  call scale2_dace(3, x)
  call scale2_dace_finalize()
  print '(3f6.1)', x
end program main
"""


def test_program_linked_like_icon_runs_the_kernel(tmp_path: Path):
    """Library name equal to the SDFG name (the default): the program still
    loads the SDFG library and gets the scaled values."""
    sdfg = build_sdfg(_KERNEL, tmp_path / "sdfg", name="scale2", entry="scale2").build()
    sdfg.name = "scale2"  # drop the helper's per-test suffix: the SDFG library is libscale2.so, as ICON's is
    lib_dir = tmp_path / "lib"
    lib = build_fortran_library(sdfg, out_dir=str(lib_dir), name="scale2")
    main_f90 = tmp_path / "main.f90"
    main_f90.write_text(_PROGRAM)
    exe = tmp_path / "main"
    subprocess.check_call(
        [
            "gfortran",
            f"-J{tmp_path}",
            f"-I{lib_dir}",
            str(main_f90),
            "-o",
            str(exe),
            "-Wl,--no-as-needed",
            str(lib.so_path),
            str(lib.sdfg_so),
            f"-Wl,-rpath,{lib_dir}",
            f"-Wl,-rpath,{lib.sdfg_so.parent}",
        ],
        cwd=tmp_path,
    )
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert run.stdout.split() == ["2.0", "4.0", "6.0"]
