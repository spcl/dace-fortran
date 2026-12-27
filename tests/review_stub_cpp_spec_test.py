# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug 1: stubbing a procedure dropped every declaration after the first cpp line of its spec part."""

import subprocess

from dace_fortran.preprocess import merge_used_modules

SRC = """
subroutine sync_patch(a, &
                      b)
  implicit none
#ifdef WITH_COUNTER
  integer :: calls
#endif
  real(8), intent(inout) :: a(4), &
#ifdef UNUSED
                            unused, &
#endif
                            b(4)
  a = b
#ifdef WITH_HALO
  b = 0
#else
  b = 1
#endif
end subroutine sync_patch
"""


def test_stubbed_procedure_keeps_the_declarations_that_follow_a_cpp_line(tmp_path):
    out = tmp_path / "stubbed.F90"
    out.write_text(merge_used_modules(SRC, do_not_emit=["sync_patch"]))
    assert "a = b" not in out.read_text()
    for defines in ([], ["-DWITH_COUNTER", "-DWITH_HALO"]):
        subprocess.check_call(["gfortran", "-fsyntax-only", "-std=f2018", *defines, str(out)], cwd=tmp_path)
