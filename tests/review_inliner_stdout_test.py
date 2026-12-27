# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug 37: ``-o -`` printed the builtin stub modules, which shadow the compiler's intrinsic modules."""

from dace_fortran.fparser_inliner import main

SRC = """
subroutine tick()
  use iso_c_binding
  implicit none
  integer(c_int) :: n
  n = 1
end subroutine tick
"""


def test_stdout_output_is_the_text_the_file_output_writes(tmp_path, capsys):
    src = tmp_path / "src.f90"
    src.write_text(SRC)
    assert main(["-i", str(src), "-o", str(tmp_path / "out.f90")]) == 0
    capsys.readouterr()
    assert main(["-i", str(src), "-o", "-"]) == 0
    printed = capsys.readouterr().out
    assert "MODULE iso_c_binding" not in printed
    assert printed.rstrip("\n") == (tmp_path / "out.f90").read_text().rstrip("\n")
