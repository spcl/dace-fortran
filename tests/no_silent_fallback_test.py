# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Input the frontend cannot model is an error that names it, never a default that builds a wrong kernel."""

import tempfile
from pathlib import Path

import pytest

from dace_fortran.llvm_toolchain import intrinsic_modules_path
from tests._util import build_sdfg

RUNTIME_CALL = """
subroutine main(out)
  integer, intent(out) :: out
  out = 1
  call execute_command_line("true")
end subroutine main
"""


def test_an_unknown_runtime_call_is_not_dropped(tmp_path: Path):
    with pytest.raises((NotImplementedError, RuntimeError), match="_FortranAExecuteCommandLine"):
        build_sdfg(RUNTIME_CALL, tmp_path, name="main").build()


def test_a_toolchain_without_intrinsic_modules_names_the_probed_directories(tmp_path: Path):
    flang = tmp_path / "bin" / "flang"
    flang.parent.mkdir()
    flang.touch()

    with pytest.raises(FileNotFoundError, match="include/flang"):
        intrinsic_modules_path(str(flang))


if __name__ == "__main__":
    for test in (
        test_an_unknown_runtime_call_is_not_dropped,
        test_a_toolchain_without_intrinsic_modules_names_the_probed_directories,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            test(Path(tmp))
