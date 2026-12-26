# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: ``parse_files`` erased a module global's definition when an earlier file only declared it."""

import subprocess
from pathlib import Path

import numpy as np

from dace_fortran.builder import SDFGBuilder
from tests._util import flang_binary

MODULE = """
module review_tables
  implicit none
  real(8), parameter :: table(3) = [10d0, 20d0, 30d0]
end module
"""

USER = """
subroutine pick(i, x)
  use review_tables
  implicit none
  integer, intent(in) :: i
  real(8), intent(out) :: x(1)
  x(1) = table(i)
end subroutine
"""


def hlfir(src: str, out: Path) -> str:
    source = out.with_suffix(".f90")
    source.write_text(src)
    subprocess.check_call([flang_binary(), "-fc1", "-emit-hlfir", source.name, "-o", out.name], cwd=out.parent)
    return str(out)


# Reproducer (never remove): parse_files dropped a module global's initial data, bridge/bridge.cpp
def test_module_parameter_keeps_its_values_when_its_user_is_parsed_first(tmp_path: Path):
    module = hlfir(MODULE, tmp_path / "tables.hlfir")
    user = hlfir(USER, tmp_path / "pick.hlfir")
    sdfg = SDFGBuilder.from_files([user, module], entry="pick").build()
    x = np.zeros(1)
    sdfg(i=2, x=x)
    assert x[0] == 20.0
