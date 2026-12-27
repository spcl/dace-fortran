# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug: a second build into the same ``out_dir`` took the module from the previous build's merged source."""

from pathlib import Path

import numpy as np

from dace_fortran.build import build_sdfg_from_files

ROOT_SOURCE = """
subroutine kern(x)
  use vel_mod
  real(8), intent(out) :: x(1)
  call vel(x)
end subroutine kern
"""

MODULE_SOURCE = """
module vel_mod
contains
  subroutine vel(x)
    real(8), intent(out) :: x(1)
    x = {value}
  end subroutine vel
end module vel_mod
"""


# Reproducer (never remove): the written source was indexed as a module source, preprocess.read_sources
def test_rebuild_into_the_same_out_dir_reads_the_new_module(tmp_path: Path):
    (tmp_path / "kern.f90").write_text(ROOT_SOURCE)
    for name, value in (("first", 1), ("second", 2)):
        (tmp_path / "vel_mod.f90").write_text(MODULE_SOURCE.format(value=f"{value}d0"))
        files = [tmp_path / "kern.f90", tmp_path / "vel_mod.f90"]
        sdfg = build_sdfg_from_files(files, entry="kern", name=name, out_dir=tmp_path / "build")
        x = np.zeros(1)
        sdfg(x=x)
        assert x[0] == value
