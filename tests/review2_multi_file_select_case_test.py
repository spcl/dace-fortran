# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The multi-file pipeline lowers SELECT CASE."""

import numpy as np

from dace_fortran.builder import SDFGBuilder
from tests._util import compile_to_hlfir

SOURCE = """
module m
contains
  subroutine pick(k, y)
    integer, intent(in) :: k
    real(8), intent(out) :: y(1)
    select case (k)
    case (1)
      y(1) = 1
    case default
      y(1) = 2
    end select
  end subroutine
  subroutine run(k, y)
    integer, intent(in) :: k
    real(8), intent(out) :: y(1)
    call pick(k, y)
  end subroutine
end module
"""


# Reproducer (never remove): MULTI_FILE_PIPELINE had no hlfir-lower-fir-select-case, so lift-cf-to-scf failed.
def test_select_case_through_from_files(tmp_path):
    hlfir = compile_to_hlfir(SOURCE, tmp_path, name="run")
    sdfg = SDFGBuilder.from_files([str(hlfir)], entry="m::run").build()
    y = np.zeros(1)
    sdfg(k=np.int32(1), y=y)
    assert y[0] == 1.0
