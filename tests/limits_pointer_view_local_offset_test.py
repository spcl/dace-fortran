# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``p => a`` onto a local array takes its lower bound, a constant: the alias asked for ``offset_a_d0``."""

import numpy as np

from tests._util import build_sdfg

_SRC = """
module m
contains
  subroutine run(y)
    real(8), intent(out) :: y
    real(8), target :: a(3)
    real(8), pointer :: p(:)
    a(1) = 10.0d0
    a(2) = 20.0d0
    a(3) = 30.0d0
    p => a
    y = p(1) + p(3)
  end subroutine
end module
"""


# Reproducer (never remove): the offset of the source became an argument of the SDFG, builder/descriptors.py
def test_whole_array_view_of_a_local_takes_its_lower_bound(tmp_path):
    sdfg = build_sdfg(_SRC, tmp_path, name="pointer_view_local_offset", entry="m::run").build()
    sdfg.validate()
    assert not any(str(symbol).startswith("offset_") for symbol in sdfg.arglist())
    y = np.zeros(1)
    sdfg(y=y)
    assert y[0] == 40.0
