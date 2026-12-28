# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A module variable is not folded to its initialiser in a dummy extent."""

import numpy as np

from tests._util import build_sdfg

SOURCE = """
module m
  implicit none
  integer :: n = 2
contains
  subroutine zero(x)
    real(8), intent(inout) :: x(n)
    x = 0.0d0
  end subroutine
  subroutine run(a)
    real(8), intent(inout) :: a(6)
    n = 4
    call zero(a(2))
  end subroutine
end module
"""


# Reproducer (never remove): RewriteSequenceAssociation took the initialiser 2 of the module variable `n`.
def test_extent_is_the_current_value(tmp_path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="run", entry="m::run").build()
    a = np.ones(6)
    # `n` is a symbol, passed by value: the call returns its new value.
    (n_out,) = sdfg(a=a, n=2)
    np.testing.assert_array_equal(a, [1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    assert n_out[0] == 4
