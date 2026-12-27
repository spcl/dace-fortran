# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An element of an array member can start an explicit-shape dummy."""

import numpy as np

from tests._util import build_sdfg

SOURCE = """
module m
  type t
    real(8) :: v(6)
  end type
contains
  subroutine f(x, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: x(n)
    x(1) = x(1) + 100.0d0
    x(2) = x(2) + 200.0d0
  end subroutine
  subroutine run(s)
    type(t), intent(inout) :: s
    call f(s%v(3), 2)
  end subroutine
end module
"""


# Reproducer (never remove): the section built by RewriteSequenceAssociation dropped the component, so the pipeline
# failed with "'hlfir.designate' op indices number must match memref rank".
def test_member_element_actual(tmp_path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="run", entry="m::run").build()
    v = np.arange(1.0, 7.0)
    sdfg(s_v=v)
    np.testing.assert_array_equal(v, [1.0, 2.0, 103.0, 204.0, 5.0, 6.0])
