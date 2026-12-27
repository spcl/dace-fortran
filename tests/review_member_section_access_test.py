# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A dummy bound to a member section ``conf%fraction(2,:)`` may access part of it."""

import numpy as np
import pytest

from tests._util import build_sdfg

_SRC = """
module m
  implicit none
  type conf_t
    real(8) :: fraction(2, 3)
  end type
contains
  subroutine fill(d)
    real(8), intent(inout) :: d(3)
    {statement}
  end subroutine
  subroutine run(conf)
    type(conf_t), intent(inout) :: conf
    call fill(conf%fraction(2, :))
  end subroutine
end module
"""


# Reproducer (never remove): an element of a member-section dummy failed to build (whole-repo review, bug 32)
@pytest.mark.parametrize(
    ("statement", "row"),
    [("d(2:3) = 7.0d0", [4.0, 7.0, 7.0]), ("d(3) = 7.0d0", [4.0, 5.0, 7.0])],
    ids=["partial_section", "element"],
)
def test_access_through_a_member_section_dummy_writes_only_what_it_names(statement, row, tmp_path):
    """Bug 32: ``hlfir-fold-copy-in-out`` typed every access as the whole section, so an element failed to build."""
    sdfg = build_sdfg(_SRC.format(statement=statement), tmp_path, name="run", entry="m::run").build()
    fraction = np.asfortranarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    sdfg(conf_fraction=fraction)
    np.testing.assert_array_equal(fraction, [[1.0, 2.0, 3.0], row])
