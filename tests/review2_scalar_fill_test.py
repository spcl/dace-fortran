# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A scalar known only at run time fills an array whose declaration states no shape."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg

# target declaration, statement; s = 10 is an argument, so no pass can fold it into a literal
FILLS = {
    "assumed_shape": ("w(:)", "w = s"),
    "assumed_shape_rank2": ("w(:, :)", "w = s"),
    "from_an_allocatable": ("w(4)", "allocate(v(4))\n  v = s\n  w = v"),
}


@pytest.mark.parametrize("case", FILLS)
def test_a_dummy_scalar_fills_the_whole_array(tmp_path: Path, case):
    """Reproducer (never remove): the value was written to the first element only."""
    declaration, statements = FILLS[case]
    src = f"""
subroutine probe_{case}(w, s)
  double precision, intent(inout) :: {declaration}
  double precision, intent(in) :: s
  double precision, allocatable :: v(:)
  {statements}
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name=f"probe_{case}").build()
    w = np.zeros((2, 2) if case == "assumed_shape_rank2" else 4, order="F")
    sdfg(w=w, s=10.0)
    assert (w == 10.0).all()
