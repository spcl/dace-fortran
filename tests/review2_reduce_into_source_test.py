# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A reduction stored into an element of the array it reduces."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg

CASES = {
    "sum": ("x(1) = sum(x)", [10.0, 2.0, 3.0, 4.0]),
    "maxval": ("x(2) = maxval(x(1:3))", [1.0, 3.0, 3.0, 4.0]),
}


@pytest.mark.parametrize("case", CASES)
def test_reduction_into_its_own_source(tmp_path: Path, case):
    """Reproducer (never remove): source and target were one access node, so the state had a cycle."""
    statement, expected = CASES[case]
    src = f"""
subroutine probe_{case}(x)
  double precision, intent(inout) :: x(4)
  {statement}
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name=f"probe_{case}").build()
    x = np.arange(1.0, 5.0)
    sdfg(x=x)
    assert x.tolist() == expected
