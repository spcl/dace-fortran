# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``ddot`` of complex vectors over twice as many reals (the gamma-point norm of QE)."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg

# cx = [1+2j, 3+4j, 5+6j]
CALLS = {
    "whole_vector": ("ddot(2 * n, cx, 1, cx, 1)", 91.0),
    "from_an_element": ("ddot(4, cx(2), 1, cx(2), 1)", 86.0),
    "with_a_real_vector": ("ddot(2 * n, cx, 1, y, 1)", 91.0),
}


def source(name: str, call: str) -> str:
    return f"""
subroutine probe_{name}(n, cx, y, r)
  integer, intent(in) :: n
  complex(8), intent(in) :: cx(n)
  real(8), intent(in) :: y(6)
  real(8), intent(inout) :: r(1)
  real(8), external :: ddot
  r(1) = {call}
end subroutine
"""


@pytest.mark.parametrize("case", CALLS)
def test_ddot_reads_a_complex_vector_as_reals(tmp_path: Path, case):
    """Reproducer (never remove): the reals were written into complex elements and the build failed to compile."""
    call, expected = CALLS[case]
    sdfg = build_sdfg(source(case, call), tmp_path, name=f"probe_{case}").build()
    cx, y, r = np.array([1 + 2j, 3 + 4j, 5 + 6j]), np.arange(1.0, 7.0), np.zeros(1)
    sdfg(n=3, cx=cx, y=y, r=r)
    assert r[0] == expected


def test_ddot_of_every_other_complex_element_is_refused(tmp_path: Path):
    """An increment on a complex array would skip between real parts, which no view of it expresses."""
    with pytest.raises(NotImplementedError, match="'cx' is read as reals"):
        build_sdfg(source("strided", "ddot(n, cx, 2, cx, 2)"), tmp_path, name="probe_strided").build()
