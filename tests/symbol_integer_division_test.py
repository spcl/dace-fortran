# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fortran integer division assigned to a symbol truncates: QE newdxx's ``numblock = (ngms + 255) / 256`` reached the
interstate edge as ``/``, which DaCe reads as true division (a float bound, one block too many)."""

import tempfile
from pathlib import Path

import numpy as np

from dace_fortran.builder.emit_cfg import truncate_integer_divisions
from tests._util import build_sdfg

SOURCE = """
subroutine main(n, out)
  integer, intent(in) :: n
  double precision, intent(inout) :: out(n)
  integer :: nb, ib
  nb = (n + 3) / 4
  do ib = 1, nb
    out(ib) = out(ib) + 1.0d0
  end do
end subroutine main
"""


def test_only_integer_divisions_truncate():
    assert truncate_integer_divisions("(n + 3) / 4", {"n"}) == "int_floor(n + 3 - FtnMod(n + 3, 4), 4)"
    assert truncate_integer_divisions("(n + 1.0) / 2", {"n"}) == "(n + 1.0) / 2"
    assert truncate_integer_divisions("x / 2", {"n"}) == "x / 2"


def test_a_block_count_truncates(tmp_path: Path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="main").build()
    assignments = [v for e in sdfg.all_interstate_edges() for v in e.data.assignments.values()]
    assert not [v for v in assignments if "/" in v], assignments
    for n in (8, 9):
        out = np.zeros(n)
        sdfg(n=n, out=out)
        np.testing.assert_array_equal(out, [1.0 if i < (n + 3) // 4 else 0.0 for i in range(n)])


if __name__ == "__main__":
    test_only_integer_divisions_truncate()
    with tempfile.TemporaryDirectory() as out_dir:
        test_a_block_count_truncates(Path(out_dir))
