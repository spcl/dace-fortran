# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A recognised BLAS routine with no lowering is refused by name."""

from pathlib import Path

import pytest

from tests._util import build_sdfg


def test_dnrm2_is_refused_by_name(tmp_path: Path):
    """Reproducer (never remove): the call was left out without a word, and only its value failed to render."""
    src = """
subroutine probe_nrm2(x, r)
  double precision, intent(in) :: x(4)
  double precision, intent(inout) :: r
  double precision :: dnrm2
  external dnrm2
  r = dnrm2(4, x, 1)
end subroutine
"""
    with pytest.raises(NotImplementedError, match="'dnrm2'"):
        build_sdfg(src, tmp_path, name="probe_nrm2").build()
