# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A CLASS array on the right of ``d(idx) = src`` is an array, and a derived-type one is refused."""

import pytest

from tests._util import build_sdfg

_SRC = """
module m
  implicit none
  type t
    real(8) :: x
  end type
contains
  subroutine run(src, d, idx)
    class(t), intent(in) :: src(:)
    type(t), intent(inout) :: d(4)
    integer, intent(in) :: idx(2)
    d(idx) = src
  end subroutine
end module
"""


# Reproducer (never remove): a CLASS array source was broadcast as a scalar and failed in emit_tasklet (review, bug 26)
def test_class_array_source_of_a_scatter_is_refused(tmp_path, capfd):
    """Bug 26: the source type peel skipped ``fir.class``."""
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(_SRC, tmp_path, name="run", entry="m::run").build()
    assert "derived-type array source" in capfd.readouterr().err
