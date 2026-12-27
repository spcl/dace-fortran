# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``IF (c) p => a``: a pointer assignment that not every later read runs through.

With ``c = .false.`` the reads must see the caller's association (``[1, 2, 3]``), with ``c = .true.`` they must see
``a``.  Neither array may be written: ``hlfir-rewrite-pointer-assigns`` once copied ``a`` into the caller's array.
"""

import numpy as np
import pytest

from dace_fortran.bindings import OriginalInterface, emit_bindings
from dace_fortran.bindings.flatten_plan import FlattenPlan
from dace_fortran.bindings.frozen_signature import get_frozen_signature
from tests._util import build_sdfg

_SRC = """
module m
contains
  subroutine run(p, c, y, seen)
    real(8), pointer, intent(inout) :: p(:)
    logical, intent(in) :: c
    real(8), intent(out) :: y, seen(3)
    real(8), target :: a(3)
    a(1) = 10.0d0
    a(2) = 20.0d0
    a(3) = 30.0d0
    if (c) p => a
{write}
    y = p(1) + p(2)
    seen = a
  end subroutine
end module
"""


def _build(tmp_path, write=""):
    return build_sdfg(_SRC.format(write=write), tmp_path, name="cond_rebind", entry="m::run").build()


def _run(tmp_path, c):
    sdfg = _build(tmp_path)
    sdfg.validate()
    pv = np.asfortranarray(np.array([1.0, 2.0, 3.0]))
    y = np.zeros(1)
    seen = np.zeros(3, order="F")
    # The incoming pointer association is p(1:3); conditional rebinding cannot make its caller bound known statically.
    sdfg(p=pv, c=np.bool_(c), y=y, seen=seen, offset_p_d0=1)
    # Neither target is written: not the caller's array behind p, not a.
    np.testing.assert_array_equal(pv, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(seen, [10.0, 20.0, 30.0])
    return float(y[0])


def test_conditional_rebind_taken_branch(tmp_path):
    """Rebind taken: reads see the rebind target."""
    assert _run(tmp_path, True) == 30.0


def test_conditional_rebind_untaken_branch(tmp_path):
    """Rebind not taken: reads still see the caller's association."""
    assert _run(tmp_path, False) == 3.0


# Reproducer (never remove): the caller's association was not updated and nothing said so,
# passes/RewritePointerAssigns.cpp
def test_bindings_are_refused_for_a_conditional_rebind_of_the_callers_pointer(tmp_path):
    frozen = get_frozen_signature(_build(tmp_path))
    with pytest.raises(ValueError, match="'p' is associated under a condition"):
        emit_bindings(frozen, OriginalInterface(entry="run", args=()), FlattenPlan(entries=()), tmp_path / "run.f90")


# Reproducer (never remove): a write through a conditionally rebound pointer, passes/RewritePointerAssigns.cpp
def test_write_through_a_conditionally_rebound_pointer_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="``p`` is assigned through"):
        _build(tmp_path, write="    p(1) = 0.0d0")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
