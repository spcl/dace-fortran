# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``hlfir-rewrite-pointer-assigns`` lowers a pointer as one target.  A read that may see an earlier target must be
refused, however the read or the rebind is nested."""

import pytest

from tests._util import build_sdfg

_READ_IN_CALLEE = """
module m
  implicit none
contains
  subroutine first(q, r)
    real(8), pointer, intent(in) :: q(:)
    real(8), intent(out) :: r
    r = q(1)
  end subroutine
  subroutine run(y)
    real(8), intent(out) :: y(2)
    real(8), target :: a(3), b(3)
    real(8), pointer :: p(:)
    a = 1.0d0
    b = 2.0d0
    p => a
    call first(p, y(1))
    p => b
    y(2) = p(1)
  end subroutine
end module
"""

_REBIND_IN_BRANCH = """
module m
  implicit none
contains
  subroutine run(c, y)
    logical, intent(in) :: c
    real(8), intent(out) :: y
    real(8), target :: a(3), b(3)
    real(8), pointer :: p(:)
    a = 1.0d0
    b = 2.0d0
    p => a
    if (c) p => b
    y = p(1)
  end subroutine
end module
"""


def _assert_refused(source, tmp_path, capfd):
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(source, tmp_path, name="run", entry="m::run").build()
    assert "read between two rebind sites" in capfd.readouterr().err


# Reproducer (never remove): a read through an inlined pointer dummy saw the later target (whole-repo review, bug 24)
def test_read_through_a_callee_pointer_dummy_between_rebinds_is_refused(tmp_path, capfd):
    """Bug 24: the interleaved-rebind check did not see loads through the inlined alias."""
    _assert_refused(_READ_IN_CALLEE, tmp_path, capfd)


# Reproducer (never remove): a rebind inside an IF was ordered before the outer one (whole-repo review, bug 29)
def test_conditional_second_rebind_is_refused(tmp_path, capfd):
    """Bug 29: rebinds in different blocks were sorted with ``isBeforeInBlock``."""
    _assert_refused(_REBIND_IN_BRANCH, tmp_path, capfd)
