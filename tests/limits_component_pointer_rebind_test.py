# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``s%b => a``: a pointer assignment to a component of a module variable.

Every read of ``s%b`` that can run after the assignment, in the kernel or in a callee, must see ``a``, every write must
reach ``a``, and the target ``s%b`` had before must keep its values.  A read that the assignment may not have run
before is refused.
"""

import ctypes

import numpy as np
import pytest

from tests._util import build_sdfg, gfortran_compile_so

_SRC = """
module m_component_rebind
  implicit none
  type solver
    real(8), pointer :: b(:) => null()
  end type
  type(solver) :: s
contains
  subroutine solve(this, y)
    type(solver), intent(inout) :: this
    real(8), intent(inout) :: y
    y = y + this%b(1) + 100.0d0 * this%b(3)
    this%b(2) = 7.0d0
  end subroutine

  subroutine unconditional(a, direct, through)
    real(8), target, intent(inout) :: a(3)
    real(8), intent(out) :: direct, through
    s%b => a
    direct = s%b(1)
    s%b(3) = 9.0d0
    through = 0.0d0
    call solve(s, through)
  end subroutine

  subroutine conditional(c, old, a, y)
    logical, intent(in) :: c
    real(8), target, intent(inout) :: old(3), a(3)
    real(8), intent(out) :: y
    y = 0.0d0
    s%b => old
    if (c) then
      s%b => a
      s%b(1) = 5.0d0
      call solve(s, y)
    end if
    y = y + 1000.0d0 * old(1)
  end subroutine

  subroutine same_condition(c, a, y)
    logical, intent(in) :: c
    real(8), target, intent(inout) :: a(3)
    real(8), intent(out) :: y
    y = 0.0d0
    if (c) s%b => a
    if (c) call solve(s, y)
  end subroutine
{extra}end module
"""

_UNGUARDED = """
  subroutine unguarded(c, a, y)
    logical, intent(in) :: c
    real(8), target, intent(inout) :: a(3)
    real(8), intent(out) :: y
    y = 0.0d0
    if (c) s%b => a
    call solve(s, y)
  end subroutine
"""

_NULLIFIED = """
  subroutine nullified(c, a, y)
    logical, intent(in) :: c
    real(8), target, intent(inout) :: a(3)
    real(8), intent(out) :: y
    y = 0.0d0
    s%b => a
    if (c) nullify(s%b)
    if (associated(s%b)) y = 1.0d0
  end subroutine
"""

_MOD = "m_component_rebind"

# The gfortran reference, called through ctypes: f2py cannot wrap a module that holds a derived-type variable.
_DRIVER = """
subroutine ref_unconditional(a, direct, through) bind(c)
  use iso_c_binding
  use m_component_rebind, only: unconditional
  implicit none
  real(c_double), intent(inout) :: a(3)
  real(c_double), intent(out) :: direct, through
  call unconditional(a, direct, through)
end subroutine

subroutine ref_conditional(c, old, a, y) bind(c)
  use iso_c_binding
  use m_component_rebind, only: conditional
  implicit none
  integer(c_int), value :: c
  real(c_double), intent(inout) :: old(3), a(3)
  real(c_double), intent(out) :: y
  call conditional(c /= 0, old, a, y)
end subroutine

subroutine ref_same_condition(c, a, y) bind(c)
  use iso_c_binding
  use m_component_rebind, only: same_condition
  implicit none
  integer(c_int), value :: c
  real(c_double), intent(inout) :: a(3)
  real(c_double), intent(out) :: y
  call same_condition(c /= 0, a, y)
end subroutine
"""


def _build(tmp_path, kernel, extra=""):
    source = _SRC.replace("{extra}", extra)
    return build_sdfg(source, tmp_path, name=f"component_{kernel}", entry=f"{_MOD}::{kernel}").build()


def _reference(tmp_path):
    source, driver = tmp_path / "ref_module.f90", tmp_path / "ref_driver.f90"
    source.write_text(_SRC.replace("{extra}", ""))
    driver.write_text(_DRIVER)
    gfortran_compile_so(tmp_path / "libref.so", source, driver, mod_dir=tmp_path)
    return ctypes.CDLL(str(tmp_path / "libref.so"))


def _pointer(array):
    return array.ctypes.data_as(ctypes.c_void_p)


def _values():
    return np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])


# Reproducer (never remove): a callee read the target the component had before the assignment,
# passes/RewritePointerAssigns.cpp
def test_unconditional_rebind_read_directly_and_through_a_callee(tmp_path):
    sdfg = _build(tmp_path, "unconditional")
    sdfg.validate()
    a_ref = _values()[1]
    direct_ref, through_ref = np.zeros(1), np.zeros(1)
    _reference(tmp_path).ref_unconditional(_pointer(a_ref), _pointer(direct_ref), _pointer(through_ref))
    a = _values()[1]
    direct, through = np.zeros(1), np.zeros(1)
    sdfg(a=a, direct=direct, through=through)
    np.testing.assert_array_equal(direct, direct_ref)
    np.testing.assert_array_equal(through, through_ref)
    np.testing.assert_array_equal(a, a_ref)


# Reproducer (never remove): the assignment under the condition became a copy into the old target,
# passes/RewritePointerAssigns.cpp
@pytest.mark.parametrize("c", [True, False])
def test_conditional_rebind_leaves_the_old_target_unchanged(tmp_path, c):
    sdfg = _build(tmp_path, "conditional")
    sdfg.validate()
    old_ref, a_ref = _values()
    y_ref = np.zeros(1)
    _reference(tmp_path).ref_conditional(ctypes.c_int(c), _pointer(old_ref), _pointer(a_ref), _pointer(y_ref))
    old, a = _values()
    y = np.zeros(1)
    sdfg(c=np.bool_(c), old=old, a=a, y=y)
    np.testing.assert_array_equal(y, y_ref)
    np.testing.assert_array_equal(old, old_ref)
    np.testing.assert_array_equal(a, a_ref)


@pytest.mark.parametrize("c", [True, False])
def test_read_under_the_condition_of_the_rebind(tmp_path, c):
    sdfg = _build(tmp_path, "same_condition")
    sdfg.validate()
    a_ref = _values()[1]
    y_ref = np.zeros(1)
    _reference(tmp_path).ref_same_condition(ctypes.c_int(c), _pointer(a_ref), _pointer(y_ref))
    a = _values()[1]
    y = np.zeros(1)
    sdfg(c=np.bool_(c), a=a, y=y)
    np.testing.assert_array_equal(y, y_ref)
    np.testing.assert_array_equal(a, a_ref)


# Reproducer (never remove): a read that runs without the assignment saw whatever had been copied,
# passes/RewritePointerAssigns.cpp
def test_read_that_the_rebind_may_not_have_run_before_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match=r"``s%b`` is read \(HLFIR line \d+\) where no one assignment"):
        _build(tmp_path, "unguarded", extra=_UNGUARDED)


def test_association_status_after_a_nullify_of_a_rebound_component_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match=r"``s%b`` is nullified \(HLFIR line \d+\)"):
        _build(tmp_path, "nullified", extra=_NULLIFIED)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
