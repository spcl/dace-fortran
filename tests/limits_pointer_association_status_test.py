# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``associated(p)`` of a pointer the kernel assigns or nullifies, and ``nullify`` of such a pointer.

The answer is known where the pointer assignment dominates the query or is under the same unchanged condition, and it
follows the right-hand side of ``p => q``.  Where one answer is not certain the kernel is refused.  A ``nullify`` writes
no data: it once zeroed the target.
"""

import ctypes

import numpy as np
import pytest

from tests._util import build_sdfg, gfortran_compile_so

_SRC = """
module m_association
  implicit none
  type holder
    real(8), pointer :: sc(:) => null()
  end type
contains
  subroutine assigned(a, r, c, y)
    real(8), target, intent(inout) :: a(3)
    real(8), pointer, intent(inout) :: r(:)
    logical, intent(in) :: c
    real(8), intent(out) :: y
    real(8), pointer :: q(:), s
    y = 0.0d0
    q => a(2:3)
    s => a(1)
    if (associated(q)) y = 1.0d0
    if (.not. associated(s)) y = y + 10.0d0
    y = y + 100.0d0 * q(1) + 1000.0d0 * s
  end subroutine

  subroutine nullified(a, r, c, y)
    real(8), target, intent(inout) :: a(3)
    real(8), pointer, intent(inout) :: r(:)
    logical, intent(in) :: c
    real(8), intent(out) :: y
    real(8), pointer :: q(:), p(:)
    nullify(q)
    y = 0.0d0
    if (associated(q)) y = 1.0d0
    q => a
    if (associated(q)) y = y + 2.0d0
    y = y + 100.0d0 * q(3)
    nullify(q)
    if (associated(q)) y = y + 4.0d0
    p => q
    if (associated(p)) y = y + 8.0d0
  end subroutine

  subroutine same_condition(a, r, c, y)
    real(8), target, intent(inout) :: a(3)
    real(8), pointer, intent(inout) :: r(:)
    logical, intent(in) :: c
    real(8), intent(out) :: y
    real(8), pointer :: q(:)
    y = 0.0d0
    if (c) q => a
    if (c) then
      if (associated(q)) y = q(2)
    end if
  end subroutine

  subroutine copied(a, r, c, y)
    real(8), target, intent(inout) :: a(3)
    real(8), pointer, intent(inout) :: r(:)
    logical, intent(in) :: c
    real(8), intent(out) :: y
    real(8), pointer :: q(:), p(:), t(:)
    y = 0.0d0
    q => a
    p => q
    if (associated(p)) y = 1.0d0
    t => r
    if (associated(t)) y = y + 2.0d0
  end subroutine

  subroutine allocatable_target(a, r, c, y)
    real(8), target, intent(inout) :: a(3)
    real(8), pointer, intent(inout) :: r(:)
    logical, intent(in) :: c
    real(8), intent(out) :: y
    real(8), allocatable, target :: b(:)
    real(8), pointer :: p(:)
    y = 0.0d0
    if (c) allocate(b(3))
    p => b
    if (associated(p)) y = 1.0d0
  end subroutine

  subroutine component(a, r, c, y)
    real(8), target, intent(inout) :: a(3)
    real(8), pointer, intent(inout) :: r(:)
    logical, intent(in) :: c
    real(8), intent(out) :: y
    type(holder) :: st
    y = 0.0d0
    if (associated(st%sc)) y = 1.0d0
    st%sc => a
    if (associated(st%sc)) y = y + 2.0d0
    y = y + 100.0d0 * st%sc(3)
    nullify(st%sc)
    if (associated(st%sc)) y = y + 4.0d0
  end subroutine

  subroutine in_a_callee(a, r, c, y)
    real(8), target, intent(inout) :: a(3)
    real(8), pointer, intent(inout) :: r(:)
    logical, intent(in) :: c
    real(8), intent(out) :: y
    real(8), pointer :: q(:)
    y = 0.0d0
    nullify(q)
    call ask(q, y)
    q => a
    call ask(q, y)
  end subroutine

  ! Stripped from the kernel as an error helper: its IF stays behind with the message and decides nothing.
  subroutine finish(text)
    character(len=*), intent(in) :: text
  end subroutine

  subroutine stripped_error(a, r, c, y)
    real(8), target, intent(inout) :: a(3)
    real(8), pointer, intent(inout) :: r(:)
    logical, intent(in) :: c
    real(8), intent(out) :: y
    type(holder) :: st
    if (c) st%sc => a
    if (.not. associated(st%sc)) call finish("not initialized")
    y = a(1)
  end subroutine

  subroutine ask(x, y)
    real(8), pointer, intent(in) :: x(:)
    real(8), intent(inout) :: y
    if (associated(x)) y = y + 1.0d0
  end subroutine

  subroutine callers_status(a, r, c, y)
    real(8), target, intent(inout) :: a(3)
    real(8), pointer, intent(inout) :: r(:)
    logical, intent(in) :: c
    real(8), intent(out) :: y
    y = 0.0d0
    if (associated(r)) y = 1.0d0
    r => a
    if (associated(r)) y = y + 2.0d0
    y = y + 100.0d0 * r(1)
  end subroutine
{extra}end module
"""

_KERNELS = (
    "assigned",
    "nullified",
    "same_condition",
    "copied",
    "allocatable_target",
    "component",
    "in_a_callee",
    "callers_status",
    "stripped_error",
)

_WRAPPER = """
subroutine ref_{name}(a, t, c, y) bind(c)
  use iso_c_binding
  use m_association, only: {name}
  implicit none
  real(c_double), intent(inout), target :: a(3), t(3)
  integer(c_int), value :: c
  real(c_double), intent(out) :: y
  real(c_double), pointer :: r(:)
  r => t
  call {name}(a, r, c /= 0, y)
end subroutine
"""

_REFUSED = {
    "condition": (
        """
  subroutine condition(a, c, y)
    real(8), target, intent(inout) :: a(3)
    logical, intent(in) :: c
    real(8), intent(out) :: y
    real(8), pointer :: q(:)
    y = 0.0d0
    if (c) q => a
    if (associated(q)) y = 1.0d0
  end subroutine
""",
        r"``associated\(q\)`` \(HLFIR line \d+\) where no one pointer assignment",
    ),
    "nullified_in_a_loop": (
        """
  subroutine nullified_in_a_loop(a, y)
    real(8), target, intent(inout) :: a(3)
    real(8), intent(out) :: y
    real(8), pointer :: q(:)
    integer :: i
    y = 0.0d0
    nullify(q)
    do i = 1, 3
      if (associated(q)) y = y + 1.0d0
      q => a
    end do
  end subroutine
""",
        r"``q`` is nullified \(HLFIR line \d+\)",
    ),
    "nullified_under_a_condition": (
        """
  subroutine nullified_under_a_condition(a, c, y)
    real(8), target, intent(inout) :: a(3)
    logical, intent(in) :: c
    real(8), intent(out) :: y
    real(8), pointer :: q(:)
    y = 0.0d0
    q => a
    if (c) nullify(q)
    if (associated(q)) y = 1.0d0
  end subroutine
""",
        r"``q`` is nullified \(HLFIR line \d+\)",
    ),
}

_RECORD_ELEMENT = """
module m_record_element
  implicit none
  type cell
    real(8) :: w
  end type
contains
  subroutine k(r, y)
    type(cell), target, intent(inout) :: r(2)
    real(8), intent(out) :: y
    type(cell), pointer :: q
    q => r(2)
    q%w = 7.0d0
    y = q%w
  end subroutine
end module
"""


def _values():
    return np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])


def _pointer(array):
    return array.ctypes.data_as(ctypes.c_void_p)


def _build(tmp_path, kernel, extra=""):
    source = _SRC.replace("{extra}", extra)
    return build_sdfg(source, tmp_path, name=f"association_{kernel}", entry=f"m_association::{kernel}").build()


def _reference(tmp_path, kernel):
    source, driver = tmp_path / "ref_module.f90", tmp_path / "ref_driver.f90"
    source.write_text(_SRC.replace("{extra}", ""))
    driver.write_text(_WRAPPER.format(name=kernel))
    gfortran_compile_so(tmp_path / "libref.so", source, driver, mod_dir=tmp_path)
    return getattr(ctypes.CDLL(str(tmp_path / "libref.so")), f"ref_{kernel}")


# Reproducer (never remove): the status was a free symbol the pointer assignment never set, and ``nullify`` zeroed the
# target, passes/RewritePointerAssigns.cpp
@pytest.mark.parametrize("taken", [True, False])
@pytest.mark.parametrize("kernel", _KERNELS)
def test_the_status_follows_the_pointer_assignment(tmp_path, kernel, taken):
    sdfg = _build(tmp_path, kernel)
    sdfg.validate()
    a_ref, t_ref = _values()
    y_ref = np.zeros(1)
    _reference(tmp_path, kernel)(_pointer(a_ref), _pointer(t_ref), ctypes.c_int(taken), _pointer(y_ref))

    a, t = _values()
    y = np.zeros(1)
    # ``r_allocated`` is the status the caller's ``r`` comes in with: the reference passes it associated with ``t``.
    arguments = {"a": a, "r": t, "c": np.bool_(taken), "y": y, "offset_r_d0": 1, "r_allocated": np.int32(1)}
    sdfg(**{name: value for name, value in arguments.items() if name in sdfg.arglist()})
    # A status the kernel answers itself is not asked of the caller.
    assert kernel in ("copied", "callers_status") or not [name for name in sdfg.arglist() if "allocated" in name]
    np.testing.assert_array_equal(y, y_ref)
    np.testing.assert_array_equal(a, a_ref)
    np.testing.assert_array_equal(t, t_ref)


@pytest.mark.parametrize("kernel", list(_REFUSED))
def test_a_status_with_no_single_answer_is_refused(tmp_path, kernel):
    extra, message = _REFUSED[kernel]
    with pytest.raises(RuntimeError, match=message):
        _build(tmp_path, kernel, extra=extra)


# Reproducer (never remove): the test against a target reached the SDFG builder as an unrendered condition,
# passes/RewritePointerAssigns.cpp
def test_a_status_against_a_target_is_refused_by_name(tmp_path):
    kernel = """
  subroutine against_a_target(a, y)
    real(8), target, intent(inout) :: a(3)
    real(8), intent(out) :: y
    real(8), pointer :: q(:)
    y = 0.0d0
    q => a
    if (associated(q, a)) y = 1.0d0
  end subroutine
"""
    with pytest.raises(RuntimeError, match=r"``associated\(q, \.\.\.\)`` \(HLFIR line \d+\)"):
        _build(tmp_path, "against_a_target", extra=kernel)


# Reproducer (never remove): the build ended in ``KeyError: 'r_w'``, passes/RewritePointerAssigns.cpp
def test_a_pointer_to_an_element_of_an_unsplit_record_array_is_refused_by_name(tmp_path):
    with pytest.raises(RuntimeError, match=r"``q => r\(\.\.\.\)`` points to an element of an array of records"):
        build_sdfg(_RECORD_ELEMENT, tmp_path, name="record_element", entry="m_record_element::k").build()


_RELEASED = """
module m_released
  implicit none
contains
  subroutine always(r, y)
    real(8), pointer :: r(:)
    real(8), intent(out) :: y
    y = 0.0d0
    if (associated(r)) y = 1.0d0
    y = y + 10.0d0 * r(2)
    deallocate(r)
    if (associated(r)) y = y + 100.0d0
  end subroutine
  subroutine if_associated(r, y)
    real(8), pointer :: r(:)
    real(8), intent(out) :: y
    y = 1.0d0 + 10.0d0 * r(2)
    if (associated(r)) deallocate(r)
    if (associated(r)) y = y + 100.0d0
  end subroutine
end module
"""


# Reproducer (never remove): after ``DEALLOCATE(r)`` the kernel still answered what the caller passed,
# passes/RewritePointerAssigns.cpp
@pytest.mark.parametrize("kernel", ["always", "if_associated"])
def test_a_released_pointer_of_the_caller_is_not_associated(tmp_path, kernel):
    sdfg = build_sdfg(_RELEASED, tmp_path, name=f"released_{kernel}", entry=f"m_released::{kernel}").build()
    y = np.zeros(1)
    arguments = {"r": np.array([1.0, 2.0, 3.0]), "y": y, "offset_r_d0": 1, "r_allocated": np.int32(1)}
    sdfg(**{name: value for name, value in arguments.items() if name in sdfg.arglist()})
    assert y[0] == 21.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
