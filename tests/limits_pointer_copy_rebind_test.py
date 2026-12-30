# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``p => q`` and ``p => s%w`` with a pointer on the right: ``p`` shares the target, it takes no copy of it.

A write through ``p`` must reach the array behind the right-hand pointer, and a read through ``p`` must see it.  Where
the reads of ``p`` cannot use the right-hand pointer's association, the pointer assignment is refused.
"""

import ctypes

import numpy as np
import pytest

from dace_fortran.bindings import OriginalInterface, emit_bindings
from dace_fortran.bindings.flatten_plan import FlattenPlan
from dace_fortran.bindings.frozen_signature import get_frozen_signature
from tests._util import build_sdfg, gfortran_compile_so

_SRC = """
module m_pointer_copy
  implicit none
  type state
    real(8), pointer :: rhs(:) => null()
    real(8), pointer :: two(:,:) => null()
    real(8), pointer :: sc => null()
  end type
  type(state) :: s
contains
  subroutine through(st, y)
    type(state), intent(inout) :: st
    real(8), intent(out) :: y
    real(8), pointer :: p(:)
    p => st%rhs
    p(2) = 7.0d0
    y = p(1)
  end subroutine

  subroutine member(a, b, m, k, y)
    real(8), target, intent(inout) :: a(3), b(3), m(3, 2)
    integer, intent(in) :: k
    real(8), intent(out) :: y
    type(state) :: st
    real(8), pointer :: p(:)
    st%rhs => a
    p => st%rhs
    p(2) = 7.0d0
    y = p(1) + 100.0d0 * st%rhs(2)
  end subroutine

  subroutine module_member(a, b, m, k, y)
    real(8), target, intent(inout) :: a(3), b(3), m(3, 2)
    integer, intent(in) :: k
    real(8), intent(out) :: y
    real(8), pointer :: p(:)
    s%rhs => a
    p => s%rhs
    p(2) = 7.0d0
    y = p(1) + 100.0d0 * s%rhs(2)
  end subroutine

  subroutine variable(a, b, m, k, y)
    real(8), target, intent(inout) :: a(3), b(3), m(3, 2)
    integer, intent(in) :: k
    real(8), intent(out) :: y
    real(8), pointer :: p(:), q(:)
    p => a
    q => p
    q(2) = 7.0d0
    y = q(1) + 100.0d0 * p(2)
  end subroutine

  subroutine section(a, b, m, k, y)
    real(8), target, intent(inout) :: a(3), b(3), m(3, 2)
    integer, intent(in) :: k
    real(8), intent(out) :: y
    type(state) :: st
    real(8), pointer :: p(:)
    st%two => m
    p => st%two(:, k)
    p(2) = 7.0d0
    y = p(1) + 100.0d0 * st%two(2, k)
  end subroutine

  subroutine section_of_copy(a, b, m, k, y)
    real(8), target, intent(inout) :: a(3), b(3), m(3, 2)
    integer, intent(in) :: k
    real(8), intent(out) :: y
    type(state) :: st
    real(8), pointer :: p(:), q(:, :)
    st%two => m
    q => st%two
    p => q(:, k)
    p(2) = 7.0d0
    y = p(1) + 100.0d0 * m(2, k)
  end subroutine

  subroutine in_a_callee(a, b, m, k, y)
    real(8), target, intent(inout) :: a(3), b(3), m(3, 2)
    integer, intent(in) :: k
    real(8), intent(out) :: y
    type(state) :: st
    st%rhs => a
    call through(st, y)
    y = y + 100.0d0 * st%rhs(2)
  end subroutine

  subroutine twice(a, b, m, k, y)
    real(8), target, intent(inout) :: a(3), b(3), m(3, 2)
    integer, intent(in) :: k
    real(8), intent(out) :: y
    type(state) :: st, other
    real(8), pointer :: p(:)
    st%rhs => a
    other%rhs => b
    p => st%rhs
    p => other%rhs
    p(2) = 7.0d0
    y = p(1) + 100.0d0 * b(2)
  end subroutine

  subroutine scalar(a, b, m, k, y)
    real(8), target, intent(inout) :: a(3), b(3), m(3, 2)
    integer, intent(in) :: k
    real(8), intent(out) :: y
    type(state) :: st
    real(8), target :: x
    real(8), pointer :: p
    x = a(1)
    st%sc => x
    p => st%sc
    p = 7.0d0
    y = p + 100.0d0 * x
    a(3) = x
  end subroutine
{extra}end module
"""

_KERNELS = (
    "member",
    "module_member",
    "variable",
    "section",
    "section_of_copy",
    "in_a_callee",
    "twice",
    "scalar",
)

_WRAPPER = """
subroutine ref_{name}(a, b, m, k, y) bind(c)
  use iso_c_binding
  use m_pointer_copy, only: {name}
  implicit none
  real(c_double), intent(inout) :: a(3), b(3), m(3, 2)
  integer(c_int), value :: k
  real(c_double), intent(out) :: y
  call {name}(a, b, m, int(k), y)
end subroutine
"""

_REFUSED = {
    "source_reassigned": (
        """
  subroutine source_reassigned(a, b, y)
    real(8), target, intent(inout) :: a(3), b(3)
    real(8), intent(out) :: y
    real(8), pointer :: p(:), q(:)
    q => a
    p => q
    q => b
    p(2) = 7.0d0
    y = p(1) + q(1)
  end subroutine
""",
        r"``q`` is assigned again",
    ),
    "nullified": (
        """
  subroutine nullified(c, a, y)
    logical, intent(in) :: c
    real(8), target, intent(inout) :: a(3)
    real(8), intent(out) :: y
    type(state) :: st
    real(8), pointer :: p(:)
    st%rhs => a
    p => st%rhs
    y = p(1)
    if (c) nullify(p)
    if (associated(p)) y = 1.0d0
  end subroutine
""",
        r"``p`` is nullified",
    ),
    "passed_on": (
        """
  subroutine passed_on(a, y)
    real(8), target, intent(inout) :: a(3)
    real(8), intent(out) :: y
    type(state) :: st
    real(8), pointer :: p(:)
    interface
      subroutine opaque(x)
        real(8), pointer :: x(:)
      end subroutine
    end interface
    st%rhs => a
    p => st%rhs
    call opaque(p)
    y = p(1)
  end subroutine
""",
        r"``p`` itself is passed on",
    ),
}


def _values():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([10.0, 20.0, 30.0])
    m = np.arange(1.0, 7.0).reshape(3, 2, order="F").copy(order="F")  # plain DaCe refuses a view
    return a, b, m


def _pointer(array):
    return array.ctypes.data_as(ctypes.c_void_p)


def _build(tmp_path, kernel, extra=""):
    source = _SRC.replace("{extra}", extra)
    return build_sdfg(source, tmp_path, name=f"copy_{kernel}", entry=f"m_pointer_copy::{kernel}").build()


def _reference(tmp_path, kernel):
    source, driver = tmp_path / "ref_module.f90", tmp_path / "ref_driver.f90"
    source.write_text(_SRC.replace("{extra}", ""))
    driver.write_text(_WRAPPER.format(name=kernel))
    gfortran_compile_so(tmp_path / "libref.so", source, driver, mod_dir=tmp_path)
    return getattr(ctypes.CDLL(str(tmp_path / "libref.so")), f"ref_{kernel}")


# Reproducer (never remove): the pointer assignment became a copy and writes through ``p`` were lost,
# passes/RewritePointerAssigns.cpp
@pytest.mark.parametrize("kernel", _KERNELS)
def test_reads_and_writes_reach_the_target_of_the_right_hand_pointer(tmp_path, kernel):
    sdfg = _build(tmp_path, kernel)
    sdfg.validate()
    a_ref, b_ref, m_ref = _values()
    y_ref = np.zeros(1)
    reference = _reference(tmp_path, kernel)
    reference(_pointer(a_ref), _pointer(b_ref), _pointer(m_ref), ctypes.c_int(2), _pointer(y_ref))

    a, b, m = _values()
    y = np.zeros(1)
    arguments = {"a": a, "b": b, "m": m, "k": np.int32(2), "y": y}
    sdfg(**{name: value for name, value in arguments.items() if name in sdfg.arglist()})
    np.testing.assert_array_equal(y, y_ref)
    np.testing.assert_array_equal(a, a_ref)
    np.testing.assert_array_equal(b, b_ref)
    np.testing.assert_array_equal(m, m_ref)


@pytest.mark.parametrize("kernel", list(_REFUSED))
def test_an_assignment_that_would_need_a_copy_is_refused(tmp_path, kernel):
    extra, message = _REFUSED[kernel]
    with pytest.raises(RuntimeError, match=message):
        _build(tmp_path, kernel, extra=extra)


_CALLERS_POINTER = """
  subroutine callers_pointer(a, p, y)
    real(8), target, intent(inout) :: a(3)
    real(8), pointer, intent(out) :: p(:)
    real(8), intent(out) :: y
    type(state) :: st
    st%rhs => a
    p => st%rhs
    y = p(1)
  end subroutine
"""


# Reproducer (never remove): the caller's pointer got a copy of the data and no association,
# passes/RewritePointerAssigns.cpp
def test_bindings_are_refused_when_the_callers_pointer_takes_another_pointers_target(tmp_path):
    frozen = get_frozen_signature(_build(tmp_path, "callers_pointer", extra=_CALLERS_POINTER))
    with pytest.raises(ValueError, match="the pointer 'p' is not handed back"):
        emit_bindings(
            frozen, OriginalInterface(entry="callers_pointer", args=()), FlattenPlan(entries=()), tmp_path / "b.f90"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
