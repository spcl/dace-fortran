# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``nullify(p)`` and ``p => null()`` write no data, and an ``ALLOCATE`` that would is refused.

The kernel's own pointers, their inlined callees' dummies and the pointers of the caller, variables and components alike.
A caller's pointer keeps the association it came in with: a new association is not handed back.  The ``ALLOCATE`` of a
pointer is dropped from the SDFG, so what follows it reaches the target the pointer has: a caller's pointer is only
allocated under ``.NOT. ASSOCIATED``, and then takes the buffer the caller passes.
"""

import ctypes

import numpy as np
import pytest

from tests._util import build_sdfg, gfortran_compile_so

_SRC = """
module m_nullify
  implicit none
  type holder
    real(8), pointer :: b(:) => null()
  end type
contains
  subroutine variable(a, p, s, c, y)
    real(8), target, intent(inout) :: a(3)
    real(8), pointer, intent(inout) :: p(:)
    type(holder), intent(inout) :: s
    logical, intent(in) :: c
    real(8), intent(out) :: y
    real(8), pointer :: q(:)
    q => a
    y = q(1)
    nullify(q)
  end subroutine

  subroutine component(a, p, s, c, y)
    real(8), target, intent(inout) :: a(3)
    real(8), pointer, intent(inout) :: p(:)
    type(holder), intent(inout) :: s
    logical, intent(in) :: c
    real(8), intent(out) :: y
    type(holder) :: st
    st%b => a
    y = st%b(2)
    st%b => null()
  end subroutine

  subroutine in_a_callee(a, p, s, c, y)
    real(8), target, intent(inout) :: a(3)
    real(8), pointer, intent(inout) :: p(:)
    type(holder), intent(inout) :: s
    logical, intent(in) :: c
    real(8), intent(out) :: y
    real(8), pointer :: q(:)
    q => a
    y = q(3)
    call forget(q)
  end subroutine

  subroutine forget(x)
    real(8), pointer, intent(inout) :: x(:)
    nullify(x)
  end subroutine

  subroutine callers(a, p, s, c, y)
    real(8), target, intent(inout) :: a(3)
    real(8), pointer, intent(inout) :: p(:)
    type(holder), intent(inout) :: s
    logical, intent(in) :: c
    real(8), intent(out) :: y
    integer :: i
    y = p(2) + s%b(3)
    if (c) nullify(p)
    do i = 1, 2
      nullify(s%b)
    end do
  end subroutine

  subroutine initialisation(a, p, s, c, y)
    real(8), target, intent(inout) :: a(3)
    real(8), pointer, intent(inout) :: p(:)
    type(holder), intent(inout) :: s
    logical, intent(in) :: c
    real(8), intent(out) :: y
    nullify(s%b)
    p => null()
    y = a(1)
  end subroutine
end module
"""

_KERNELS = ("variable", "component", "in_a_callee", "callers", "initialisation")

_WRAPPER = """
subroutine ref_{name}(a, t, u, c, y) bind(c)
  use iso_c_binding
  use m_nullify, only: {name}, holder
  implicit none
  real(c_double), intent(inout), target :: a(3), t(3), u(3)
  integer(c_int), value :: c
  real(c_double), intent(out) :: y
  real(c_double), pointer :: p(:)
  type(holder) :: s
  p => t
  s%b => u
  call {name}(a, p, s, c /= 0, y)
end subroutine
"""


def _values():
    return np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0]), np.array([100.0, 200.0, 300.0])


def _pointer(array):
    return array.ctypes.data_as(ctypes.c_void_p)


def _reference(tmp_path, kernel):
    source, driver = tmp_path / "ref_module.f90", tmp_path / "ref_driver.f90"
    source.write_text(_SRC)
    driver.write_text(_WRAPPER.format(name=kernel))
    gfortran_compile_so(tmp_path / "libref.so", source, driver, mod_dir=tmp_path)
    return getattr(ctypes.CDLL(str(tmp_path / "libref.so")), f"ref_{kernel}")


# Reproducer (never remove): a ``nullify`` was lowered as ``p = 0`` into the target or the caller's storage,
# passes/RewritePointerAssigns.cpp
@pytest.mark.parametrize("taken", [True, False])
@pytest.mark.parametrize("kernel", _KERNELS)
def test_a_nullify_writes_no_data(tmp_path, kernel, taken):
    sdfg = build_sdfg(_SRC, tmp_path, name=f"nullify_{kernel}", entry=f"m_nullify::{kernel}").build()
    sdfg.validate()
    a_ref, t_ref, u_ref = _values()
    y_ref = np.zeros(1)
    reference = _reference(tmp_path, kernel)
    reference(_pointer(a_ref), _pointer(t_ref), _pointer(u_ref), ctypes.c_int(taken), _pointer(y_ref))

    a, t, u = _values()
    y = np.zeros(1)
    size = np.int32(3)
    arguments = {"a": a, "p": t, "s_b": u, "c": np.bool_(taken), "y": y}
    arguments |= {"offset_p_d0": 1, "offset_s_b_d0": 1, "p_d0": size, "s_b_d0": size}
    sdfg(**{name: value for name, value in arguments.items() if name in sdfg.arglist()})
    np.testing.assert_array_equal(y, y_ref)
    np.testing.assert_array_equal(a, a_ref)
    np.testing.assert_array_equal(t, t_ref)
    np.testing.assert_array_equal(u, u_ref)


_REFUSED = {
    "assigned_and_allocated": (
        """
  subroutine assigned_and_allocated(a, y)
    real(8), target, intent(inout) :: a(3)
    real(8), intent(out) :: y
    real(8), pointer :: q(:)
    q => a
    y = q(1)
    allocate(q(4))
    q = 2.0d0
    y = y + q(1)
    deallocate(q)
  end subroutine
""",
        r"``q`` is assigned with ``=>`` \(HLFIR line \d+\) and ALLOCATEd",
    ),
    "callers_pointer": (
        """
  subroutine callers_pointer(p, y)
    real(8), pointer, intent(inout) :: p(:)
    real(8), intent(out) :: y
    allocate(p(3))
    p = 2.0d0
    y = p(1)
  end subroutine
""",
        r"``p``, a pointer of the caller, is ALLOCATEd",
    ),
    "callers_reallocated": (
        """
  subroutine callers_reallocated(p, y)
    real(8), pointer, intent(inout) :: p(:)
    real(8), intent(out) :: y
    if (associated(p)) deallocate(p)
    allocate(p(3))
    p = 2.0d0
    y = p(1)
  end subroutine
""",
        r"``p``, a pointer of the caller, is ALLOCATEd",
    ),
}


# Reproducer (never remove): ``ALLOCATE`` zeroed, then overwrote, the target the pointer had,
# passes/RewritePointerAssigns.cpp
@pytest.mark.parametrize("kernel", list(_REFUSED))
def test_an_allocate_that_would_write_a_target_is_refused(tmp_path, kernel):
    subroutine, message = _REFUSED[kernel]
    source = f"module m_allocate\n  implicit none\ncontains\n{subroutine}end module\n"
    with pytest.raises(RuntimeError, match=message):
        build_sdfg(source, tmp_path, name=f"allocate_{kernel}", entry=f"m_allocate::{kernel}").build()


_GUARDED = """
module m_guarded
  implicit none
contains
  subroutine once(n, x, y)
    integer, intent(in) :: n
    real(8), pointer, intent(inout) :: x(:)
    real(8), intent(out) :: y
    integer :: i
    y = 0.0d0
    if (.not. associated(x)) allocate(x(n))
    if (associated(x)) y = y + 1.0d0
    do i = 1, n
      x(i) = 2.0d0 * i
    end do
  end subroutine

  subroutine in_a_loop(n, x, y)
    integer, intent(in) :: n
    real(8), pointer, intent(inout) :: x(:)
    real(8), intent(out) :: y
    integer :: i
    y = 0.0d0
    do i = 1, n
      if (.not. associated(x)) allocate(x(n))
      if (associated(x)) y = y + 1.0d0
      x(i) = 2.0d0 * i
    end do
  end subroutine
end module
"""

_GUARDED_WRAPPER = """
subroutine ref_{name}(n, passed, buffer, y) bind(c)
  use iso_c_binding
  use m_guarded, only: {name}
  implicit none
  integer(c_int), value :: n, passed
  real(c_double), intent(inout), target :: buffer(n)
  real(c_double), intent(out) :: y
  real(c_double), pointer :: x(:)
  x => null()
  if (passed /= 0) x => buffer
  call {name}(n, x, y)
  if (passed == 0) then
    buffer = x
    deallocate(x)
  end if
end subroutine
"""


# Reproducer (never remove): the zero descriptor of an ``ALLOCATE`` was taken for a ``nullify``, and ``associated``
# after a guarded ``ALLOCATE`` was refused, passes/RewritePointerAssigns.cpp
@pytest.mark.parametrize("passed", [True, False])
@pytest.mark.parametrize("kernel", ["once", "in_a_loop"])
def test_a_guarded_allocate_leaves_the_pointer_associated(tmp_path, kernel, passed):
    sdfg = build_sdfg(_GUARDED, tmp_path, name=f"guarded_{kernel}", entry=f"m_guarded::{kernel}").build()
    sdfg.validate()
    source, driver = tmp_path / "ref_module.f90", tmp_path / "ref_driver.f90"
    source.write_text(_GUARDED)
    driver.write_text(_GUARDED_WRAPPER.format(name=kernel))
    gfortran_compile_so(tmp_path / "libref.so", source, driver, mod_dir=tmp_path)
    reference = getattr(ctypes.CDLL(str(tmp_path / "libref.so")), f"ref_{kernel}")

    buffer_ref, y_ref = np.zeros(3), np.zeros(1)
    reference(ctypes.c_int(3), ctypes.c_int(passed), _pointer(buffer_ref), _pointer(y_ref))

    buffer, y = np.zeros(3), np.zeros(1)
    arguments = {"n": np.int32(3), "x": buffer, "y": y, "x_allocated": np.int32(passed), "x_d0": np.int32(3)}
    arguments["offset_x_d0"] = 1
    sdfg(**{name: value for name, value in arguments.items() if name in sdfg.arglist()})
    np.testing.assert_array_equal(y, y_ref)
    np.testing.assert_array_equal(buffer, buffer_ref)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
