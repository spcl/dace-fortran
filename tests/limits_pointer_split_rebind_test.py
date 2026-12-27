# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A pointer assignment with accesses on both sides of it, or under a condition that the accesses repeat.

``y = p(1); p => a; p(2) = 7``: the read before the assignment sees the old target, the accesses after it see ``a``.
``IF (c) p => a; IF (c) p(2) = 7``: the write is under the condition of the assignment, so it reaches ``a``.
"""

import ctypes

import numpy as np
import pytest

from dace_fortran.bindings import OriginalInterface, emit_bindings
from dace_fortran.bindings.flatten_plan import FlattenPlan
from dace_fortran.bindings.frozen_signature import get_frozen_signature
from tests._util import build_sdfg, gfortran_compile_so

_SRC = """
module m_pointer_split
  implicit none
  type holder
    real(8), pointer :: sc => null()
  end type
contains
  subroutine read_before(a, m, p, k, c, y)
    real(8), target, intent(inout) :: a(3), m(3, 2)
    real(8), pointer, intent(inout) :: p(:)
    integer, intent(in) :: k
    logical, intent(in) :: c
    real(8), intent(out) :: y
    y = p(1)
    p => a
    p(2) = 7.0d0
    y = y + 100.0d0 * p(1) + 10000.0d0 * a(2)
  end subroutine

  subroutine read_before_section(a, m, p, k, c, y)
    real(8), target, intent(inout) :: a(3), m(3, 2)
    real(8), pointer, intent(inout) :: p(:)
    integer, intent(in) :: k
    logical, intent(in) :: c
    real(8), intent(out) :: y
    y = p(2)
    p => m(:, k)
    p(2) = 7.0d0
    y = y + 100.0d0 * p(1) + 10000.0d0 * m(2, k)
  end subroutine

  subroutine read_before_condition(a, m, p, k, c, y)
    real(8), target, intent(inout) :: a(3), m(3, 2)
    real(8), pointer, intent(inout) :: p(:)
    integer, intent(in) :: k
    logical, intent(in) :: c
    real(8), intent(out) :: y
    y = p(1)
    if (c) p => a
    if (c) p(2) = 7.0d0
    if (c) y = y + 100.0d0 * p(1) + 10000.0d0 * a(2)
  end subroutine

  subroutine status_before(a, m, p, k, c, y)
    real(8), target, intent(inout) :: a(3), m(3, 2)
    real(8), pointer, intent(inout) :: p(:)
    integer, intent(in) :: k
    logical, intent(in) :: c
    real(8), intent(out) :: y
    real(8), pointer :: q
    nullify(q)
    y = 0.0d0
    if (associated(q)) y = 2.0d0
    q => a(k)
    y = y + q
  end subroutine

  subroutine same_whole(a, m, p, k, c, y)
    real(8), target, intent(inout) :: a(3), m(3, 2)
    real(8), pointer, intent(inout) :: p(:)
    integer, intent(in) :: k
    logical, intent(in) :: c
    real(8), intent(out) :: y
    real(8), pointer :: q(:)
    y = 0.0d0
    if (c) q => a
    if (c) q(2) = 7.0d0
    if (c) y = q(1) + 100.0d0 * a(2)
  end subroutine

  subroutine same_section(a, m, p, k, c, y)
    real(8), target, intent(inout) :: a(3), m(3, 2)
    real(8), pointer, intent(inout) :: p(:)
    integer, intent(in) :: k
    logical, intent(in) :: c
    real(8), intent(out) :: y
    real(8), pointer :: q(:)
    y = 0.0d0
    if (c) q => m(:, k)
    if (c) q(2) = 7.0d0
    if (c) y = q(1) + 100.0d0 * m(2, k)
  end subroutine

  subroutine same_element(a, m, p, k, c, y)
    real(8), target, intent(inout) :: a(3), m(3, 2)
    real(8), pointer, intent(inout) :: p(:)
    integer, intent(in) :: k
    logical, intent(in) :: c
    real(8), intent(out) :: y
    real(8), pointer :: q
    y = 0.0d0
    if (c) q => a(k)
    if (c) q = 7.0d0
    if (c) y = q + 100.0d0 * a(k)
  end subroutine

  subroutine same_constant_element(a, m, p, k, c, y)
    real(8), target, intent(inout) :: a(3), m(3, 2)
    real(8), pointer, intent(inout) :: p(:)
    integer, intent(in) :: k
    logical, intent(in) :: c
    real(8), intent(out) :: y
    real(8), pointer :: q
    y = 0.0d0
    if (c) q => a(3)
    if (c) q = 7.0d0
    if (c) y = q + 100.0d0 * a(3)
  end subroutine

  subroutine same_moved_index(a, m, p, k, c, y)
    real(8), target, intent(inout) :: a(3), m(3, 2)
    real(8), pointer, intent(inout) :: p(:)
    integer, intent(in) :: k
    logical, intent(in) :: c
    real(8), intent(out) :: y
    real(8), pointer :: q
    integer :: j
    y = 0.0d0
    j = k
    if (c) then
      q => a(j)
      j = j + 1
    end if
    if (c) q = 7.0d0
    if (c) y = q + 100.0d0 * j
  end subroutine

  subroutine same_component_element(a, m, p, k, c, y)
    real(8), target, intent(inout) :: a(3), m(3, 2)
    real(8), pointer, intent(inout) :: p(:)
    integer, intent(in) :: k
    logical, intent(in) :: c
    real(8), intent(out) :: y
    type(holder) :: st
    y = 0.0d0
    if (c) st%sc => a(k)
    if (c) st%sc = 7.0d0
    if (c) y = st%sc + 100.0d0 * a(k)
  end subroutine
{extra}end module
"""

_KERNELS = (
    "read_before",
    "read_before_section",
    "read_before_condition",
    "status_before",
    "same_whole",
    "same_section",
    "same_element",
    "same_constant_element",
    "same_moved_index",
    "same_component_element",
)

_WRAPPER = """
subroutine ref_{name}(a, m, t, k, c, y) bind(c)
  use iso_c_binding
  use m_pointer_split, only: {name}
  implicit none
  real(c_double), intent(inout) :: a(3), m(3, 2)
  real(c_double), intent(inout), target :: t(3)
  integer(c_int), value :: k
  integer(c_int), value :: c
  real(c_double), intent(out) :: y
  real(c_double), pointer :: p(:)
  p => t
  call {name}(a, m, p, int(k), c /= 0, y)
end subroutine
"""

_REFUSED = {
    "condition_changed": (
        """
  subroutine condition_changed(a, c, y)
    real(8), target, intent(inout) :: a(3)
    logical, intent(in) :: c
    real(8), intent(out) :: y
    logical :: d
    real(8), pointer :: q(:)
    d = c
    y = 0.0d0
    if (d) q => a
    d = .not. d
    if (d) q(2) = 7.0d0
  end subroutine
""",
        r"``q`` is assigned through",
    ),
}


def _values():
    a = np.array([1.0, 2.0, 3.0])
    m = np.arange(1.0, 7.0).reshape(3, 2, order="F").copy(order="F")  # plain DaCe refuses a view
    t = np.array([10.0, 20.0, 30.0])
    return a, m, t


def _pointer(array):
    return array.ctypes.data_as(ctypes.c_void_p)


def _build(tmp_path, kernel, extra=""):
    source = _SRC.replace("{extra}", extra)
    return build_sdfg(source, tmp_path, name=f"split_{kernel}", entry=f"m_pointer_split::{kernel}").build()


def _reference(tmp_path, kernel):
    source, driver = tmp_path / "ref_module.f90", tmp_path / "ref_driver.f90"
    source.write_text(_SRC.replace("{extra}", ""))
    driver.write_text(_WRAPPER.format(name=kernel))
    gfortran_compile_so(tmp_path / "libref.so", source, driver, mod_dir=tmp_path)
    return getattr(ctypes.CDLL(str(tmp_path / "libref.so")), f"ref_{kernel}")


# Reproducer (never remove): the accesses were refused or the build failed on a subscript computed under the first
# IF, passes/RewritePointerAssigns.cpp
@pytest.mark.parametrize("taken", [True, False])
@pytest.mark.parametrize("kernel", _KERNELS)
def test_accesses_see_the_target_the_pointer_has_there(tmp_path, kernel, taken):
    sdfg = _build(tmp_path, kernel)
    sdfg.validate()
    a_ref, m_ref, t_ref = _values()
    y_ref = np.zeros(1)
    reference = _reference(tmp_path, kernel)
    reference(_pointer(a_ref), _pointer(m_ref), _pointer(t_ref), ctypes.c_int(2), ctypes.c_int(taken), _pointer(y_ref))

    a, m, t = _values()
    y = np.zeros(1)
    arguments = {"a": a, "m": m, "p": t, "k": np.int32(2), "c": np.bool_(taken), "y": y, "offset_p_d0": 1}
    sdfg(**{name: value for name, value in arguments.items() if name in sdfg.arglist()})
    np.testing.assert_array_equal(y, y_ref)
    np.testing.assert_array_equal(a, a_ref)
    np.testing.assert_array_equal(m, m_ref)
    np.testing.assert_array_equal(t, t_ref)


@pytest.mark.parametrize("kernel", list(_REFUSED))
def test_an_access_the_assignment_may_not_reach_is_refused(tmp_path, kernel):
    extra, message = _REFUSED[kernel]
    with pytest.raises(RuntimeError, match=message):
        _build(tmp_path, kernel, extra=extra)


# Reproducer (never remove): the caller's association was not updated and nothing said so,
# passes/RewritePointerAssigns.cpp
def test_bindings_are_refused_when_the_callers_pointer_is_reassigned_after_a_read(tmp_path):
    frozen = get_frozen_signature(_build(tmp_path, "read_before"))
    with pytest.raises(ValueError, match="'p' is associated with another target"):
        emit_bindings(
            frozen, OriginalInterface(entry="read_before", args=()), FlattenPlan(entries=()), tmp_path / "b.f90"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
