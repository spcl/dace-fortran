# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``hlfir-fold-copy-in-out`` must keep the element each alias access names: the dummy's and the actual's lower
bounds differ, and the access may select a part of the element."""

import numpy as np

from tests._util import build_sdfg

_MEMBER_LOWER_BOUND = """
module m
  implicit none
  type t
    real(8), pointer :: v(:) => null()
  end type
contains
  subroutine copy_all(a, k, out)
    integer, intent(in) :: k
    real(8), intent(in) :: a(k)
    real(8), intent(inout) :: out(k)
    integer :: i
    do i = 1, k
      out(i) = a(i)
    end do
  end subroutine
  subroutine run(st, n, out)
    type(t), intent(inout) :: st
    integer, intent(in) :: n
    real(8), intent(inout) :: out(n + 1)
    call copy_all(st%v, n + 1, out)
  end subroutine
end module
"""

_DUMMY_LOWER_BOUND = """
module m
  implicit none
contains
  subroutine shifted(a, out)
    real(8), intent(in) :: a(0:2)
    real(8), intent(inout) :: out(3)
    integer :: i
    do i = 1, 3
      out(i) = a(i - 1)
    end do
  end subroutine
  subroutine run(b, out)
    real(8), intent(inout) :: b(2, 3), out(3)
    call shifted(b(2, :), out)
  end subroutine
end module
"""

_SECTION_IMAG = """
module m
  implicit none
contains
  subroutine imag_of(x, out)
    complex(8), intent(in) :: x(3)
    real(8), intent(inout) :: out(3)
    integer :: i
    do i = 1, 3
      out(i) = x(i)%im
    end do
  end subroutine
  subroutine run(z, out)
    complex(8), intent(inout) :: z(2, 3)
    real(8), intent(inout) :: out(3)
    call imag_of(z(2, :), out)
  end subroutine
end module
"""

_MEMBER_IMAG = """
module m
  implicit none
  type t
    complex(8), pointer :: z(:) => null()
  end type
contains
  subroutine imag_of(x, out)
    complex(8), intent(in) :: x(3)
    real(8), intent(inout) :: out(3)
    integer :: i
    do i = 1, 3
      out(i) = x(i)%im
    end do
  end subroutine
  subroutine run(st, out)
    type(t), intent(inout) :: st
    real(8), intent(inout) :: out(3)
    call imag_of(st%z, out)
  end subroutine
end module
"""


def _build(source, tmp_path):
    return build_sdfg(source, tmp_path, name="run", entry="m::run").build()


# Reproducer (never remove): a v(0:n) member passed to a(n+1) read v(1) as a(1) (whole-repo review, bug 23)
def test_member_with_lower_bound_zero_keeps_its_first_element(tmp_path):
    """Bug 23: the alias index was reused on the member box without moving between lower bounds."""
    v = np.array([10.0, 20.0, 30.0, 40.0])
    out = np.zeros(4)
    _build(_MEMBER_LOWER_BOUND, tmp_path)(st_v=v, n=np.int32(3), out=out, offset_st_v_d0=np.int64(0))
    np.testing.assert_array_equal(out, v)


# Reproducer (never remove): a section passed to a(0:2) was shifted by one element (whole-repo review, bug 23)
def test_section_passed_to_a_zero_based_dummy_is_not_shifted(tmp_path):
    """Bug 23: the section path assumed the dummy starts at 1."""
    b = np.asfortranarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    out = np.zeros(3)
    _build(_DUMMY_LOWER_BOUND, tmp_path)(b=b, out=out)
    np.testing.assert_array_equal(out, [4.0, 5.0, 6.0])


# Reproducer (never remove): x(i)%im through a copied section failed to build (whole-repo review, bug 27)
def test_imaginary_part_of_a_section_dummy_is_read(tmp_path):
    """Bug 27: the rewritten section access dropped the complex part and failed to build."""
    z = np.asfortranarray([[1 + 1j, 2 + 2j, 3 + 3j], [4 + 7j, 5 + 8j, 6 + 9j]])
    out = np.zeros(3)
    _build(_SECTION_IMAG, tmp_path)(z=z, out=out)
    np.testing.assert_array_equal(out, [7.0, 8.0, 9.0])


# Reproducer (never remove): x(i)%im through a copied pointer member failed to build (whole-repo review, bug 27)
def test_imaginary_part_of_a_member_dummy_is_read(tmp_path):
    """Bug 27: the rewritten member access dropped the complex part and failed to build."""
    z = np.array([4 + 7j, 5 + 8j, 6 + 9j])
    out = np.zeros(3)
    _build(_MEMBER_IMAG, tmp_path)(st_z=z, out=out, offset_st_z_d0=np.int64(1))
    np.testing.assert_array_equal(out, [7.0, 8.0, 9.0])
