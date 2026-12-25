# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Module-level fixed-shape array-of-records component discovery."""

import numpy as np
import pytest

from tests._util import build_sdfg


def test_runtime_indexed_module_array_of_records_fields(tmp_path):
    """A runtime record subscript must not hide the accessed component leaves."""
    src = """
module m
  implicit none
  type :: inner_t
    real(8) :: z
  end type
  type :: t
    real(8) :: a
    real(8) :: w(2)
    type(inner_t) :: inner
  end type
  type(t), target :: g(-1:1)
contains
  subroutine k(i, out)
    integer, intent(in) :: i
    real(8), intent(out) :: out
    out = g(i)%a + g(i)%w(2) + g(i)%inner%z
  end subroutine
end module
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="module_aor", entry="m::k").build()

    assert tuple(int(s) for s in sdfg.arrays["g_a"].shape) == (3,)
    assert tuple(int(s) for s in sdfg.arrays["g_w"].shape) == (3, 2)
    assert tuple(int(s) for s in sdfg.arrays["g_inner_z"].shape) == (3,)
    sdfg.arglist()

    out = np.zeros(1)
    sdfg(
        i=np.int32(0),
        g_a=np.array([1.0, 2.0, 4.0]),
        g_w=np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]], order="F"),
        g_inner_z=np.array([100.0, 200.0, 400.0]),
        out=out,
    )
    assert out[0] == 242.0


def test_pointer_alias_of_module_array_record_registers_fields(tmp_path):
    """Follow an element pointer rebind (``p => g(i)``) to its component reads."""
    src = """
module m
  implicit none
  type :: inner_t
    real(8) :: z
  end type
  type :: t
    real(8) :: a
    real(8) :: w(2)
    type(inner_t) :: inner
  end type
  type(t), target :: g(0:2)
contains
  subroutine k(i, out)
    integer, intent(in) :: i
    real(8), intent(out) :: out
    type(t), pointer :: p
    p => g(i)
    out = p%a + p%w(2) + p%inner%z
  end subroutine
end module
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="module_aor_pointer", entry="m::k").build()

    assert tuple(int(s) for s in sdfg.arrays["g_a"].shape) == (3,)
    assert tuple(int(s) for s in sdfg.arrays["g_w"].shape) == (3, 2)
    assert tuple(int(s) for s in sdfg.arrays["g_inner_z"].shape) == (3,)
    sdfg.arglist()


def test_unused_nested_module_record_component_is_not_registered(tmp_path):
    """Only the accessed nested component is registered, not its unused sibling."""
    src = """
module m
  implicit none
  type :: inner_t
    real(8) :: z
    real(8) :: unused(2)
  end type
  type :: t
    type(inner_t) :: inner
  end type
  type(t), target :: g(0:2)
contains
  subroutine k(i, out)
    integer, intent(in) :: i
    real(8), intent(out) :: out
    out = g(i)%inner%z
  end subroutine
end module
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="module_aor_unused", entry="m::k").build()
    arglist = sdfg.arglist()

    assert "g_inner_z" in sdfg.arrays
    assert "g_inner_unused" not in sdfg.arrays
    assert "g_inner_unused" not in arglist


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
