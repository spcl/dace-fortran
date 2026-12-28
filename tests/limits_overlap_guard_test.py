# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limits of operands that share an array, of run-time guards and of module arrays the kernel sizes."""

import ctypes
from pathlib import Path

import dace
import numpy as np
from dace.transformation.interstate import LoopToMap

from dace_fortran.bindings.build_fortran_library import build_fortran_library
from tests._util import build_sdfg
from tests.bindings.module_global_aos_struct_test import _build_module

DISJOINT_MATMUL = """
module disjoint_mod
contains
  subroutine step(m, x, y, n)
    implicit none
    integer, intent(in) :: n
    real(8), intent(in) :: m(n, n), x(n)
    real(8), intent(out) :: y(n)
    y(1:n) = matmul(m, x(1:n))
  end subroutine
  subroutine k(m, w, n)
    implicit none
    integer, intent(in) :: n
    real(8), intent(in) :: m(n, n)
    real(8), intent(inout) :: w(2 * n)
    call step(m, w(1), w(n + 1), n)
  end subroutine
end module
"""


# Reproducer (never remove): two disjoint halves of one array were refused, builder/emit_library.py
def test_matmul_between_disjoint_parts_of_an_array(tmp_path: Path):
    sdfg = build_sdfg(DISJOINT_MATMUL, tmp_path, name="k", entry="disjoint_mod::k").build()
    m = np.asfortranarray(np.arange(9.0).reshape(3, 3))
    w = np.arange(1.0, 7.0)
    expected = np.concatenate([w[:3], m @ w[:3]])

    sdfg(m=m, w=w, n=3)

    np.testing.assert_allclose(w, expected)


COLUMN_SUMS = """
module sums_mod
contains
  subroutine colsum(x, n, r)
    implicit none
    integer, intent(in) :: n
    real(8), intent(in) :: x(n)
    real(8), intent(out) :: r
    r = sum(x)
  end subroutine
  subroutine k(a, n, m)
    implicit none
    integer, intent(in) :: n, m
    real(8), intent(inout) :: a(n + 1, m)
    integer :: j
    do j = 1, m
      call colsum(a(1, j), n, a(n + 1, j))
    end do
  end subroutine
end module
"""


# Reproducer (never remove): the whole array was copied for every column, which carried a dependence over the loop
def test_a_reduction_beside_its_target_keeps_the_loop_parallel(tmp_path: Path):
    sdfg = build_sdfg(COLUMN_SUMS, tmp_path, name="k", entry="sums_mod::k").build()
    a = np.asfortranarray(np.arange(20.0).reshape(4, 5))
    expected = a.copy(order="F")
    expected[3, :] = expected[:3, :].sum(axis=0)

    assert sdfg.apply_transformations_repeated(LoopToMap) == 1
    sdfg(a=a, n=3, m=5)

    np.testing.assert_array_equal(a, expected)


DDOT = """
subroutine k(x, y, incx, r)
  implicit none
  real(8), intent(in) :: x(8), y(4)
  integer, intent(in) :: incx
  real(8), intent(out) :: r
  real(8), external :: ddot
  r = ddot(4, x, incx, y, 1)
end subroutine
"""


# Reproducer (never remove): simplify removed the guard, a tasklet without outputs or side effects
def test_the_increment_guard_survives_simplify(tmp_path: Path):
    sdfg = build_sdfg(DDOT, tmp_path, name="k", entry="k").build()
    sdfg.simplify()

    codes = [n.code.as_string for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)]
    assert any("abort()" in code for code in codes)


SIZED_BY_THE_KERNEL = """
module sized_mod
  implicit none
  real(8), allocatable :: g(:)
contains
  subroutine sized_k(n)
    integer, intent(inout) :: n
    allocate(g(n))
    g = 1.0d0
    n = n + 1
  end subroutine
end module
"""


SIZED_BY_THE_KERNEL_DRIVER = """
subroutine run_sized(n, extent, total) bind(c, name="run_sized")
  use sized_mod, only: g
  use sized_k_dace_bindings, only: sized_k_dace, sized_k_dace_finalize
  implicit none
  integer, intent(inout) :: n
  integer, intent(out) :: extent
  real(8), intent(out) :: total
  call sized_k_dace(n)
  extent = size(g)
  total = sum(g)
  call sized_k_dace_finalize()
  deallocate(g)
end subroutine run_sized
"""


# Reproducer (never remove): the wrapper allocated g(1) and the kernel wrote n elements, bindings/block_builders.py.
# ``n`` changes only after the ALLOCATE, so the n of the call sizes g.
def test_the_wrapper_sizes_a_module_array_with_the_extent_of_the_call(tmp_path: Path):
    sdfg = build_sdfg(SIZED_BY_THE_KERNEL, tmp_path / "sdfg", name="sized_k", entry="sized_mod::sized_k").build()
    sdfg.name = "sized_k"
    src, driver = tmp_path / "sized.f90", tmp_path / "driver.f90"
    src.write_text(SIZED_BY_THE_KERNEL)
    driver.write_text(SIZED_BY_THE_KERNEL_DRIVER)
    lib = build_fortran_library(
        sdfg, None, None, str(tmp_path / "lib"), name="sized_k", prelude_sources=[src], extra_sources=[driver]
    )
    fn = lib.load().run_sized
    fn.restype = None
    n, extent, total = ctypes.c_int(3), ctypes.c_int(), ctypes.c_double()

    fn(ctypes.byref(n), ctypes.byref(extent), ctypes.byref(total))

    assert (n.value, extent.value, total.value) == (4, 3, 3.0)


GROWN_BEFORE_THE_ALLOCATE = """
module grown_mod
  implicit none
  real(8), allocatable :: g(:)
contains
  subroutine grown_k(n)
    integer, intent(inout) :: n
    n = n + 1
    allocate(g(n))
    g = 1.0d0
  end subroutine
end module
"""


# Reproducer (never remove): the wrapper allocated g with the n of the call and the kernel wrote n + 1 elements,
# bindings/block_builders.py
def test_the_wrapper_stops_when_the_kernel_changes_the_size_first(tmp_path: Path):
    _builder, _sdfg, _so_path, binding = _build_module(
        GROWN_BEFORE_THE_ALLOCATE, "grown_k", "grown_mod::grown_k", tmp_path
    )

    text = binding.read_text()

    assert "error stop 'dace-fortran: allocate before the call the module array ' // &\n        'g'" in text
    assert "allocate(g(" not in text
