# Copyright 2027 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A dummy keeps its own bounds, and its name, when the actual is a section, a conditional ALLOCATE or absent."""

import ctypes

import numpy as np
import pytest

from dace_fortran.bindings.build_fortran_library import build_fortran_library
from tests._util import build_sdfg

_SECTION = """
module section_bounds_mod
contains
subroutine section_bounds({args})
  implicit none
  {declare}
  real(8), intent(out) :: r({size})
  integer :: i
  {fill}
  call callee(a(1:4){passed})
  {after}
end subroutine
subroutine callee(x{dummies})
  implicit none
  real(8), intent({intent}) :: x({dummy})
  {declare_y}
  real(8) :: s
  integer :: i
  {body}
end subroutine
end module
"""
_SOURCES = pytest.mark.parametrize("lower", [0, -2])
_STORAGE = pytest.mark.parametrize("storage", ["dummy", "local"])
_DUMMIES = pytest.mark.parametrize("dummy", [":", "4", "0:"])


def _section_source(lower: int, storage: str, dummy: str, body: str, *, writes: bool = False) -> str:
    """``a(1:4)`` of ``a(lower:lower+7)`` goes to ``x(dummy)``. A callee that writes ``x`` gets no second argument."""
    bounds = f"a({lower}:{lower + 7})"
    intent = "inout" if writes else "in"
    local = storage == "local"
    return _SECTION.format(
        args="r" if local else "a, r",
        declare=f"real(8) :: {bounds}" if local else f"real(8), intent({intent}) :: {bounds}",
        size=8 if writes else 4,
        fill=f"do i = {lower}, {lower + 7}\n    a(i) = 10.0d0 * i\n  end do" if local else "",
        passed="" if writes else ", r",
        after="r = a" if writes else "",
        dummies="" if writes else ", y",
        intent=intent,
        dummy=dummy,
        declare_y="" if writes else "real(8), intent(out) :: y(4)",
        body=body,
    )


def _run_section(tmp_path, source: str, lower: int, storage: str, size: int) -> tuple[np.ndarray, np.ndarray]:
    """The array ``a`` after the call, where element ``a(i)`` was ``10 * i``, and the output ``r``."""
    sdfg = build_sdfg(source, tmp_path, name="section_bounds", entry="section_bounds_mod::section_bounds").build()
    a = 10.0 * np.arange(lower, lower + 8)
    r = np.full(size, -1.0)
    if storage == "local":
        sdfg(r=r)
    else:
        sdfg(a=a, r=r)
    return a, r


# Reproducer (never remove): an element of a section was read from the start of its source, ast/expressions.cpp
@_DUMMIES
@_STORAGE
@_SOURCES
def test_elements_of_a_section_that_starts_inside_its_source(tmp_path, lower, storage, dummy):
    index = "i - 1" if dummy == "0:" else "i"
    source = _section_source(lower, storage, dummy, f"do i = 1, 4\n    y(i) = x({index})\n  end do")
    _, r = _run_section(tmp_path, source, lower, storage, 4)
    np.testing.assert_array_equal(r, [10.0, 20.0, 30.0, 40.0])


# Reproducer (never remove): a whole dummy was read from the start of the source of its section, ast/expressions.cpp
@pytest.mark.parametrize(
    ("body", "expected"),
    [("s = sum(x)\n  y = s", [100.0, 100.0, 100.0, 100.0]), ("y = x", [10.0, 20.0, 30.0, 40.0])],
    ids=["sum", "copy"],
)
@_DUMMIES
@_STORAGE
@_SOURCES
def test_whole_reads_of_a_section_that_starts_inside_its_source(tmp_path, lower, storage, dummy, body, expected):
    source = _section_source(lower, storage, dummy, body)
    _, r = _run_section(tmp_path, source, lower, storage, 4)
    np.testing.assert_array_equal(r, expected)


# Reproducer (never remove): a whole dummy was written at the start of the source of its section, ast/expressions.cpp
@_DUMMIES
@_STORAGE
@_SOURCES
def test_whole_write_of_a_section_that_starts_inside_its_source(tmp_path, lower, storage, dummy):
    source = _section_source(lower, storage, dummy, "x = 0.0d0", writes=True)
    a, r = _run_section(tmp_path, source, lower, storage, 8)
    expected = {
        0: [0.0, 0.0, 0.0, 0.0, 0.0, 50.0, 60.0, 70.0],
        -2: [-20.0, -10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0],
    }[lower]
    np.testing.assert_array_equal(r, expected)
    if storage == "dummy":
        np.testing.assert_array_equal(a, expected)


_TWO_ALLOCATES = """
module two_allocates_mod
contains
subroutine two_allocates(flag, r)
  implicit none
  integer, intent(in) :: flag
  real(8), intent(out) :: r(8)
  real(8), allocatable :: b(:)
  integer :: j
  if (flag > 0) then
    allocate(b(0:7))
  else
    allocate(b(1:8))
  end if
  do j = 0, 7
    b(lbound(b, 1) + j) = 10.0d0 * j
  end do
  call callee(b, r)
end subroutine
subroutine callee(x, r)
  implicit none
  real(8), intent(in) :: x(:)
  real(8), intent(out) :: r(8)
  integer :: i
  do i = 1, 8
    r(i) = x(i)
  end do
end subroutine
end module
"""


def test_a_local_allocated_with_two_lower_bounds_is_refused(tmp_path):
    """Its offsets are fixed for the whole kernel, so no dummy can be indexed from the bound of one arm."""
    entry = "two_allocates_mod::two_allocates"
    with pytest.raises(RuntimeError, match="the lower bound of dimension 1 differs between the ALLOCATE statements"):
        build_sdfg(_TWO_ALLOCATES, tmp_path, name="two_allocates", entry=entry).build()


def _load_wrapper(tmp_path, kernel: str, shim: str, module: str, name: str) -> ctypes.CDLL:
    """Build ``module::name`` with its Fortran wrapper and link ``shim``, which calls ``<name>_dace``."""
    source, caller = tmp_path / "kernel.f90", tmp_path / "shim.f90"
    source.write_text(kernel)
    caller.write_text(shim)
    sdfg = build_sdfg(kernel, tmp_path / "sdfg", name=name, entry=f"{module}::{name}").build()
    sdfg.name = name  # the wrapper is named after it, without the suffix of the test helper
    sdfg.build_folder = str(tmp_path / "dacecache")
    return build_fortran_library(
        sdfg, out_dir=tmp_path / "lib", prelude_sources=[source], extra_sources=[caller]
    ).load()


def _pointer(array: np.ndarray) -> ctypes.c_void_p:
    return array.ctypes.data_as(ctypes.c_void_p)


_ALLOCATABLE_DUMMY = """
module allocatable_dummy_mod
contains
subroutine allocatable_dummy(a, r)
  implicit none
  real(8), allocatable, intent(inout) :: a(:)
  real(8), intent(out) :: r(8)
  if (.not. allocated(a)) allocate(a(0:7))
  call callee(a, r)
end subroutine
subroutine callee(x, r)
  implicit none
  real(8), intent(in) :: x(:)
  real(8), intent(out) :: r(8)
  integer :: i
  do i = 1, 8
    r(i) = x(i)
  end do
end subroutine
end module
"""

_ALLOCATABLE_SHIM = """
subroutine run_allocated(values, r) bind(c, name="run_allocated")
  use iso_c_binding
  use allocatable_dummy_dace_bindings, only: allocatable_dummy_dace
  implicit none
  real(c_double), intent(in) :: values(8)
  real(c_double), intent(out) :: r(8)
  real(c_double), allocatable :: a(:)
  allocate(a(0:7))
  a(:) = values
  call allocatable_dummy_dace(a=a, r=r)
end subroutine
"""


# Reproducer (never remove): the bound of a conditional ALLOCATE was lost in the callee's dummy, bridge/extract_vars.cpp
def test_dummy_of_an_allocatable_dummy_with_a_conditional_allocate(tmp_path):
    """The caller allocates it from 0, the only bound the wrapper accepts for this kernel."""
    library = _load_wrapper(
        tmp_path, _ALLOCATABLE_DUMMY, _ALLOCATABLE_SHIM, "allocatable_dummy_mod", "allocatable_dummy"
    )
    values, r = 10.0 * np.arange(8), np.full(8, -1.0)
    library.run_allocated(_pointer(values), _pointer(r))
    np.testing.assert_array_equal(r, [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0])


_RECORDS = """
module record_dummy_mod
  implicit none
  type t
    real(8) :: comp(3)
  end type
contains
subroutine record_dummy(recs, r)
  type(t), intent(in) :: recs(4)
  real(8), intent(out) :: r(4, 3)
  call callee(recs, r)
end subroutine
subroutine callee(x, r)
  type(t), intent(in) :: x({dummy})
  real(8), intent(out) :: r(4, 3)
  integer :: k, j
  do j = 1, 3
    do k = {first}, {last}
      r(k - ({first}) + 1, j) = x(k)%comp(j)
    end do
  end do
end subroutine
end module
"""


# Reproducer (never remove): the lower bound of an array of records was ignored before a component, ast/expressions.cpp
@pytest.mark.parametrize(("dummy", "first"), [("0:3", 0), ("-1:2", -1), ("4", 1)])
def test_component_of_a_record_array_dummy_with_a_lower_bound(tmp_path, dummy, first):
    source = _RECORDS.format(dummy=dummy, first=first, last=first + 3)
    sdfg = build_sdfg(source, tmp_path, name="record_dummy", entry="record_dummy_mod::record_dummy").build()
    values = [[11.0, 12.0, 13.0], [21.0, 22.0, 23.0], [31.0, 32.0, 33.0], [41.0, 42.0, 43.0]]
    r = np.full((4, 3), -1.0, order="F")
    sdfg(recs_comp=np.array(values, order="F"), r=r)
    np.testing.assert_array_equal(r, values)


_OPTIONAL = """
module opt_kw_mod
contains
subroutine opt_kw(a, b, {name})
  implicit none
  real(8), intent(in) :: a(4)
  real(8), intent(out) :: b(4)
  real(8), intent(in), optional :: {name}(4)
  if (present({name})) then
    b = a + {name}
  else
    b = a
  end if
end subroutine
end module
"""

_OPTIONAL_SHIM = """
subroutine run_present(a, b, c) bind(c, name="run_present")
  use iso_c_binding
  use opt_kw_dace_bindings, only: opt_kw_dace
  implicit none
  real(c_double), intent(in) :: a(4), c(4)
  real(c_double), intent(out) :: b(4)
  call opt_kw_dace(a=a, b=b, {name}=c)
end subroutine
subroutine run_absent(a, b) bind(c, name="run_absent")
  use iso_c_binding
  use opt_kw_dace_bindings, only: opt_kw_dace
  implicit none
  real(c_double), intent(in) :: a(4)
  real(c_double), intent(out) :: b(4)
  call opt_kw_dace(a=a, b=b)
end subroutine
"""


# Reproducer (never remove): the wrapper lost the presence of a renamed OPTIONAL dummy, bindings/block_builders.py
@pytest.mark.parametrize("name", ["in", "class"])
def test_optional_dummy_named_like_a_keyword_keeps_its_presence(tmp_path, name):
    # One entry name per case: the loader keeps one library per name in a process.
    kernel, shim = (text.format(name=name).replace("opt_kw", f"opt_{name}") for text in (_OPTIONAL, _OPTIONAL_SHIM))
    library = _load_wrapper(tmp_path, kernel, shim, f"opt_{name}_mod", f"opt_{name}")
    a, c = np.array([1.0, 2.0, 3.0, 4.0]), np.array([10.0, 20.0, 30.0, 40.0])
    b = np.full(4, -1.0)
    library.run_present(_pointer(a), _pointer(b), _pointer(c))
    np.testing.assert_array_equal(b, [11.0, 22.0, 33.0, 44.0])
    b = np.full(4, -1.0)
    library.run_absent(_pointer(a), _pointer(b))
    np.testing.assert_array_equal(b, [1.0, 2.0, 3.0, 4.0])
