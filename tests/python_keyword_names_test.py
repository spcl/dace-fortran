# Copyright 2027 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fortran variables named like Python keywords build, and keep their Fortran names in the bindings."""

import ctypes

import numpy as np
import pytest

from dace_fortran.bindings.build_fortran_library import build_fortran_library
from dace_fortran.external import apply_external_functions, clear_external_registry, inline_external
from dace_fortran.external_functions import ExternalFunction
from tests._util import build_sdfg


# Reproducer (never remove): SyntaxError for a local that Python reads as a keyword, bridge/extract_vars.cpp
def test_locals_named_like_python_keywords(tmp_path):
    """Used as a loop variable, in a subscript, in a condition and as a value."""
    src = """
module keyword_local_mod
contains
subroutine keyword_locals(a, out, n)
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: a(n)
  real(8), intent(out) :: out(n)
  integer :: in, is
  real(8) :: lambda
  is = 0
  do in = 1, n
    lambda = 2.0d0 * a(in)
    if (lambda > 2.0d0 .and. is < n) then
      is = is + 1
      out(is) = lambda
    end if
  end do
  do in = is + 1, n
    out(in) = -1.0d0
  end do
end subroutine
end module
"""
    sdfg = build_sdfg(src, tmp_path, name="keyword_locals", entry="keyword_local_mod::keyword_locals").build()
    out = np.zeros(4)
    sdfg(a=np.array([1.0, 2.0, 0.5, 3.0]), out=out, n=np.int32(4))
    np.testing.assert_array_equal(out, [4.0, 6.0, -1.0, -1.0])


# Reproducer (never remove): SyntaxError for a dummy that Python reads as a keyword, bridge/extract_vars.cpp
# Reproducer (never remove): the binding gave a renamed dummy an empty local, emit_bindings.py
@pytest.mark.parametrize(("data", "shift", "result"), [("in", "is", "from"), ("new", "im", "test")])
def test_renamed_dummies_keep_their_name_in_the_binding(tmp_path, data, shift, result):
    """The caller passes them by keyword, so the wrapper must declare the Fortran names."""
    src = f"""
module keyword_dummy_mod
contains
subroutine keyword_{data}({data}, {shift}, {result})
  implicit none
  integer, intent(in) :: {shift}
  real(8), intent(in) :: {data}(4)
  real(8), intent(out) :: {result}(4)
  integer :: i
  do i = 1, 4
    {result}(i) = {data}(i) + {shift}
  end do
  {result}({shift}) = 0.0d0
end subroutine
end module
"""
    shim = f"""
subroutine run_kern(a, b) bind(c, name="run_kern")
  use iso_c_binding
  use keyword_{data}_dace_bindings, only: keyword_{data}_dace
  real(c_double), intent(in) :: a(4)
  real(c_double), intent(out) :: b(4)
  call keyword_{data}_dace({result}=b, {shift}=3, {data}=a)
end subroutine
"""
    source, caller = tmp_path / "kernel.f90", tmp_path / "shim.f90"
    source.write_text(src)
    caller.write_text(shim)
    # One entry name per case: the loader keeps one library per name in a process.
    name = f"keyword_{data}"
    sdfg = build_sdfg(src, tmp_path / "sdfg", name=name, entry=f"keyword_dummy_mod::{name}").build()
    sdfg.name = name  # the wrapper is named after it, without the suffix of the test helper
    sdfg.build_folder = str(tmp_path / "dacecache")
    library = build_fortran_library(
        sdfg, out_dir=tmp_path / "lib", prelude_sources=[source], extra_sources=[caller]
    ).load()
    a, b = np.array([1.0, 2.0, 3.0, 4.0]), np.zeros(4)
    library.run_kern(a.ctypes.data_as(ctypes.c_void_p), b.ctypes.data_as(ctypes.c_void_p))
    np.testing.assert_array_equal(b, [4.0, 5.0, 0.0, 7.0])


# Reproducer (never remove): a callee's ``e`` overwrote the caller's, both were ``fortran_e``, bridge/trace_utils.cpp
def test_a_renamed_local_of_a_callee_stays_apart_from_the_callers(tmp_path):
    src = """
module reserved_scope_mod
contains
subroutine reserved_scopes(a, out)
  implicit none
  real(8), intent(in) :: a(2)
  real(8), intent(out) :: out(2)
  real(8) :: e
  e = a(1) + 10.0d0
  call callee(a, out(1))
  out(2) = e
end subroutine
subroutine callee(a, res)
  implicit none
  real(8), intent(in) :: a(2)
  real(8), intent(out) :: res
  real(8) :: e
  e = a(2) * 3.0d0
  res = e + 1.0d0
end subroutine
end module
"""
    sdfg = build_sdfg(src, tmp_path, name="reserved_scopes", entry="reserved_scope_mod::reserved_scopes").build()
    out = np.zeros(2)
    sdfg(a=np.array([1.0, 2.0]), out=out)
    np.testing.assert_array_equal(out, [7.0, 11.0])


# Reproducer (never remove): a renamed dummy of an inlined callee got no argument of the call, external.py
def test_inline_external_binds_a_renamed_dummy(tmp_path):
    callee = """
module keyword_callee_mod
contains
subroutine add_in(arr, in, im)
  use iso_c_binding
  implicit none
  real(c_double), intent(inout) :: arr(4)
  real(c_double), intent(in) :: in(4)
  real(c_double), intent(in) :: im(4)
  integer :: i
  do i = 1, 4
    arr(i) = arr(i) + in(i) * im(i)
  end do
end subroutine
end module
"""
    caller = """
module keyword_caller_mod
contains
subroutine keyword_caller(x, y, z)
  use iso_c_binding
  implicit none
  real(c_double), intent(inout) :: x(4)
  real(c_double), intent(in) :: y(4), z(4)
  interface
    subroutine add_in(arr, in, im) bind(c, name="add_in")
      use iso_c_binding
      real(c_double), intent(inout) :: arr(4)
      real(c_double), intent(in) :: in(4), im(4)
    end subroutine
  end interface
  call add_in(x, y, z)
end subroutine
end module
"""
    clear_external_registry()
    callee_sdfg = build_sdfg(callee, tmp_path / "callee", name="add_in", entry="keyword_callee_mod::add_in").build()
    try:
        apply_external_functions([ExternalFunction("add_in")])
        entry = "keyword_caller_mod::keyword_caller"
        sdfg = build_sdfg(caller, tmp_path / "caller", name="keyword_caller", entry=entry).build()
        assert inline_external(sdfg, "add_in", callee_sdfg=callee_sdfg) == 1
    finally:
        clear_external_registry()
    x = np.array([1.0, 2.0, 3.0, 4.0])
    sdfg(x=x, y=np.array([1.0, 1.0, 2.0, 2.0]), z=np.array([3.0, 4.0, 5.0, 6.0]))
    np.testing.assert_array_equal(x, [4.0, 6.0, 13.0, 16.0])
