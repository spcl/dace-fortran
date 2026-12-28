# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``inline_external`` must bind a callee extent to the actual argument, not to the caller's same-named symbol."""

import dace
import numpy as np

from dace_fortran.external import (
    ExternalCall,
    apply_external_functions,
    clear_external_registry,
    inline_external,
    keep_external,
)
from dace_fortran.external_functions import ExternalFunction
from tests._util import build_sdfg

_CALLEE = """
module ax_mod
contains
subroutine add_twice(b, a, n)
  use iso_c_binding
  implicit none
  integer(c_int), value :: n
  real(c_double), intent(inout) :: b(n)
  real(c_double), intent(in) :: a(n)
  integer :: i
  do i = 1, n
    b(i) = b(i) + 2.0d0 * a(i)
  end do
end subroutine add_twice
end module ax_mod
"""

_CALLER = """
module caller_mod
contains
subroutine caller(y, x, n, m)
  use iso_c_binding
  implicit none
  integer(c_int), value :: n, m
  real(c_double), intent(inout) :: y(n)
  real(c_double), intent(in) :: x(n)
  interface
    subroutine add_twice(b, a, n) bind(c, name="add_twice")
      use iso_c_binding
      integer(c_int), value :: n
      real(c_double), intent(inout) :: b(n)
      real(c_double), intent(in) :: a(n)
    end subroutine
  end interface
  call add_twice(y, x, m)
end subroutine caller
end module caller_mod
"""


def test_inline_external_uses_the_actual_extent(tmp_path):
    clear_external_registry()
    callee = build_sdfg(_CALLEE, tmp_path / "callee", name="add_twice", entry="ax_mod::add_twice").build()
    clear_external_registry()
    try:
        apply_external_functions([ExternalFunction("add_twice")])
        caller = build_sdfg(_CALLER, tmp_path / "caller", name="caller", entry="caller_mod::caller").build()
        assert inline_external(caller, "add_twice", callee_sdfg=callee) == 1
    finally:
        clear_external_registry()

    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([10.0, 20.0, 30.0, 40.0])
    caller.validate()
    caller(y=y, x=x, n=np.int32(4), m=np.int32(2))
    np.testing.assert_array_equal(y, [12.0, 24.0, 30.0, 40.0])


def _scale_callee() -> dace.SDFG:
    """``subroutine scale(a, n)``: doubles the first ``n`` elements."""
    sdfg = dace.SDFG("scale")
    sdfg.add_symbol("n", dace.int32)
    sdfg.add_array("a", ["n"], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "double",
        {"i": "0:n"},
        {"x": dace.Memlet("a[i]")},
        "y = 2 * x",
        {"y": dace.Memlet("a[i]")},
        external_edges=True,
    )
    sdfg.__dict__["_flatten_plan_raw"] = {"entries": []}
    sdfg.__dict__["_fortran_interface_raw"] = {"args": [{"name": "a"}, {"name": "n"}]}
    return sdfg


def test_inline_external_takes_an_extent_from_a_scalar_of_the_caller():
    """``call scale(a, count)`` with ``count`` a data scalar, while the caller has its own symbol ``n``."""
    caller = dace.SDFG("caller")
    caller.add_symbol("n", dace.int32)
    caller.add_array("a", ["n"], dace.float64)
    caller.add_scalar("count", dace.int32)
    state = caller.add_state()
    node = ExternalCall(
        "call_scale",
        c_name="scale",
        body="scale(_a0_o, _a1);",
        arguments=["a", "count"],
        inputs=["_a0", "_a1"],
        outputs=["_a0_o"],
    )
    state.add_node(node)
    state.add_edge(state.add_read("a"), None, node, "_a0", dace.Memlet("a[0:n]"))
    state.add_edge(state.add_read("count"), None, node, "_a1", dace.Memlet("count[0]"))
    state.add_edge(node, "_a0_o", state.add_write("a"), None, dace.Memlet("a[0:n]"))
    clear_external_registry()
    try:
        keep_external("scale")
        assert inline_external(caller, "scale", callee_sdfg=_scale_callee()) == 1
    finally:
        clear_external_registry()

    a = np.array([1.0, 2.0, 3.0, 4.0])
    caller.validate()
    caller(a=a, count=np.int32(2), n=np.int32(4))
    np.testing.assert_array_equal(a, [2.0, 4.0, 3.0, 4.0])
