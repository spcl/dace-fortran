# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""IF conditions: an unrendered one is refused, and an else-if the earlier branches guard is not staged ahead of them."""

import dace
import numpy as np
import pytest
from dace import Memlet
from dace.sdfg import InterstateEdge
from dace.sdfg.state import ConditionalBlock
from dace.transformation.passes.length_one_array_scalar_conversion import ConvertLengthOneArraysToScalars

from dace_fortran.pipelines import convert_length_one_arrays_preserving_abi
from tests._util import build_sdfg


def _conditionals(sdfg):
    return [b for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock)]


@pytest.mark.parametrize(("x", "expected"), [(float("nan"), 0.0), (1.0, 7.0)])
# Reproducer: ieee guard returned 0.0, length-one staging skipped the copy-in (dace abbd5b9325)
def test_an_ieee_class_test_guards_its_branch(tmp_path, x, expected):
    """``is.fpclass`` lowers to a test of ``x``; the branch is taken only for a NaN, never unconditionally."""
    src = """
subroutine guard(x, y)
  use ieee_arithmetic
  real(8), intent(in) :: x
  real(8), intent(inout) :: y(1)
  if (ieee_is_nan(x)) y(1) = 0.0d0
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="guard", entry="guard").build()
    y = np.array([7.0])
    sdfg(x=x, y=y)
    assert y[0] == expected


@pytest.mark.parametrize(
    ("condition", "declaration"),
    [("m / n > 3", ""), ("a(n) > 3.0d0", "real(8), intent(in) :: a(*)")],
)
def test_guarded_else_if_stays_in_the_else_region(tmp_path, condition, declaration):
    """A division or array read the first branch guards is evaluated only once that branch failed."""
    src = f"""
subroutine ladder(n, m, a, x)
  integer, intent(in) :: n, m
  {declaration or "real(8), intent(in) :: a(*)"}
  real(8), intent(inout) :: x(1)
  if (n == 0) then
    x(1) = 0.0d0
  else if ({condition}) then
    x(1) = 1.0d0
  end if
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="ladder", entry="ladder").build()
    blocks = _conditionals(sdfg)
    assert len(blocks) == 2, "the else-if must nest so its condition is staged inside the else region"
    assert max(len(b.branches) for b in blocks) == 2


def test_total_else_if_stays_flat(tmp_path):
    src = """
subroutine flat(n, x)
  integer, intent(in) :: n
  real(8), intent(inout) :: x(1)
  if (n == 0) then
    x(1) = 0.0d0
  else if (n == 1) then
    x(1) = 1.0d0
  else
    x(1) = 2.0d0
  end if
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="flat", entry="flat").build()
    assert [len(b.branches) for b in _conditionals(sdfg)] == [3]


def _conditional_write_sdfg(name, with_z=False):
    """A write-only length-one output written only on the ``c == 1`` path."""
    sdfg = dace.SDFG(name)
    sdfg.add_scalar("c", dace.int32)
    sdfg.add_array("y", (1,), dace.float64)
    entry = sdfg.add_state("entry")
    write = sdfg.add_state("write")
    skip = sdfg.add_state("skip")
    sdfg.add_edge(entry, write, InterstateEdge(condition="c == 1"))
    sdfg.add_edge(entry, skip, InterstateEdge(condition="c != 1"))
    tasklet = write.add_tasklet("sety", {}, {"o"}, "o = 3.0")
    write.add_memlet_path(tasklet, write.add_write("y"), src_conn="o", memlet=Memlet("y[0]"))
    if with_z:
        sdfg.add_array("z", (2,), dace.float64)
        tasklet = write.add_tasklet("setz", {}, {"oz"}, "oz = 5.0")
        write.add_memlet_path(tasklet, write.add_write("z"), src_conn="oz", memlet=Memlet("z[0]"))
    return sdfg


def test_second_staging_batch_gets_a_copy_in():
    """An array made length-one after a first staging batch (``stage_copyout_0``) still gets its copy-in."""
    sdfg = _conditional_write_sdfg("second_batch", with_z=True)
    convert_length_one_arrays_preserving_abi(sdfg)
    sdfg.arrays["z"].shape = (1,)  # as a symbol specialized to 1 between post-gen and optimize would
    convert_length_one_arrays_preserving_abi(sdfg)
    sdfg.validate()
    y, z = np.array([7.0]), np.array([8.0])
    sdfg(c=0, y=y, z=z)
    assert (y[0], z[0]) == (7.0, 8.0)
    sdfg(c=1, y=y, z=z)
    assert (y[0], z[0]) == (3.0, 5.0)


def test_prestaged_nested_sdfg_gets_an_inner_copy_in():
    """A nested SDFG staged without the fix gets its missing copy-in when the outer graph is processed."""
    inner = _conditional_write_sdfg("inner")
    ConvertLengthOneArraysToScalars(recursive=True, preserve_abi=True).apply_pass(inner, {})
    outer = dace.SDFG("outer")
    outer.add_scalar("c", dace.int32)
    outer.add_array("y", (1,), dace.float64)
    state = outer.add_state("call")
    nested = state.add_nested_sdfg(
        inner, inputs={"c": dace.int32, "y": dace.float64}, outputs={"y": dace.float64}, name="inner_n"
    )
    state.add_memlet_path(state.add_read("c"), nested, dst_conn="c", memlet=Memlet("c"))
    state.add_memlet_path(state.add_read("y"), nested, dst_conn="y", memlet=Memlet("y[0]"))
    state.add_memlet_path(nested, state.add_write("y"), src_conn="y", memlet=Memlet("y[0]"))
    convert_length_one_arrays_preserving_abi(outer)
    outer.validate()
    y = np.array([7.0])
    outer(c=0, y=y)
    assert y[0] == 7.0
    outer(c=1, y=y)
    assert y[0] == 3.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
