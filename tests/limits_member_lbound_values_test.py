# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: members and records with a lower bound other than 1 were read and written from index 1."""

import ctypes
import subprocess
import sys

import numpy as np
import pytest

from tests.bindings.module_global_aos_struct_test import _build_module, _link_pair

MODULE = """
module lb_mod
  implicit none
{types}
contains
  subroutine kern({dummies}i, seen)
{declarations}
    integer, intent(in) :: i
    real(8), intent(inout) :: seen
{body}
  end subroutine kern
end module lb_mod
"""

DRIVER = """
subroutine {name}(i, seen, after) bind(c, name='{name}')
  use iso_c_binding
  use lb_mod{only}
  implicit none
  integer(c_int), value :: i
  real(c_double), intent(inout) :: seen
  real(c_double), intent(out) :: after(3)
{local}
  integer :: j, m
{setup}
  call {call}({actuals}i, seen)
{finalize}
  after = {after}
end subroutine {name}
"""

# Fields of a case: types, dummies, declarations, body (the kernel), local, actuals, setup, after (the driver).
# Every case calls with i = 0 or 1 and states the values by hand.
CASES = {
    # g%k and g%p start at 0, so the first element is named by index 0.
    "module_record_members": dict(
        types="""
  type :: box
    real(8), allocatable :: k(:)
    real(8), pointer :: p(:) => null()
  end type box
  type(box) :: g
""",
        body="""
    seen = g%k(i) + g%p(i)
    g%k(i) = seen + 1000.0d0
""",
        setup="""
  if (.not. allocated(g%k)) allocate(g%k(0:2))
  if (.not. associated(g%p)) allocate(g%p(0:2))
  do j = 0, 2
    g%k(j) = 10.0d0 * j + 1.0d0
    g%p(j) = 100.0d0 * j
  end do
""",
        after="g%k",
        i=0,
        seen=1.0,
        result=[1001.0, 11.0, 21.0],
    ),
    "module_static_member": dict(
        types="""
  type :: box
    real(8) :: w(0:2)
  end type box
  type(box) :: g
""",
        body="""
    seen = g%w(i)
    g%w(i) = seen + 1000.0d0
""",
        setup="""
  do j = 0, 2
    g%w(j) = 10.0d0 * j + 1.0d0
  end do
""",
        after="g%w",
        i=0,
        seen=1.0,
        result=[1001.0, 11.0, 21.0],
    ),
    # A module member written whole then read by element, a local one used only whole.
    "static_member_used_whole": dict(
        types="""
  type :: box
    real(8) :: w(0:2)
  end type box
  type(box) :: g
""",
        declarations="    type(box) :: loc",
        body="""
    loc%w = g%w + 1.0d0
    g%w = 2*loc%w
    seen = g%w(i)
""",
        setup="""
  do j = 0, 2
    g%w(j) = 10.0d0 * j + 1.0d0
  end do
""",
        after="g%w",
        i=0,
        seen=4.0,
        result=[4.0, 24.0, 44.0],
    ),
    "dummy_record_member": dict(
        types="""
  type :: box
    real(8), allocatable :: k(:)
  end type box
""",
        dummies="d, ",
        declarations="    type(box), intent(inout) :: d",
        body="""
    seen = d%k(i)
    d%k(i) = seen + 1000.0d0
""",
        local="  type(box) :: d",
        actuals="d, ",
        setup="""
  allocate(d%k(0:2))
  do j = 0, 2
    d%k(j) = 10.0d0 * j + 1.0d0
  end do
""",
        after="d%k",
        i=0,
        seen=1.0,
        result=[1001.0, 11.0, 21.0],
    ),
    # One unallocated and one zero-size member: neither may trip the lower bound test.
    "module_record_array_member": dict(
        types="""
  type :: box
    real(8), allocatable :: k(:)
  end type box
  type(box) :: g(3)
""",
        body="""
    seen = g(1)%k(i)
    g(1)%k(i) = seen + 1000.0d0
""",
        setup="""
  if (.not. allocated(g(1)%k)) allocate(g(1)%k(3))
  if (.not. allocated(g(3)%k)) allocate(g(3)%k(5:4))
  g(1)%k = [1.0d0, 11.0d0, 21.0d0]
""",
        after="g(1)%k",
        i=1,
        seen=1.0,
        result=[1001.0, 11.0, 21.0],
    ),
    "dummy_record_array_member": dict(
        types="""
  type :: box
    real(8), allocatable :: k(:)
  end type box
""",
        dummies="s, ",
        declarations="    type(box), intent(inout) :: s(3)",
        body="""
    seen = s(1)%k(i)
    s(1)%k(i) = seen + 1000.0d0
""",
        local="  type(box) :: s(3)",
        actuals="s, ",
        setup="""
  allocate(s(1)%k(3))
  allocate(s(3)%k(5:4))
  s(1)%k = [1.0d0, 11.0d0, 21.0d0]
""",
        after="s(1)%k",
        i=1,
        seen=1.0,
        result=[1001.0, 11.0, 21.0],
    ),
    # A static record array inside a dummy, records and member both from 0.
    "dummy_static_record_array": dict(
        types="""
  type :: cell
    real(8) :: x
    real(8) :: w(0:2)
  end type cell
  type :: box
    type(cell) :: recs(0:2)
  end type box
""",
        dummies="s, ",
        declarations="    type(box), intent(inout) :: s",
        body="""
    seen = s%recs(i)%x + s%recs(i)%w(i)
    s%recs(i)%w(i) = seen + 1000.0d0
""",
        local="  type(box) :: s",
        actuals="s, ",
        setup="""
  do j = 0, 2
    s%recs(j)%x = 100.0d0 * j + 5.0d0
    do m = 0, 2
      s%recs(j)%w(m) = 10.0d0 * j + m
    end do
  end do
""",
        after="[s%recs(0)%w(0), s%recs(1)%x, s%recs(2)%w(2)]",
        i=0,
        seen=5.0,
        result=[1005.0, 105.0, 22.0],
    ),
}

OPTIONAL = dict(dummies="", declarations="", local="", actuals="")


def _libraries(case: dict, tmp_path, library: str):
    """The two libraries of ``case``. ``library`` names them: one process loads two of the same name only once."""
    case = {**OPTIONAL, **case}
    source = MODULE.format(**case)
    _builder, _sdfg, so_path, binding = _build_module(source, library, "lb_mod::kern", tmp_path)
    sdfg_driver = DRIVER.format(
        name="run_sdfg",
        only=f"\n  use {library}_dace_bindings, only: {library}_dace, {library}_dace_finalize",
        call=f"{library}_dace",
        finalize=f"  call {library}_dace_finalize()",
        **{k: case[k] for k in ("local", "setup", "actuals", "after")},
    )
    ref_driver = DRIVER.format(
        name="run_ref",
        only="",
        call="kern",
        finalize="",
        **{k: case[k] for k in ("local", "setup", "actuals", "after")},
    )
    return _link_pair(source, library, sdfg_driver, ref_driver, so_path, binding, tmp_path), tmp_path


def _call(run, i: int) -> tuple[float, np.ndarray]:
    seen = ctypes.c_double(0.0)
    after = np.zeros(3)
    run(ctypes.c_int(i), ctypes.byref(seen), after.ctypes.data_as(ctypes.c_void_p))
    return seen.value, after


# Reproducer (never remove): g%k(0:n), w(0:2) and recs(0:2) indexed from 1, bindings/ and bridge/extract_vars.cpp
@pytest.mark.parametrize("name", list(CASES))
def test_members_and_records_are_read_and_written_at_their_own_index(tmp_path, name):
    case = CASES[name]
    (sdfg_lib, ref_lib), _ = _libraries(case, tmp_path, f"lb_{name}")
    for run in (ref_lib.run_ref, sdfg_lib.run_sdfg):
        seen, after = _call(run, case["i"])
        assert seen == case["seen"]
        np.testing.assert_array_equal(after, case["result"])


# Reproducer (never remove): a record member from 0 packed from 1 with no error, bindings/
@pytest.mark.parametrize(
    ("name", "member", "record"),
    [("module_record_array_member", "g%k", "g"), ("dummy_record_array_member", "s%k", "s")],
    ids=["module", "dummy"],
)
def test_a_record_member_from_zero_stops_the_program_and_is_named(tmp_path, name, member, record):
    case = dict(CASES[name])
    case["setup"] = f"""
  allocate({record}(1)%k(0:2))
  {record}(1)%k = 0.0d0
"""
    library = f"lb_stop_{record}"
    _libraries(case, tmp_path, library)
    script = (
        "import ctypes, sys; lib = ctypes.CDLL(sys.argv[1]); out = (ctypes.c_double * 3)(); "
        "lib.run_sdfg(ctypes.c_int(1), ctypes.byref(ctypes.c_double()), out)"
    )
    run = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "sdfg_build" / f"{library}_sdfg.so")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode != 0
    assert f"{member}: a lower bound other than 1 is not supported" in run.stderr
