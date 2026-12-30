# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: the kernel's DEALLOCATE of storage the caller owns, and its assignment of a pointer of the caller, were
silently not handed back."""

import pytest

from dace_fortran.bindings import OriginalInterface, emit_bindings
from dace_fortran.bindings.flatten_plan import FlattenPlan
from dace_fortran.bindings.frozen_signature import get_frozen_signature
from tests._util import build_sdfg

SOURCE = """
module state_mod
  implicit none
  type box
    real(8), allocatable :: w(:)
  end type
  type plain
    real(8) :: v
  end type
  real(8), allocatable :: g(:)
  real(8), allocatable :: s
  real(8), pointer :: gp(:) => null()
  type(box) :: r
  type(plain), allocatable :: recs(:)
end module

module m
  implicit none
contains
  subroutine k({dummies}out)
    use state_mod
{declarations}
    real(8), intent(out) :: out
{body}
  end subroutine
end module
"""

# name -> (dummies, their declarations, body, the storage the refusal names; None: nothing is lost)
CASES = {
    "module_array": ("", "", "    out = sum(g)\n    deallocate(g)", "g"),
    "module_scalar": ("", "", "    out = s\n    deallocate(s)", "s"),
    "pointer_module_array": ("", "", "    out = sum(gp)\n    deallocate(gp)", "gp"),
    "record_array": ("", "", "    out = recs(1) % v\n    deallocate(recs)", "recs"),
    "record_member": ("", "", "    out = sum(r % w)\n    deallocate(r % w)", "r%w"),
    "dummy_member": ("t, ", "    type(box), intent(inout) :: t", "    out = sum(t % w)\n    deallocate(t % w)", "t%w"),
    "allocatable_dummy": (
        "x, ",
        "    real(8), allocatable, intent(inout) :: x(:)",
        "    out = sum(x)\n    deallocate(x)",
        "x",
    ),
    "pointer_dummy": ("x, ", "    real(8), pointer :: x(:)", "    out = sum(x)\n    deallocate(x)", "x"),
    "reallocated": (
        "",
        "",
        "    deallocate(g)\n    allocate(g(3))\n    g = 1.0d0\n    out = sum(g)",
        None,
    ),
    "assigned_again": (
        "b, ",
        "    real(8), intent(in) :: b(3)",
        "    deallocate(g)\n    g = b\n    out = sum(g)",
        None,
    ),
    "released_again": (
        "",
        "",
        "    deallocate(g)\n    allocate(g(3))\n    g = 1.0d0\n    out = sum(g)\n    deallocate(g)",
        "g",
    ),
    "allocated_again_in_one_branch": (
        "n, ",
        "    integer, intent(in) :: n",
        "    out = sum(g)\n    deallocate(g)\n    if (n > 0) allocate(g(3))",
        "g",
    ),
    "released_if_allocated_then_allocated": (
        "",
        "",
        "    if (allocated(g)) deallocate(g)\n    allocate(g(3))\n    g = 1.0d0\n    out = sum(g)",
        None,
    ),
    "local": (
        "",
        "    real(8), allocatable :: t(:)",
        "    allocate(t(3))\n    t = 1.0d0\n    out = sum(t)\n    deallocate(t)",
        None,
    ),
}

LOCAL_POINTER = "    real(8), pointer :: p(:)"
CASES |= {
    "local_pointer_with_its_own_memory": (
        "",
        LOCAL_POINTER,
        "    allocate(p(3))\n    p = 1.0d0\n    out = sum(p)\n    deallocate(p)",
        None,
    ),
    "local_pointer_not_released": ("", LOCAL_POINTER, "    p => gp\n    out = sum(p)", None),
}
COMPONENT_SOURCE = """
module m_component
  implicit none
  type holder
    real(8), pointer :: w(:) => null()
  end type
  type(holder) :: kept
contains
  subroutine k(a, out)
    real(8), target :: a(3)
    real(8), intent(out) :: out
    kept % w => a
    out = kept % w(2)
  end subroutine
end module
"""
RELEASES_THROUGH_A_LOCAL_POINTER = {
    "always": "    p => gp\n    out = sum(p)\n    deallocate(p)",
    "in_a_branch": "    out = 1.0d0\n    if (out > 0.0d0) then\n      p => gp\n      deallocate(p)\n    end if",
}
ASSOCIATIONS = {
    "module_pointer": ("a, ", "    real(8), target :: a(3)", "    gp => a\n    out = gp(1)", "gp"),
    "module_pointer_in_one_branch": (
        "a, n, ",
        "    real(8), target :: a(3)\n    integer, intent(in) :: n",
        "    out = a(1)\n    if (n > 0) gp => a",
        "gp",
    ),
    "nullified_module_pointer": ("", "", "    out = sum(gp)\n    nullify(gp)", "gp"),
    "pointer_dummy": (
        "a, x, ",
        "    real(8), target :: a(3)\n    real(8), pointer :: x(:)",
        "    x => a\n    out = x(1)",
        "x",
    ),
    "intent_out_dummy": (
        "x, ",
        "    real(8), pointer, intent(out) :: x(:)",
        "    out = 1.0d0\n    nullify(x)",
        "x",
    ),
    "local_pointer": ("a, ", "    real(8), target :: a(3)\n" + LOCAL_POINTER, "    p => a\n    out = p(1)", None),
}


# Reproducer (never remove): the caller found its storage still allocated after the call,
# passes/RecordCallerDeallocations.cpp
@pytest.mark.parametrize("case", CASES)
def test_bindings_are_refused_for_a_deallocate_of_the_callers_storage(tmp_path, case):
    _expect_refusal(tmp_path, *CASES[case], "DEALLOCATE of '{}' is not handed back")


@pytest.mark.parametrize("case", RELEASES_THROUGH_A_LOCAL_POINTER)
def test_a_release_through_a_local_pointer_stops_the_build(tmp_path, case):
    source = SOURCE.format(dummies="", declarations=LOCAL_POINTER, body=RELEASES_THROUGH_A_LOCAL_POINTER[case])
    with pytest.raises(RuntimeError, match="after the pointer assignment ``p => gp``"):
        build_sdfg(source, tmp_path, name="local_release", entry="m::k").build()


# Reproducer (never remove): the caller's pointer kept its old target, passes/RecordCallerDeallocations.cpp
@pytest.mark.parametrize("case", ASSOCIATIONS)
def test_bindings_are_refused_for_an_assignment_of_the_callers_pointer(tmp_path, case):
    _expect_refusal(tmp_path, *ASSOCIATIONS[case], "the pointer '{}' is not handed back")


# Reproducer (never remove): ICON's ocean solver, which keeps its arguments in a module record, was refused,
# passes/RecordCallerDeallocations.cpp
def test_an_assignment_of_a_pointer_component_warns(tmp_path, capfd):
    sdfg = build_sdfg(COMPONENT_SOURCE, tmp_path, name="component", entry="m_component::k").build()
    assert not get_frozen_signature(sdfg).unbindable_locals
    assert "the pointer 'kept%w' is not handed back" in capfd.readouterr().err


def _expect_refusal(tmp_path, dummies, declarations, body, lost, message):
    source = SOURCE.format(dummies=dummies, declarations=declarations, body=body)
    sdfg = build_sdfg(source, tmp_path, name="caller_storage", entry="m::k").build()
    frozen = get_frozen_signature(sdfg)
    if lost is None:
        assert not frozen.unbindable_locals
        return
    with pytest.raises(ValueError, match=message.format(lost)):
        emit_bindings(frozen, OriginalInterface(entry="k", args=()), FlattenPlan(entries=()), tmp_path / "k.f90")
