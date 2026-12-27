# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: an allocatable dummy the caller allocated from another bound than the kernel's ALLOCATE was misindexed."""

import subprocess

import pytest

from dace_fortran.bindings import OriginalArg, OriginalInterface
from dace_fortran.bindings.block_builders import _allocate_bound_checks, build_wrapper_body
from dace_fortran.bindings.build_fortran_library import build_fortran_library
from dace_fortran.bindings.flatten_plan import FlattenPlan
from dace_fortran.bindings.frozen_signature import FrozenArg, FrozenArgKind, FrozenSignature, get_frozen_signature
from tests._util import build_sdfg

SOURCE = """
subroutine main(n, x)
  implicit none
  integer, intent(in) :: n
  real(8), allocatable, intent(inout) :: x(:)
  integer :: i
  if (.not. allocated(x)) allocate(x(0:n))
  do i = 0, n
    x(i) = i
  end do
end subroutine main
"""


def _arg(bounds: tuple[str, ...]) -> FrozenArg:
    return FrozenArg(
        fortran_name="x",
        sdfg_name="x",
        kind=FrozenArgKind.ARRAY,
        dtype="float64",
        rank=1,
        shape=("x_d0",),
        alloc_lower_bounds=bounds,
    )


def _wrapper(bounds: tuple[str, ...], optional: bool = False, pointer: bool = False) -> str:
    arg = _arg(bounds)
    free = ("x_allocated",) if pointer else ()
    frozen = FrozenSignature(entry="k", mangled="_QPk", args=(arg,), free_symbols=free)
    assert FrozenSignature.from_dict(frozen.to_dict()).args[0].alloc_lower_bounds == bounds
    dummy = OriginalArg(name="x", fortran_type="real(c_double)", rank=1, shape=(":",), optional=optional)
    n = OriginalArg(name="n", fortran_type="integer(c_int)", rank=0, intent="in")
    return build_wrapper_body(frozen, OriginalInterface(entry="k", args=(n, dummy)), FlattenPlan(entries=()))


# Reproducer (never remove): x allocated from 1 by the caller was indexed from 0, bindings/block_builders.py
@pytest.mark.parametrize("bound", ["0", "-n"])
def test_the_wrapper_stops_on_another_lower_bound_of_an_associated_dummy(bound):
    text = _wrapper((bound,), pointer=True)
    assert f"    if (associated(x)) then\n      if (lbound(x, 1) /= {bound}) then\n" in text
    assert "'x: dimension 1 has lower bound ', lbound(x, 1), &" in text
    assert f"', the kernel allocates it from ', {bound}\n        error stop" in text


# Reproducer (never remove): allocated() of an assumed-shape or POINTER dummy does not compile
@pytest.mark.parametrize("bound", ["1", "?"])
def test_an_assumed_shape_dummy_allocated_from_1_needs_no_check(bound):
    assert "allocated(x)" not in _wrapper((bound,))


def test_another_bound_of_an_assumed_shape_dummy_is_refused():
    with pytest.raises(ValueError, match="x: the kernel ALLOCATEs this dummy from lower bound '0'"):
        _wrapper(("0",))


def test_an_absent_optional_dummy_is_not_asked_for_its_bound():
    assert "    if (present(x)) then\n      if (associated(x)) then\n" in _wrapper(("0",), optional=True, pointer=True)


def test_a_bound_the_wrapper_cannot_read_is_refused():
    with pytest.raises(ValueError, match="x: the kernel ALLOCATEs it from lower bound 'klev'"):
        _wrapper(("klev",), pointer=True)


@pytest.mark.parametrize("lower, stops", [(0, False), (1, True)])
def test_the_check_of_a_pointer_dummy_compiles_and_runs(tmp_path, lower, stops):
    checks = "\n".join(_allocate_bound_checks(_arg(("0",)), "x", "", set(), is_pointer=True))
    source = tmp_path / "check.f90"
    source.write_text(
        "program p\n  use iso_c_binding\n  implicit none\n"
        f"  real(c_double), pointer :: x(:)\n  allocate(x({lower}:3))\n  call check(x)\n"
        "contains\n  subroutine check(x)\n"
        f"    real(c_double), intent(inout), pointer :: x(:)\n{checks}\n  end subroutine\nend program\n"
    )
    program = tmp_path / "check"
    subprocess.run(["gfortran", "-ffree-line-length-none", str(source), "-o", str(program)], check=True)
    assert (subprocess.run([str(program)], check=False).returncode != 0) == stops


# Reproducer (never remove): the bound the offsets were baked from was not recorded, bridge/extract_vars.cpp
def test_the_sdfg_records_the_bound_of_the_allocate(tmp_path):
    sdfg = build_sdfg(SOURCE, tmp_path, name="limit_alloc_if_not", entry="main").build()
    (x,) = [a for a in get_frozen_signature(sdfg).args if a.sdfg_name == "x"]
    assert x.alloc_lower_bounds == ("0",)


ALLOCATING = """
subroutine filled(n, x)
  implicit none
  integer, intent(in) :: n
  real(8), {attribute}, intent(inout) :: x(:)
  integer :: i
  if (.not. {present}(x)) allocate(x(n))
  do i = 1, n
    x(i) = i
  end do
end subroutine filled
"""


# Reproducer (never remove): the wrapper asked allocated() of a dummy it does not declare ALLOCATABLE
@pytest.mark.parametrize("attribute, present", [("allocatable", "allocated"), ("pointer", "associated")])
def test_the_wrapper_of_a_kernel_that_allocates_its_dummy_compiles(tmp_path, attribute, present):
    source = ALLOCATING.format(attribute=attribute, present=present)
    sdfg = build_sdfg(source, tmp_path / "sdfg", name="filled", entry="filled").build()

    assert build_fortran_library(sdfg, out_dir=str(tmp_path / "lib")).so_path.is_file()
