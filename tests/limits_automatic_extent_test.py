# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An automatic array keeps the extent it had at entry when the kernel changes the variable that sized it."""

from pathlib import Path

import numpy as np
import pytest

from dace_fortran.bindings.block_builders import _extra_local_symbols
from dace_fortran.bindings.flatten_plan import FlattenPlan
from dace_fortran.bindings.fortran_interface import OriginalArg, OriginalInterface
from dace_fortran.bindings.frozen_signature import FrozenArg, FrozenArgKind, FrozenSignature
from dace_fortran.external import Arg, ArgKind, Intent, clear_external_registry, keep_external
from tests._util import build_sdfg

SOURCE = """
module {name}_mod
  implicit none
  type :: t_s
    integer :: n = 4
  end type t_s
  type(t_s) :: g
  integer :: m = 4
contains
  subroutine kern({dummies}length, total)
{declarations}
    integer, intent(out) :: length
    real(8), intent(out) :: total
    real(8) :: w({extent})
    {extent} = {extent} - 2
    w = 1.0d0
    length = size(w)
    total = sum(w) + 10 * {extent}
  end subroutine kern
end module {name}_mod
"""

CASES = {
    "auto_extent_dummy": ("k, ", "    integer, intent(inout) :: k", "k", {"k": 4, "m": 4}, "k"),
    "auto_extent_module": ("", "", "m", {"m": 4}, "m"),
    "auto_extent_member": ("", "", "g%n", {"g_n": 4, "m": 4}, "g_n"),
}


def _scalars(sdfg, **values: int) -> dict:
    """A written scalar that is no symbol is a length-1 array of the call, a symbol passes by value."""
    return {name: np.array([v], dtype=np.int32) if name in sdfg.arrays else v for name, v in values.items()}


def _returned(sdfg, arguments: dict, name: str) -> int:
    """The value the call hands back for ``name``: in its own array, or for a symbol in ``__return_0``."""
    return arguments[name][0] if name in sdfg.arrays else arguments["__return_0"][0]


@pytest.mark.parametrize("name", list(CASES))
def test_an_automatic_array_keeps_its_entry_extent(tmp_path: Path, name: str):
    dummies, declarations, extent, inputs, written = CASES[name]
    source = SOURCE.format(name=name, dummies=dummies, declarations=declarations, extent=extent)
    sdfg = build_sdfg(source, tmp_path, name=name, entry=f"{name}_mod::kern").build()
    length, total = np.zeros(1, dtype=np.int32), np.zeros(1)
    arguments = _scalars(sdfg, **inputs)
    if "__return_0" in sdfg.arrays:
        arguments["__return_0"] = np.zeros(1, dtype=np.int32)
    sdfg(length=length, total=total, **arguments)
    assert length[0] == 4
    assert total[0] == 4 + 10 * 2
    assert _returned(sdfg, arguments, written) == 2


EXPLICIT_SHAPE_SOURCE = """
subroutine kern(n, x, length)
  implicit none
  integer, intent(inout) :: n
  real(8), intent(inout) :: x(n)
  integer, intent(out) :: length
  n = n - 2
  x = 1.0d0
  length = size(x)
end subroutine kern
"""


def test_an_explicit_shape_dummy_keeps_its_entry_extent(tmp_path: Path):
    sdfg = build_sdfg(EXPLICIT_SHAPE_SOURCE, tmp_path, name="kern").build()
    x, length = np.zeros(4), np.zeros(1, dtype=np.int32)
    sdfg(n=4, x=x, length=length)
    assert length[0] == 4
    np.testing.assert_array_equal(x, [1.0, 1.0, 1.0, 1.0])


LOWER_BOUND_SOURCE = """
module shifted_mod
  implicit none
  integer :: m = 4
contains
  subroutine kern(length, total)
    integer, intent(out) :: length
    real(8), intent(out) :: total
    real(8) :: w(m:m + 3)
    m = m - 2
    w = 1.0d0
    length = size(w)
    total = sum(w) + 10 * lbound(w, 1) + 100 * m
  end subroutine kern
end module shifted_mod
"""


def test_an_automatic_array_keeps_its_entry_lower_bound(tmp_path: Path):
    sdfg = build_sdfg(LOWER_BOUND_SOURCE, tmp_path, name="shifted", entry="shifted_mod::kern").build()
    length, total = np.zeros(1, dtype=np.int32), np.zeros(1)
    arguments = _scalars(sdfg, m=4)
    sdfg(length=length, total=total, **arguments)
    assert length[0] == 4
    assert total[0] == 4 + 10 * 4 + 100 * 2
    assert arguments["m"][0] == 2


# The callee's array has the size ``m`` had when it was called. Read again after ``n = n + 2`` it overruns the array.
INLINED_SOURCE = """
module inlined_mod
  implicit none
  integer :: m = 4
contains
  subroutine grow(n, length, total)
    integer, intent(inout) :: n
    integer, intent(out) :: length
    real(8), intent(out) :: total
    real(8) :: w(n)
    n = n + 2
    w = 1.0d0
    length = size(w)
    total = sum(w) + 10 * n
  end subroutine grow
  subroutine kern(length, total)
    integer, intent(out) :: length
    real(8), intent(out) :: total
    call grow(m, length, total)
  end subroutine kern
end module inlined_mod
"""


def test_an_inlined_automatic_array_keeps_the_extent_it_was_entered_with(tmp_path: Path):
    sdfg = build_sdfg(INLINED_SOURCE, tmp_path, name="inlined", entry="inlined_mod::kern").build()
    length, total = np.zeros(1, dtype=np.int32), np.zeros(1)
    arguments = _scalars(sdfg, m=4)
    sdfg(length=length, total=total, **arguments)
    assert length[0] == 4
    assert total[0] == 4 + 10 * 6
    assert arguments["m"][0] == 6


RESIZED_DUMMY_SOURCE = """
module resized_mod
  implicit none
  integer :: m = 4
contains
  subroutine kern(x, length)
    real(8), intent(inout) :: x(m)
    integer, intent(out) :: length
    m = m - 2
    x = 1.0d0
    length = size(x)
  end subroutine kern
end module resized_mod
"""


def test_a_dummy_sized_by_a_written_module_variable_keeps_the_extent_passed(tmp_path: Path):
    sdfg = build_sdfg(RESIZED_DUMMY_SOURCE, tmp_path, name="resized", entry="resized_mod::kern").build()
    assert [str(extent) for extent in sdfg.arrays["x"].shape] == ["x_d0"]
    x, length = np.zeros(4), np.zeros(1, dtype=np.int32)
    arguments = _scalars(sdfg, m=4)
    sdfg(x=x, length=length, x_d0=4, **arguments)
    assert length[0] == 4
    np.testing.assert_array_equal(x, [1.0, 1.0, 1.0, 1.0])
    assert arguments["m"][0] == 2


# The size is written after the last use of the array it sizes, which must not stop the build.
WRITTEN_LATE_SOURCE = """
module late_mod
  implicit none
  integer :: m = 4
contains
  subroutine kern(total)
    real(8), intent(out) :: total
    real(8) :: w(m)
    w = 1.0d0
    total = sum(w)
    m = m - 2
  end subroutine kern
end module late_mod
"""


def test_a_size_written_after_the_last_use_of_its_array_builds(tmp_path: Path):
    sdfg = build_sdfg(WRITTEN_LATE_SOURCE, tmp_path, name="late", entry="late_mod::kern").build()
    total = np.zeros(1)
    arguments = _scalars(sdfg, m=4)
    sdfg(total=total, **arguments)
    assert total[0] == 4
    assert arguments["m"][0] == 2


# ICON's halo exchange takes the sizes of the kernel's own arrays by value or INTENT(IN): the call cannot write them.
EXTERNAL_SOURCE = """
module sized_mod
  implicit none
  integer :: nproma = 4
  interface
    subroutine sync_c(n, m, x) bind(c, name='sync_c')
      use iso_c_binding
      integer(c_int), value :: n
      integer(c_int), intent(in) :: m
      real(c_double), intent(inout) :: x(*)
    end subroutine sync_c
  end interface
contains
  subroutine kern(x, k, total)
    real(8), intent(inout) :: x(nproma)
    integer, intent(inout) :: k
    real(8), intent(out) :: total
    real(8) :: w(nproma), v(k)
    w = x
    call sync_c(nproma, k, w)
    v = 1.0d0
    total = sum(w) + sum(v) + size(x)
  end subroutine kern
end module sized_mod
"""


def test_a_size_an_external_only_reads_stays_on_its_name(tmp_path: Path):
    clear_external_registry()
    size = Arg(kind=ArgKind.SCALAR, dtype="int32", intent=Intent.IN)
    keep_external("sync_c", args=(size, size, Arg(kind=ArgKind.ARRAY, dtype="float64", intent=Intent.INOUT)))
    try:
        sdfg = build_sdfg(EXTERNAL_SOURCE, tmp_path, name="kern", entry="sized_mod::kern").build()
    finally:
        clear_external_registry()
    assert not [name for name in [*sdfg.symbols, *sdfg.arrays] if "_bound_" in name or "_local" in name]


def _sized_signature(array: str, shape: tuple[str, ...]) -> FrozenSignature:
    arg = FrozenArg(fortran_name=array, sdfg_name=array, kind=FrozenArgKind.ARRAY, dtype="float64", rank=1, shape=shape)
    return FrozenSignature(entry="k", mangled="_QPk", args=(arg,), free_symbols=())


# Reproducer (never remove): the bindings declared an unknown extent of a caller's array as 1, block_builders.py
def test_the_bindings_refuse_an_extent_without_a_source():
    dummy = OriginalArg(name="x", fortran_type="real(c_double)", rank=1, shape=(":",), intent="inout")
    iface = OriginalInterface(entry="k", args=(dummy,))
    with pytest.raises(ValueError, match="no source for the extent 'nproma_bound_11' of 'x'"):
        _extra_local_symbols(_sized_signature("x", ("nproma_bound_11",)), iface, FlattenPlan())


def test_the_buffer_of_an_absent_optional_has_extent_one():
    iface = OriginalInterface(entry="k", args=())
    symbols = _extra_local_symbols(_sized_signature("becphi_r", ("nkb_x",)), iface, FlattenPlan())
    assert symbols == [("nkb_x", "integer(c_int)", "1")]
