# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: a component default with differing elements stopped the build even where nothing could see it."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg, f2py_compile, have_flang

pytestmark = pytest.mark.skipif(not have_flang(), reason="flang-new not available")

SRC = """
module m
  implicit none
  type t
    real(8) :: x = 0.5d0
    real(8) :: v(0:1, 3) = reshape([1d0, 2d0, 3d0, 4d0, 5d0, 6d0], [2, 3])
  end type
contains
  subroutine local_record(r)
    real(8), intent(out) :: r
    type(t) :: loc
    loc%x = loc%x + 1
    r = loc%x
  end subroutine

  subroutine out_dummy(r, seen)
    real(8), intent(out) :: r
    real(8), intent(out) :: seen(0:1, 3)
    type(t) :: s
    call reset(s, r)
    seen = s%v
  end subroutine

  subroutine reset(s, r)
    type(t), intent(out) :: s
    real(8), intent(out) :: r
    r = s%x
  end subroutine
end module
"""


# Reproducer (never remove): "default of component 'v' ... has differing elements" for a `v` that is never used,
# passes/FlattenStructs.cpp
def test_an_unused_member_of_a_local_record_needs_no_default(tmp_path: Path) -> None:
    sdfg = build_sdfg(SRC, tmp_path, name="default_unused_member", entry="m::local_record").build()
    r = np.zeros(1)
    sdfg(r=r)
    assert r[0] == 1.5


# Reproducer (never remove): INTENT(OUT) of a scalar record could not apply an array default with differing elements,
# passes/FlattenStructs.cpp
def test_intent_out_applies_an_array_default_element_by_element(tmp_path: Path) -> None:
    ref_r, ref_seen = f2py_compile(SRC, tmp_path / "ref", "ref_default", only=("out_dummy",)).m.out_dummy()

    sdfg = build_sdfg(SRC, tmp_path, name="default_out_dummy", entry="m::out_dummy").build()
    r = np.zeros(1)
    seen = np.zeros((2, 3), order="F")
    sdfg(r=r, seen=seen)
    assert r[0] == ref_r
    np.testing.assert_array_equal(seen, ref_seen)
