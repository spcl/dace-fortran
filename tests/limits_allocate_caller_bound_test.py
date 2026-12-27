# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Limit: an in-kernel ALLOCATE of a caller-owned array whose bound is a record member or an array element aborted
every call, with enough caller storage too."""

import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg

MEMBER_SOURCE = """
module caller_bound_mod
  implicit none
  type :: holder
    integer :: n = 0
    real(8), allocatable :: k(:)
  end type holder
  type(holder) :: g
contains
  subroutine fill_written(n, total)
    integer, intent(in) :: n
    real(8), intent(out) :: total
    g%n = n + 1
    allocate(g%k(g%n))
    g%k = 1.0d0
    total = sum(g%k)
  end subroutine fill_written
  subroutine fill_element(cnt, total)
    integer, intent(inout) :: cnt(3)
    real(8), intent(out) :: total
    cnt(2) = cnt(2) + 1
    allocate(g%k(cnt(2)))
    g%k = 1.0d0
    total = sum(g%k)
  end subroutine fill_element
end module caller_bound_mod
"""

# The kernel writes the element before the ALLOCATE: its value at entry would let a too-small buffer pass.
EXTENT_SOURCE = """
subroutine main(i, cnt, x)
  implicit none
  integer, intent(in) :: i
  integer, intent(inout) :: cnt(3)
  integer, allocatable, intent(inout) :: x(:)
  cnt({sub}) = cnt({sub}) + 1
  deallocate(x)
  allocate(x(cnt({sub})))
  x = 7
end subroutine main
"""

LBOUND_SOURCE = """
subroutine main(lo, x)
  implicit none
  integer, intent(inout) :: lo(2)
  integer, allocatable, intent(inout) :: x(:)
  lo(2) = lo(2) - 1
  deallocate(x)
  allocate(x(lo(2):lo(2) + 3))
  x = 7
end subroutine main
"""

CALL_SAVED = """
import pickle
import sys
import dace
import dace_fortran  # registers the builder's library nodes for code generation
with open(sys.argv[2], "rb") as args:
    dace.SDFG.from_file(sys.argv[1])(**pickle.load(args))
print("no abort")
"""


def _assert_aborts(sdfg, tmp_path: Path, args: dict, message: str) -> None:
    """The call ``sdfg(**args)`` stops with ``message``. It runs in a child, an abort would kill the test process."""
    saved, pickled = tmp_path / "kernel.sdfg", tmp_path / "args.pkl"
    sdfg.save(str(saved))
    pickled.write_bytes(pickle.dumps(args))
    run = subprocess.run(
        [sys.executable, "-c", CALL_SAVED, str(saved), str(pickled)],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode != 0
    assert message in run.stdout
    assert "no abort" not in run.stdout


def _member_call(entry: str, size: int) -> dict:
    """The arguments of ``entry`` with ``size`` elements of ``g%k``, which needs 3."""
    args = {"total": np.zeros(1), "g_k": np.zeros(size), "g_k_d0": size, "offset_g_k_d0": 1}
    if entry == "fill_written":
        args["n"] = 2
    else:
        args["cnt"] = np.array([2, 2, 2], dtype=np.int32)
    return args


# Reproducer (never remove): a member or element extent of a module record's ALLOCATE aborted, bridge/ast/dispatch.cpp
@pytest.mark.parametrize("entry", ["fill_written", "fill_element"])
def test_a_member_is_allocated_within_the_caller_storage(tmp_path: Path, entry: str):
    sdfg = build_sdfg(MEMBER_SOURCE, tmp_path, name=entry, entry=f"caller_bound_mod::{entry}").build()
    args = _member_call(entry, 3)
    sdfg(**args)
    assert args["total"][0] == 3.0
    np.testing.assert_array_equal(args["g_k"], [1.0, 1.0, 1.0])


@pytest.mark.parametrize("entry", ["fill_written", "fill_element"])
def test_a_member_that_needs_more_than_the_caller_storage_stops(tmp_path: Path, entry: str):
    sdfg = build_sdfg(MEMBER_SOURCE, tmp_path, name=entry, entry=f"caller_bound_mod::{entry}").build()
    message = "'g_k' (dimension 0) needs more storage than the caller provided"
    _assert_aborts(sdfg, tmp_path, _member_call(entry, 2), message)


def _extent_call(size: int) -> dict:
    cnt = np.array([2, 2, 2], dtype=np.int32)
    x = np.zeros(size, dtype=np.int32)
    return {"i": 2, "cnt": cnt, "x": x, "x_d0": size, "offset_x_d0": 1}


# Reproducer (never remove): `allocate(x(cnt(i)))` aborted whatever the caller provided, bridge/ast/dispatch.cpp
@pytest.mark.parametrize("sub", ["i", "2"])
def test_an_element_extent_within_the_caller_storage_runs(tmp_path: Path, sub: str):
    sdfg = build_sdfg(EXTENT_SOURCE.format(sub=sub), tmp_path, name="main").build()
    args = _extent_call(3)
    sdfg(**args)
    np.testing.assert_array_equal(args["x"], [7, 7, 7])
    np.testing.assert_array_equal(args["cnt"], [2, 3, 2])


@pytest.mark.parametrize("sub", ["i", "2"])
def test_an_element_extent_beyond_the_caller_storage_stops(tmp_path: Path, sub: str):
    sdfg = build_sdfg(EXTENT_SOURCE.format(sub=sub), tmp_path, name="main").build()
    message = "'x' (dimension 0) needs more storage than the caller provided"
    _assert_aborts(sdfg, tmp_path, _extent_call(2), message)


def _lbound_call(lo2: int) -> dict:
    lo = np.array([0, lo2], dtype=np.int32)
    return {"lo": lo, "x": np.zeros(4, dtype=np.int32), "x_d0": 4, "offset_x_d0": 1}


# Reproducer (never remove): a lower bound read from an element aborted whatever it was, bridge/ast/dispatch.cpp
def test_an_element_lower_bound_equal_to_the_caller_one_runs(tmp_path: Path):
    sdfg = build_sdfg(LBOUND_SOURCE, tmp_path, name="main").build()
    args = _lbound_call(2)
    sdfg(**args)
    np.testing.assert_array_equal(args["x"], [7, 7, 7, 7])


def test_an_element_lower_bound_other_than_the_caller_one_stops(tmp_path: Path):
    sdfg = build_sdfg(LBOUND_SOURCE, tmp_path, name="main").build()
    message = "gives lower bound 0, the caller buffer starts at 1"
    _assert_aborts(sdfg, tmp_path, _lbound_call(1), message)
