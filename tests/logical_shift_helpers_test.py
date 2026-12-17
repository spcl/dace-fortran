# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for the ISHFT logical-shift helper fallback.

The uses-flag must belong to one module's extraction (not the last extraction on the
thread), and nested SDFGs must not duplicate the definitions in one generated .cpp.
"""

import subprocess
from pathlib import Path

import pytest

from dace_fortran.config_propagation import ConfigPropagation
from dace_fortran.external import (
    apply_external_functions,
    clear_external_registry,
    inline_external,
)
from dace_fortran.external_functions import ExternalFunction
from tests._util import build_sdfg

_DEFINITION = "static DACE_CONSTEXPR DACE_HDFI T logical_left_shift"

ISHFT_SRC = """
subroutine probe_ishft(x, out)
  integer, intent(in) :: x
  integer, intent(out) :: out
  out = ishft(x, 3)
end subroutine
"""

PLAIN_SRC = """
subroutine probe_plain(x, out)
  integer, intent(in) :: x
  integer, intent(out) :: out
  out = x + 1
end subroutine
"""


@pytest.fixture
def fallback_active(monkeypatch):
    """Pin the helper-less dace configuration the fallback targets, also on post-FaCe dace."""
    monkeypatch.setattr("dace_fortran.builder.dace_defines_logical_shift_helpers", lambda: False)


def effective_definitions(code: str) -> int:
    """Definition lines that survive the C preprocessor, i.e. that g++ actually sees."""
    text = "\n".join(line for line in code.splitlines() if not line.lstrip().startswith("#include"))
    out = subprocess.run(
        ["g++", "-E", "-P", "-x", "c++", "-std=c++20", "-"],
        input=text,
        text=True,
        capture_output=True,
        check=True,
    )
    return out.stdout.count(_DEFINITION)


def test_interleaved_extraction_keeps_the_uses_flag_per_module(fallback_active, tmp_path: Path):
    a = build_sdfg(ISHFT_SRC, tmp_path / "a", name="probe_ishft")
    b = build_sdfg(PLAIN_SRC, tmp_path / "b", name="probe_plain")  # extracts after a, before a.build()
    assert not b.module.uses_logical_shift_helpers()
    assert a.module.uses_logical_shift_helpers()

    sdfg = a.build()
    assert _DEFINITION in sdfg.global_code["frame"].code
    code = sdfg.generate_code()[0].clean_code
    assert code.count(_DEFINITION) == 1
    assert effective_definitions(code) == 1


def test_config_propagation_defines_the_helpers_once(fallback_active, tmp_path: Path):
    sdfg = build_sdfg(ISHFT_SRC, tmp_path / "build", name="probe_ishft").build()
    root = ConfigPropagation({"x": [0, 1]}, str(tmp_path / "variants")).apply_pass(sdfg, {})

    code = root.generate_code()[0].clean_code
    assert code.count(_DEFINITION) == 3, "two variants + generic all land in one .cpp"
    assert effective_definitions(code) == 1


CALLEE_SRC = """
module shift_mod
contains
subroutine shift_it(arr, n)
  use iso_c_binding
  implicit none
  integer(c_int), value :: n
  integer(c_int), intent(inout) :: arr(n)
  integer :: i
  do i = 1, n
    arr(i) = ishft(arr(i), 1)
  end do
end subroutine
end module
"""

CALLER_SRC = """
module caller_mod
contains
subroutine caller(arr, n, extra)
  use iso_c_binding
  implicit none
  integer(c_int), value :: n
  integer(c_int), intent(inout) :: arr(n)
  integer(c_int), intent(out) :: extra
  interface
    subroutine shift_it(arr, n) bind(c, name="shift_it")
      use iso_c_binding
      integer(c_int), value :: n
      integer(c_int), intent(inout) :: arr(n)
    end subroutine
  end interface
  extra = ishft(n, 2)
  call shift_it(arr, n)
end subroutine
end module
"""


def test_inline_external_defines_the_helpers_once(fallback_active, tmp_path: Path):
    clear_external_registry()
    callee = build_sdfg(CALLEE_SRC, tmp_path / "callee", name="shift_it", entry="shift_mod::shift_it").build()
    clear_external_registry()
    try:
        apply_external_functions([ExternalFunction("shift_it")])
        caller = build_sdfg(CALLER_SRC, tmp_path / "caller", name="caller", entry="caller_mod::caller").build()
        assert inline_external(caller, "shift_it", callee_sdfg=callee) == 1
    finally:
        clear_external_registry()

    code = caller.generate_code()[0].clean_code
    assert code.count(_DEFINITION) == 2, "caller + inlined callee land in one .cpp"
    assert effective_definitions(code) == 1


def test_gate_present_attaches_nothing(monkeypatch, tmp_path: Path):
    monkeypatch.setattr("dace_fortran.builder.dace_defines_logical_shift_helpers", lambda: True)
    sdfg = build_sdfg(ISHFT_SRC, tmp_path, name="probe_ishft").build()
    assert all(_DEFINITION not in block.code for block in sdfg.global_code.values())
