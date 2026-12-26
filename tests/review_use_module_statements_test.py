# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bugs 33 to 35: MODULE and USE statements were matched by regexes that missed or misread legal spellings."""

import subprocess

from dace_fortran.emit_hlfir import emit
from dace_fortran.preprocess import merge_used_modules


def _write(tmp_path, name, body):
    path = tmp_path / f"{name}.f90"
    path.write_text(body)
    return path


def test_module_statement_with_a_trailing_comment_orders_its_users_after_it(tmp_path):
    user = _write(tmp_path, "user", "subroutine run()\n  use defs\nend subroutine run\n")
    defs = _write(tmp_path, "defs", "module defs ! constants\nend module defs\n")
    out = emit(sources=[user, defs], out_dir=tmp_path / "hlfir")
    assert [p.stem for p in out] == ["defs", "user"]


def test_assignment_to_a_variable_called_user_is_not_a_use_statement(tmp_path):
    first = _write(tmp_path, "first", "subroutine run()\n  integer :: user\n  user = 1\nend subroutine run\n")
    other = _write(tmp_path, "r", "module r\nend module r\n")
    out = emit(sources=[first, other], out_dir=tmp_path / "hlfir")
    assert [p.stem for p in out] == ["first", "r"]


def test_non_intrinsic_use_orders_the_module_first(tmp_path):
    user = _write(tmp_path, "user", "subroutine run()\n  use, non_intrinsic :: defs\nend subroutine run\n")
    defs = _write(tmp_path, "defs", "module defs\nend module defs\n")
    out = emit(sources=[user, defs], out_dir=tmp_path / "hlfir")
    assert [p.stem for p in out] == ["defs", "user"]


def test_non_intrinsic_use_merges_the_module(tmp_path):
    _write(tmp_path, "defs", "module defs\n  integer, parameter :: n = 4\nend module defs\n")
    src = "subroutine run(a)\n  use, non_intrinsic :: defs\n  integer :: a(n)\n  a = n\nend subroutine run\n"
    merged = _write(tmp_path, "merged", merge_used_modules(src, search_dirs=[tmp_path / "defs.f90"]))
    subprocess.check_call(["gfortran", "-fsyntax-only", "-std=f2018", str(merged)], cwd=tmp_path)
