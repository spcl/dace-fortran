# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Relative paths, file modes, ``!=`` in ``#if`` and nested shape symbols."""

import json
import stat

import dace
import pytest

from dace_fortran import preprocess_cli
from dace_fortran.acc_residency import collect_evidence
from dace_fortran.build import build_sdfg, build_sdfg_from_files
from dace_fortran.builder.scalar_shape_symbol_cleanup import RemoveScalarFortranShapeSymbols
from dace_fortran.emit_hlfir import parse_compile_commands

SOURCE = """
subroutine run(a)
  real(8), intent(inout) :: a(4)
  a = a + 1.0d0
end subroutine run
"""


def test_cpp_not_equal_selects_its_arm():
    source = "subroutine run(a)\n  real :: a(4)\n#if VERSION != 3\n!$acc data present(a)\n#endif\nend subroutine run\n"
    assert list(collect_evidence(source, "run")) == ["a"]


def test_inplace_rewrite_keeps_the_file_mode(tmp_path):
    path = tmp_path / "kernel.f90"
    path.write_text("x = y**2.0\n")
    path.chmod(0o644)
    assert preprocess_cli.main(["--in", str(path), "--inplace", "--rewrite-integer-powers"]) == 0
    assert path.read_text() == "x = (y*y)\n"
    assert stat.S_IMODE(path.stat().st_mode) == 0o644


def test_compile_commands_paths_are_relative_to_their_directory(tmp_path):
    (tmp_path / "kernel.f90").write_text(SOURCE)
    database = tmp_path / "compile_commands.json"
    database.write_text(
        json.dumps([{"directory": str(tmp_path), "file": "kernel.f90", "command": "gfortran -Iinc -c kernel.f90"}])
    )
    assert parse_compile_commands(database) == [(tmp_path / "kernel.f90", [str(tmp_path / "inc")], [])]


def test_relative_out_dir_builds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert build_sdfg(SOURCE, entry="run", out_dir="scratch").arrays["a"].shape == (4,)


def test_files_sharing_a_base_name_are_refused(tmp_path):
    paths = [tmp_path / "one" / "kernel.f90", tmp_path / "two" / "kernel.f90"]
    for path in paths:
        path.parent.mkdir()
        path.write_text(SOURCE)
    with pytest.raises(ValueError, match="share a base name"):
        build_sdfg_from_files(paths, entry="run")


def test_nested_shape_symbols_are_reported():
    inner = dace.SDFG("inner")
    inner.add_scalar("n", dace.int32)
    inner.add_symbol("n_d0", dace.int32)
    inner.add_state()
    outer = dace.SDFG("outer")
    outer.add_state().add_nested_sdfg(inner, set(), set())
    assert RemoveScalarFortranShapeSymbols().apply_pass(outer, {}) == {"n_d0"}
