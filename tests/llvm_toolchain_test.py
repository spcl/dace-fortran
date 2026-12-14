# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for :mod:`dace_fortran.llvm_toolchain`."""

from pathlib import Path

import pytest

from dace_fortran.llvm_toolchain import intrinsic_modules_path


def test_intrinsic_modules_path_requires_include_flang_layout(tmp_path: Path):
    # Reproducer (never remove): a prefix without include/flang used to fall back to a guessed path
    (tmp_path / "bin").mkdir()
    flang = tmp_path / "bin" / "flang"
    flang.write_text("")
    with pytest.raises(FileNotFoundError, match="intrinsic modules not found"):
        intrinsic_modules_path(str(flang))
    modules = tmp_path / "include" / "flang"
    modules.mkdir(parents=True)
    (modules / "iso_c_binding.mod").write_text("")
    assert intrinsic_modules_path(str(flang)) == modules
