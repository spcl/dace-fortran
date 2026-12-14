# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the ICON build scripts' compile-argument discovery."""

from pathlib import Path

import pytest

from scripts.build_icon_solve_nh_libs import _icon_compile_args


def test_icon_compile_args_require_configured_build(tmp_path: Path):
    # Reproducer (never remove): a missing ICON build used to silently use hardcoded defines
    with pytest.raises(FileNotFoundError, match="no configured ICON build"):
        _icon_compile_args(tmp_path, tmp_path / "build")
