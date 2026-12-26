# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug 3: two sources with the same stem wrote the same .hlfir, so one translation unit was lost."""

import pytest

from dace_fortran.emit_hlfir import emit


def test_two_sources_with_one_stem_are_an_error(tmp_path):
    sources = []
    for folder in ("ocean", "atmosphere"):
        (tmp_path / folder).mkdir()
        sources.append(tmp_path / folder / "util.f90")
        sources[-1].write_text(f"module {folder}_util\nend module {folder}_util\n")
    with pytest.raises(ValueError, match="same stem"):
        emit(sources=sources, out_dir=tmp_path / "hlfir")
