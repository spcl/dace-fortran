# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The package runs on DaCe or DaCe extended: what needs the second says so, and an unusable install is an error."""

from importlib import metadata

import dace
import pytest

import dace_fortran
from dace_fortran import extended
from dace_fortran.pipelines import declare_small_dimensions, optimize


@pytest.fixture
def upstream(monkeypatch):
    monkeypatch.setattr(extended, "available", lambda: False)


def test_versioning_loops_on_upstream_dace_names_the_extra(upstream):
    sdfg = dace.SDFG("empty")
    sdfg.add_state()
    with pytest.raises(ImportError, match=r"optimize\(version_loops=True\).*dace-fortran\[dace-extended\]"):
        optimize(sdfg, version_loops=True)


def test_small_dimensions_on_upstream_dace_name_the_extra(upstream):
    sdfg = dace.SDFG("sized")
    sdfg.add_symbol("a_d0", dace.int64)
    sdfg.add_array("a", ["a_d0"], dace.float64)
    with pytest.raises(ImportError, match=r"dace-fortran\[dace-extended\]"):
        declare_small_dimensions(sdfg, {"a": [0]})


@pytest.mark.parametrize(
    ("installed", "message"),
    [({"dace", "dace-extended"}, "both install"), (set(), "needs DaCe")],
)
def test_an_install_without_exactly_one_dace_is_an_error(monkeypatch, installed, message):
    def version(name: str) -> str:
        if name not in installed:
            raise metadata.PackageNotFoundError(name)
        return "1"

    monkeypatch.setattr(metadata, "version", version)
    monkeypatch.setattr(dace_fortran, "find_spec", lambda name: name if installed else None)
    with pytest.raises(ImportError, match=message):
        dace_fortran._require_one_dace()
