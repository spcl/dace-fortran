# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The two DaCe flavours: a bare import names both extras, and extended-only features say so on spcl DaCe."""

import importlib.metadata

import dace
import pytest

from dace_fortran import flavour
from dace_fortran.pipelines import declare_small_dimensions, optimize


def test_missing_dace_names_both_extras(monkeypatch):
    monkeypatch.setattr(flavour, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match=r"dace-fortran\[main\].*dace-fortran\[extended\]"):
        flavour.require_dace_installed()


@pytest.fixture
def spcl_dace(monkeypatch):
    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    flavour.is_extended.cache_clear()
    monkeypatch.setattr(flavour, "distribution", missing)
    yield
    flavour.is_extended.cache_clear()


def test_extended_only_features_name_the_extra_on_spcl_dace(spcl_dace):
    sdfg = dace.SDFG("flavour")
    with pytest.raises(ImportError, match=r"dace-fortran\[extended\]"):
        declare_small_dimensions(sdfg, {})
    with pytest.raises(ImportError, match=r"dace-fortran\[extended\]"):
        optimize(sdfg)
