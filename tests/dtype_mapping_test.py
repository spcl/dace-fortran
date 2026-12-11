# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Fortran dtype string maps to a DaCe typeclass, and an unmapped one raises."""

import dace
import pytest

from dace_fortran.builder.descriptors import dt


def test_known_dtype_maps_to_its_typeclass():
    assert dt("int32") == dace.int32


@pytest.mark.parametrize("name", ["", "float128"])
def test_unmapped_dtype_raises_instead_of_binding_float64(name):
    with pytest.raises(NotImplementedError, match="unsupported Fortran dtype"):
        dt(name)
