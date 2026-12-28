# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The explicit count replaces one whole argument of a generated MPI call."""

import dace
import pytest
from dace.sdfg.nodes import Tasklet

from dace_fortran.libraries.mpi import _replace_count_argument


# Reproducer (never remove): a count or a buffer with a comma in it, as ICON's rank-2 halo buffers have
# (``int_ceil(icount, Max(1, n)) * n``), was cut at that comma and the generated C++ did not compile
@pytest.mark.parametrize("buffer", ["_buffer", "(buf + (Max(1, k) * n))"])
@pytest.mark.parametrize("count", ["n", "(n * int_ceil(icount, Max(1, n)))"])
def test_the_whole_count_argument_is_replaced(buffer: str, count: str) -> None:
    call = "_ierr = MPI_Isend({}, {}, MPI_DOUBLE, int(_dest), int(_tag), MPI_COMM_WORLD, _request);"
    tasklet = Tasklet("isend", {"_buffer", "_count"}, {"_request"}, call.format(buffer, count), dace.Language.CPP)
    code = _replace_count_argument(tasklet, "MPI_Isend", 1).code.as_string
    assert "".join(code.split()) == "".join(call.format(buffer, "int(_count)").split())
