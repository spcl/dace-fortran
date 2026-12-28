# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Frontend-recognition test for MPI_Alltoall: drives ``run_alltoall`` through the bridge
and asserts the SDFG contains a single ``Alltoall`` lib node. Numerical correctness is
covered separately in DaCe's MPI test suite.
"""

from pathlib import Path

import dace_fortran

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "mpi_alltoall_probe.f90"


def test_mpi_alltoall_recognised(tmp_path):
    from dace.libraries.comm.nodes.alltoall import Alltoall

    src = _SRC.read_text()
    sdfg = dace_fortran.build_sdfg(
        src, out_dir=str(tmp_path / "sdfg"), entry="run_alltoall_mod::run_alltoall", name="run_alltoall"
    )
    sdfg.validate()
    alltoall = [n for s in sdfg.states() for n in s.nodes() if isinstance(n, Alltoall)]
    assert len(alltoall) == 1, (
        f"expected one Alltoall lib node, got {[type(n).__name__ for s in sdfg.states() for n in s.nodes()]!r}"
    )

    # MPI_COMM_WORLD lowers to a synthetic runtime-communicator scalar, so Alltoall must thread
    # it via _comm like the other collectives. Previously it was dropped and Alltoall always ran on MPI_COMM_WORLD.
    # The __mpi_order token is threaded through every comm node too (thread_mpi_token); explicit counts and their
    # datatype guards add further connectors, so require the essential ones instead of an exact set.
    assert {"_inbuffer", "_comm", "_mpi_order_in", "_sendcount", "_recvcount"} <= set(alltoall[0].in_connectors), (
        f"Alltoall must thread the user communicator, got {sorted(alltoall[0].in_connectors)!r}"
    )


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
