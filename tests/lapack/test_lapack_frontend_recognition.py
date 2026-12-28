# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Frontend-recognition tests for LAPACK calls: each test drives one run_<routine> entry of
lapack_probes.f90 and asserts the SDFG contains the matching dace.libraries.lapack node."""

from pathlib import Path

import dace_fortran

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "lapack_probes.f90"


def _build_and_assert(entry: str, expected_node: str, tmp_path):
    src = _SRC.read_text()
    name = entry.split("::")[-1]
    sdfg = dace_fortran.build_sdfg(src, out_dir=str(tmp_path / name), entry=entry, name=name)
    sdfg.validate()
    classes = {type(n).__name__ for s in sdfg.states() for n in s.nodes()}
    assert expected_node in classes, f"{entry}: expected a {expected_node!r} lib node, got {sorted(classes)!r}"


def test_dgetrf_recognised(tmp_path):
    _build_and_assert("lapack_probes::run_dgetrf", "Getrf", tmp_path)


def test_dpotrf_recognised(tmp_path):
    _build_and_assert("lapack_probes::run_dpotrf", "Potrf", tmp_path)


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
