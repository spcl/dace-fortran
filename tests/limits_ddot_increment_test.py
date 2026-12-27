# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``ddot`` with an increment held in a variable."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg

REPO_ROOT = Path(__file__).resolve().parents[1]

# a = 1..6, b = 10 a, c = reshape(1..9, [3, 3])
CALLS = {
    "one_operand": ("s = ddot(2, a, inc, b, 1)", 2, 70.0),
    "both_operands": ("s = ddot(3, a, inc, b, inc)", 2, 350.0),
    "from_elements": ("s = ddot(2, a(2), inc, c(1, 2), inc)", 2, 32.0),
}


def source(name: str, statement: str) -> str:
    return f"""
subroutine probe_{name}(a, b, c, inc, s)
  integer, intent(in) :: inc
  double precision, intent(in) :: a(6), b(6), c(3, 3)
  double precision, intent(inout) :: s
  double precision, external :: ddot
  {statement}
end subroutine
"""


def arguments(inc: int) -> dict:
    a = np.arange(1.0, 7.0)
    c = np.arange(1.0, 10.0).reshape(3, 3, order="F").copy(order="F")
    return {"a": a, "b": 10 * a, "c": c, "inc": np.int32(inc), "s": np.zeros(1)}


@pytest.mark.parametrize("case", CALLS)
def test_increment_held_in_a_variable(tmp_path: Path, case):
    """Reproducer (never remove): an increment that is no literal was refused."""
    statement, inc, expected = CALLS[case]
    sdfg = build_sdfg(source(case, statement), tmp_path, name=f"probe_{case}").build()
    args = arguments(inc)
    sdfg(**args)
    np.testing.assert_allclose(args["s"], expected)


def test_increment_below_one_aborts(tmp_path: Path):
    """Reproducer (never remove): a view cannot walk an increment below 1 as BLAS does, so the run has to stop."""
    sdfg = build_sdfg(source("zero", "s = ddot(2, a, inc, b, 1)"), tmp_path, name="probe_zero").build()
    saved = tmp_path / "zero.sdfg"
    sdfg.save(str(saved))
    script = f"""
import dace
from tests.limits_ddot_increment_test import arguments
dace.SDFG.from_file({str(saved)!r}).compile()(**arguments(0))
print("no abort")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=1800, check=False
    )
    assert proc.returncode != 0
    assert "increment held in a variable must be positive" in proc.stdout + proc.stderr
    assert "no abort" not in proc.stdout
