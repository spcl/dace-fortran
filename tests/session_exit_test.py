# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The test session itself: an ``exit(0)`` inside a test must not look like success."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# Reproducer (never remove): a Fortran STOP in tests/e2e/test_vexx.py ended pytest with status 0, and the CI lane was
# green although two tests before it had failed
def test_an_exit_inside_a_test_fails_the_session(tmp_path: Path):
    test = tmp_path / "stop_test.py"
    test.write_text("import ctypes\n\n\ndef test_stop():\n    ctypes.CDLL(None).exit(0)\n")
    command = [sys.executable, "-m", "pytest", "-p", "tests.conftest", "-p", "no:cacheprovider", "-s", str(test)]

    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)

    assert result.returncode == 70, result.stdout + result.stderr
    assert "exited inside a test" in result.stderr
