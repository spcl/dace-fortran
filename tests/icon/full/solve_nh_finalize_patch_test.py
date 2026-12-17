# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The atmosphere driver patch finalizes the solve_nh binding once, after the time loop."""

import pytest

from tests.icon.full._icon_solve_nh_patch import with_dace_finalize

DRIVER = """MODULE mo_atmo_nonhydrostatic
CONTAINS
  SUBROUTINE atmo_nonhydrostatic()
    INTEGER :: iter
    CALL perform_nh_stepping( time_config = time_config, &
      &                       iau_iter    = 0 )
    CALL deleteRestartDescriptor(restartDescriptor)
    CALL destruct_atmo_nonhydrostatic(latbc, lacc=.TRUE.)
  END SUBROUTINE atmo_nonhydrostatic
END MODULE mo_atmo_nonhydrostatic
"""


def test_finalize_follows_the_time_loop() -> None:
    lines = with_dace_finalize(DRIVER).splitlines()
    header = lines.index("  SUBROUTINE atmo_nonhydrostatic()")
    assert lines[header + 1] == "    USE solve_nh_dace_bindings, ONLY: solve_nh_dace_finalize"
    call = lines.index("    CALL solve_nh_dace_finalize()")
    assert lines[call - 1].strip().endswith("iau_iter    = 0 )")
    assert lines[call + 1].strip() == "CALL deleteRestartDescriptor(restartDescriptor)"
    assert sum("solve_nh_dace_finalize" in ln for ln in lines) == 2


def test_driver_without_the_time_loop_end_is_refused() -> None:
    with pytest.raises(ValueError, match="deleteRestartDescriptor"):
        with_dace_finalize(DRIVER.replace("    CALL deleteRestartDescriptor(restartDescriptor)\n", ""))
