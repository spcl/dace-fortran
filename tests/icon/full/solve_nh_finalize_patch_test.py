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
    call = lines.index("    CALL solve_nh_dace_icon_finalize()")
    assert lines[call - 1].strip().endswith("iau_iter    = 0 )")
    assert lines[call + 1].strip() == "CALL deleteRestartDescriptor(restartDescriptor)"
    assert sum("finalize" in ln for ln in lines) == 1


def test_driver_without_the_time_loop_end_is_refused() -> None:
    with pytest.raises(ValueError, match="deleteRestartDescriptor"):
        with_dace_finalize(DRIVER.replace("    CALL deleteRestartDescriptor(restartDescriptor)\n", ""))


def test_anchor_outside_the_subroutine_is_refused() -> None:
    outside = DRIVER.replace("    CALL deleteRestartDescriptor(restartDescriptor)\n", "").replace(
        "  END SUBROUTINE atmo_nonhydrostatic",
        "  END SUBROUTINE atmo_nonhydrostatic\n"
        "  SUBROUTINE later_cleanup()\n"
        "    CALL deleteRestartDescriptor(restartDescriptor)\n"
        "  END SUBROUTINE later_cleanup",
    )
    with pytest.raises(ValueError, match="deleteRestartDescriptor"):
        with_dace_finalize(outside)
