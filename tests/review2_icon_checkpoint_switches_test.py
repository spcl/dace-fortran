# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The solve_nh checkpoint's namelist switches must be read from the running ICON, never folded into the SDFG."""

from pathlib import Path

import pytest

from scripts.icon_checkpoint_switches import check_switches_read_from_icon, module_variables

_CHECKPOINT = """MODULE mo_config
  IMPLICIT NONE
  TYPE :: t_box
    INTEGER :: member
  END TYPE t_box
  INTEGER, PARAMETER :: classic = 1
  INTEGER :: itime_scheme, igradp_method
  LOGICAL :: lvert_nest = .FALSE.
END MODULE mo_config
"""
_SINGLE_TU = Path(__file__).parent / "icon" / "atmosphere" / "solve_nonhydro_inlined_velocity_single_tu.f90"


def test_binding_importing_every_switch_passes():
    binding = (
        "  use mo_config, only: igradp_method__mod => igradp_method, itime_scheme__mod => &\n"
        "    & itime_scheme, lvert_nest\n"
    )
    check_switches_read_from_icon(_CHECKPOINT, binding)


@pytest.mark.parametrize(
    "binding",
    [
        "  use mo_config, only: itime_scheme__mod => itime_scheme, lvert_nest__mod => lvert_nest\n",
        "  use mo_config, only: itime_scheme__mod => itime_scheme, lvert_nest__mod => lvert_nest\n"
        "  use mo_other, only: igradp_method__mod => igradp_method\n",
    ],
    ids=["not_imported", "imported_from_another_module"],
)
def test_switch_the_binding_does_not_read_is_an_error(binding: str):
    with pytest.raises(ValueError, match="mo_config::igradp_method"):
        check_switches_read_from_icon(_CHECKPOINT, binding)


def test_the_checkpoint_declares_the_dycore_switches():
    switches = {"itime_scheme", "igradp_method", "rayleigh_type", "divdamp_order", "l_limited_area", "lvert_nest"}
    assert switches <= set(module_variables(_SINGLE_TU.read_text()))
