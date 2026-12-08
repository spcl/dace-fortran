# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The generated ``solve_nh_dace_icon`` wrapper declares its dummies exactly as the INTERFACE block the solve_nh
patch puts into ICON, so ICON's call and the wrapper agree on every argument's type and kind."""

import re

from scripts.build_icon_solve_nh_libs import render_icon_wrapper
from tests.icon.full._icon_solve_nh_patch import apply_solve_nh_patch
from tests.icon.full.test_solve_nh_patch import _MIN_SOLVE_NH as MIN_SOLVE_NH

DUMMY = re.compile(r"^\s*(.+?)\s*,\s*INTENT\((IN|INOUT|OUT)\)\s*::\s*(.+?)\s*$", re.IGNORECASE)


def dummies(fortran: str, routine: str) -> dict[str, str]:
    """Argument name -> normalized type spec (``TYPE, ATTRS, INTENT``) of ``routine``'s first definition."""
    body = fortran.split(f"SUBROUTINE {routine}(", 1)[1].split(f"END SUBROUTINE {routine}", 1)[0]
    found: dict[str, str] = {}
    for line in body.splitlines():
        match = DUMMY.match(line)
        if match:
            spec = re.sub(r"\s+", "", match.group(1)).upper() + ",INTENT(" + match.group(2).upper() + ")"
            for name in match.group(3).split(","):
                found[name.strip().lower()] = spec
    return found


def test_wrapper_dummies_match_the_icon_interface() -> None:
    # reproducer (ICON e2e 933337): the wrapper took LOGICAL(c_bool) while ICON's interface and the binding pass
    # default LOGICAL, and gfortran refused "passed LOGICAL(1) to LOGICAL(4)"
    interface = dummies(apply_solve_nh_patch(MIN_SOLVE_NH, dace_only=True), "solve_nh_dace_icon")
    wrapper = dummies(render_icon_wrapper(), "solve_nh_dace_icon")
    assert len(interface) == 15
    assert wrapper == interface
    assert wrapper["l_init"] == "LOGICAL,INTENT(IN)"
