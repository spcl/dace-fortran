# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The ICON edits that let the solve_nh binding read ICON's state (ault job 933251 failed on all three):
``do_sync_checks`` private in mo_sync, the components of ``t_comm_pattern_orig`` private, ``vct_a`` without TARGET."""

from tests.icon.full._icon_binding_access import with_public, with_public_components, with_target

MO_SYNC = """\
MODULE mo_sync
IMPLICIT NONE
PRIVATE
PUBLIC :: sync_patch_array, &
          check_patch_array
LOGICAL, SAVE :: do_sync_checks = .FALSE.
INTEGER, PUBLIC :: sync_c = 1
END MODULE mo_sync
"""

COMM_ORIG = """\
TYPE, EXTENDS(t_comm_pattern) :: t_comm_pattern_orig

  PRIVATE

   INTEGER :: n_recv
   INTEGER, ALLOCATABLE :: pelist_recv(:)
 CONTAINS
  PRIVATE
  PROCEDURE :: setup => setup_comm_pattern
END TYPE t_comm_pattern_orig
"""


def test_a_private_module_variable_gets_one_public_statement_after_the_private_one() -> None:
    patched = with_public(MO_SYNC, ("do_sync_checks", "sync_patch_array", "sync_c"))

    lines = patched.splitlines()
    assert lines[lines.index("PRIVATE") + 1].startswith("PUBLIC :: do_sync_checks  !")
    assert (
        patched.count("do_sync_checks") == 2
    )  # names already public are not repeated: gfortran rejects a second PUBLIC


def test_only_the_component_private_statement_of_the_type_goes() -> None:
    patched = with_public_components(COMM_ORIG, "t_comm_pattern_orig")

    assert patched.count("PRIVATE") == 1
    assert " CONTAINS\n  PRIVATE\n" in patched


def test_an_allocatable_module_array_gains_target() -> None:
    source = "  REAL(wp), ALLOCATABLE :: vct_a(:) ! param. A\n  REAL(wp), ALLOCATABLE :: vct_b(:)\n"

    assert with_target(source, ("vct_a",)) == (
        "  REAL(wp), ALLOCATABLE, TARGET :: vct_a(:) ! param. A\n  REAL(wp), ALLOCATABLE :: vct_b(:)\n"
    )
