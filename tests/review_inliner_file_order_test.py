# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug 39: the inliner read a source directory in file-system order, so its output depended on the machine."""

from dace_fortran.fparser_inliner import find_all_f90_files


def test_sources_of_a_directory_are_read_in_name_order(tmp_path):
    names = [f"mod_{(7 * i) % 31:02d}.f90" for i in range(31)]
    for name in names:
        (tmp_path / name).write_text("")
    assert [p.name for p in find_all_f90_files(tmp_path)] == sorted(names)
