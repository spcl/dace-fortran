# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
from fparser.common.readfortran import FortranStringReader

def get_reader(
    source: str,
    isfree: bool | None = ...,
    isstrict: bool | None = ...,
    ignore_comments: bool = ...,
    include_dirs: list[str] | None = ...,
) -> FortranStringReader: ...
