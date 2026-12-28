# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Any

class FortranReaderBase:
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...

class FortranStringReader(FortranReaderBase): ...
