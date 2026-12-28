# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
from collections.abc import Callable
from typing import Any

class ParserFactory:
    def create(self, std: str = ...) -> Callable[..., Any]: ...
