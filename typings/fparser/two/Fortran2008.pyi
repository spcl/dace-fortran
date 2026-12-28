# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Typing stub: fparser generates the Fortran2008 production classes dynamically, so every name is a ``Base`` subclass."""

from fparser.two.utils import Base

def __getattr__(name: str) -> type[Base]: ...
