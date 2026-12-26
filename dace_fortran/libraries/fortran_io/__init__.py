# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fortran external-file I/O as DaCe library nodes.

Each node fuses the ``open`` / transfer / ``close`` of one ``READ``, ``WRITE`` or namelist read into a C++ tasklet
calling the shipped ``dace_fortran_io.f90``, so transfers keep Fortran's list-directed semantics.
"""

from dace.library import register_library

from .environments import FortranIO
from .nodes import NamelistRead, Read, Write

__all__ = ["FortranIO", "NamelistRead", "Read", "Write"]

register_library(__name__, "fortran_io")
