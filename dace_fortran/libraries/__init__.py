# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Namespace root for DaCe library nodes shipped by this frontend.

Each library self-registers in its own ``__init__`` (cf. ``fortran_io``);
``fft`` intentionally does not register -- its nodes come from DaCe's own DFT
library (see ``fft/nodes/__init__.py``).
"""
