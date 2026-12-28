# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared fixtures for the CLOUDSC-GPU test family.

Reuses full-CLOUDSC's strict-IEEE DaCe C++ compiler-flag fixture (import registers it here).
"""

from tests.cloudsc.full.conftest import _strict_fp_cpu_args  # noqa: F401
