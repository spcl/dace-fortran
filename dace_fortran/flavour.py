# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Which DaCe the frontend runs on.

dace-fortran ships two mutually exclusive extras: ``[main]`` (spcl's PyPI ``dace``) and ``[extended]``
(``dace-extended``). Both provide the ``dace`` package, so the installed distribution tells them apart. The main
flavour is a subset: a feature that needs a DaCe-extended-only piece calls :func:`require_extended` at the point of use.
"""

from functools import cache
from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec

INSTALL_HINT = "install 'dace-fortran[main]' (spcl DaCe) or 'dace-fortran[extended]' (DaCe extended)"


def require_dace_installed() -> None:
    """Raise one ImportError naming both extras when no DaCe is importable."""
    if find_spec("dace") is None:
        raise ImportError(f"dace-fortran needs DaCe, and none is installed: {INSTALL_HINT}.")


@cache
def is_extended() -> bool:
    """Whether the installed DaCe is DaCe extended."""
    try:
        distribution("dace-extended")
    except PackageNotFoundError:
        return False
    return True


def require_extended(feature: str) -> None:
    """Raise at the point of use when ``feature`` needs DaCe extended and spcl DaCe is installed."""
    if not is_extended():
        raise ImportError(f"{feature} needs DaCe extended, not spcl DaCe: install 'dace-fortran[extended]'.")
