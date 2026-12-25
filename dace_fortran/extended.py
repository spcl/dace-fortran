# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The features that need DaCe extended. Everything else in the package runs on DaCe and on DaCe extended.

DaCe extended is DaCe with more passes, under the same ``dace`` import name. Its names are imported here only, inside
the functions, so the package imports on either one and a missing feature names the extra to install.
"""

from importlib.util import find_spec

from dace import SDFG, symbolic
from dace.sdfg.state import LoopRegion


def available() -> bool:
    """Whether the installed DaCe is DaCe extended."""
    return find_spec("dace.transformation.passes.parallelization") is not None


def require(feature: str) -> None:
    """Raise unless DaCe extended is installed.

    :param feature: what the caller asked for, the subject of the error message.
    :raise ImportError: on upstream DaCe.
    """
    if not available():
        raise ImportError(f'{feature} needs DaCe extended: pip install --pre "dace-fortran[dace-extended]"')


def version_loops(sdfg: SDFG) -> None:
    """Split each loop ``LoopToMap`` refuses only for a condition known at run time into a map and an in-order loop."""
    require("optimize(version_loops=True)")
    from dace.transformation.passes.parallelization.contracts.versioning import VersionUnderConstraintPremises

    VersionUnderConstraintPremises().apply_pass(sdfg, {})


def loop_refusal(loop: LoopRegion) -> str | None:
    """Why ``LoopToMap`` refuses ``loop``, or None when it accepts it."""
    require("the reason a loop stays sequential")
    from dace.transformation.interstate.loop_to_map import LoopRefusal
    from dace.transformation.passes.canonicalize.annotate_loop_kinds import refusal_reason

    refusal = refusal_reason(loop)
    return refusal.message if isinstance(refusal, LoopRefusal) else refusal


def declare_small(sdfg: SDFG, name: str) -> None:
    """Declare that the symbol ``name`` holds a small value."""
    require("declare_small_dimensions")
    sdfg.set_symbol_scale(name, symbolic.Scale.SMALL)
