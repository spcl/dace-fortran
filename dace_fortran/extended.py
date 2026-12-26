# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The features that need DaCe extended. Everything else in the package runs on DaCe and on DaCe extended.

DaCe extended is DaCe with more passes, under the same ``dace`` import name. Its names are imported here only, inside
the functions, so the package imports on either one and a missing feature names the extra to install.
"""

from importlib.util import find_spec
from typing import Any, cast

from dace import SDFG, data, dtypes, symbolic
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate.loop_to_map import LoopToMap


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


def allocated_automatically(desc: data.Data) -> bool:
    """Whether code generation chooses where to allocate ``desc``, the default lifetime: ``Automatic`` in DaCe extended,
    where nothing equals ``Scope``, and ``Scope`` in DaCe."""
    return desc.lifetime.is_automatic if available() else desc.lifetime == dtypes.AllocationLifetime.Scope


def reduce_connectors() -> tuple[str | None, str | None]:
    """Input and output connector of a ``Reduce`` node: named in DaCe extended, unnamed in DaCe."""
    if not available():
        return None, None
    from dace.libraries.standard.nodes import reduce

    return cast(Any, reduce).INPUT_CONNECTOR_NAME, cast(Any, reduce).OUTPUT_CONNECTOR_NAME


def read_constant_tables(sdfg: SDFG) -> None:
    """Write each integer constant read at a known index as its value.

    shortcut: for the cost of ``LoopToMap`` in dace-extended 1.2.0, drop once 1.2.1 is the floor.
    """
    require("reading constant tables as values")
    from dace.transformation.passes import constant_tables

    constant_tables.read_constant_tables(sdfg)


def loops_to_maps(sdfg: SDFG) -> int:
    """Apply ``LoopToMap`` until no loop accepts it, asking each loop once per round, outer loops first.

    ``apply_transformations_repeated`` asks every refused loop again after each application. With dace-extended 1.2.0 one
    refusal of CloudSC's block loop takes over a minute, and the pipeline test did not finish in 74 minutes.

    shortcut: drop for ``apply_transformations_repeated`` once dace-extended 1.2.1 makes a refusal cheap.

    :return: the number of loops that became maps.
    """
    require("lifting loops in rounds")
    lifted, changed = 0, True
    while changed:
        changed = False
        loops = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
        present = set(loops)
        for loop in loops:
            # Lifting an outer loop can replace the loops inside it: the next round asks the new ones
            if loop not in present or not LoopToMap.can_be_applied_to(loop.sdfg, loop=cast(Any, loop)):
                continue
            with symbolic.serialization_symbol_dtypes(dict(loop.sdfg.symbols), inherit=True):
                LoopToMap.apply_to(loop.sdfg, loop=cast(Any, loop), verify=False, annotate=False, save=False)
            present = {r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)}
            lifted, changed = lifted + 1, True
    return lifted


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
