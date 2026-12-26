# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Drop the ``<name>_d<i>`` / ``offset_<name>_d<i>`` symbols of genuine scalars: a stray free one raises
``KeyError: Missing program argument`` at call time. Symbols some array shape or offset references stay.
"""

from __future__ import annotations

import re

import dace
from dace import properties
from dace.transformation import pass_pipeline as ppl

from dace_fortran.dace_types import explicit_cf_compatible


@properties.make_properties
@explicit_cf_compatible
class RemoveScalarFortranShapeSymbols(ppl.Pass):
    """Remove the bridge's ``<scalar>_d<i>``/``offset_<scalar>_d<i>`` symbols
    (a ``Scalar`` has neither shape nor offset)."""

    recursive = properties.Property(dtype=bool, default=True, desc="Recurse into nested SDFGs.")

    def __init__(self, recursive: bool = True) -> None:
        super().__init__()
        self.recursive = recursive

    def modifies(self) -> ppl.Modifies:
        """This pass only mutates the SDFG symbol table."""
        return ppl.Modifies.Symbols

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        """One-shot: nothing this pass produces re-triggers it."""
        return False

    def _rewrite(self, sdfg: dace.SDFG) -> set:
        # Symbols referenced by some array's shape/offset are kept even if the name pattern matches.
        referenced: set = set()
        for desc in sdfg.arrays.values():
            extents = list(desc.shape)
            if isinstance(desc, dace.data.Array):
                extents += list(desc.offset)
            for s in extents:
                referenced.update(str(x) for x in dace.symbolic.symlist(s).values())

        removed: set = set()
        scalars = [n for n, d in sdfg.arrays.items() if isinstance(d, dace.data.Scalar)]
        for s in scalars:
            pat = re.compile(rf"^(offset_)?{re.escape(s)}_d\d+$")
            for sym in list(sdfg.symbols):
                if sym in referenced:
                    continue
                if pat.match(sym):
                    sdfg.remove_symbol(sym)
                    removed.add(sym)

        if self.recursive:
            for state in sdfg.states():
                for node in state.nodes():
                    if isinstance(node, dace.nodes.NestedSDFG):
                        removed |= self._rewrite(node.sdfg)
        return removed

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict) -> set[str] | None:
        """Returns the set of removed symbol names, or ``None`` if none."""
        removed = self._rewrite(sdfg)
        return removed or None
