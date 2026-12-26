# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pre-arglist diagnostics: name the use site before DaCe raises an opaque KeyError."""

from __future__ import annotations

import re
from collections.abc import Iterator
from itertools import islice
from typing import TYPE_CHECKING

from dace.sdfg.nodes import AccessNode, NestedSDFG, Tasklet
from dace.sdfg.state import ControlFlowRegion

if TYPE_CHECKING:
    from dace import SDFG

#: How many offending sites, use sites per symbol, and characters of each error lists.
_MAX_REPORTED_SITES = 5
_MAX_REPORTED_USE_SITES = 3
_MAX_REPORTED_TEXT = 160


def diagnose_unresolved_access_nodes(sdfg: SDFG) -> None:
    """Raise if an ``AccessNode`` names data missing from ``sdfg.arrays``, naming the use sites (DaCe's own walk raises
    a bare ``KeyError``).

    :param sdfg: The SDFG to walk.
    :raises RuntimeError: If an access node references an unregistered name.
    """
    unresolved = (
        (state.label, n.data)
        for state in sdfg.states()
        for n in state.nodes()
        if isinstance(n, AccessNode) and n.data not in sdfg.arrays
    )
    bad = list(islice(unresolved, _MAX_REPORTED_SITES))
    if not bad:
        return
    bullet = "\n  ".join(f"access[{lbl}] data={d!r}" for lbl, d in bad)
    raise RuntimeError(
        f"unresolved access-node data field(s) in SDFG (not in "
        f"``sdfg.arrays``):\n  {bullet}\n\n"
        "Most likely cause: the bridge collapsed an unflattened "
        "struct-member access chain (e.g. ``s%X(...)%Y``) to the "
        "bare struct base name and landed the result as an access "
        "node.  Common pattern: an alloc-array-of-records member "
        "(``box<heap<array<? x record>>>``) whose inner "
        "record-element members are read as scalars -- the flatten "
        "pass skips the member and the access chain dead-ends at "
        "the struct root."
    )


def collect_needed_symbols(sdfg: SDFG) -> set:
    """Symbols referenced at a use site of ``sdfg``. Unlike ``sdfg.free_symbols``, the shape / stride / offset symbols
    of arrays no access node or memlet uses are left out, so unused transients do not bloat the signature.

    :param sdfg: SDFG to walk.
    :returns: Symbol names, with array names removed.
    """
    # Defined-at-SDFG: array names + module constants are not free
    # symbols.  Seed ``defined_syms`` with them so the walker
    # excludes them from the free set.
    defined = set(sdfg.arrays.keys()) | set(sdfg.constants_prop.keys())
    # The ``ControlFlowRegion`` walker keeps block scoping but skips the ``SDFG`` override, which adds the symbols of
    # every array, used or not.
    free_syms, defined_syms, _ = ControlFlowRegion._used_symbols_internal(
        sdfg,
        all_symbols=True,
        defined_syms=set(defined),
        free_syms=set(),
        used_before_assignment=set(),
        with_contents=True,
    )
    # SDFG-declared symbols are part of the free set when
    # ``all_symbols=True`` (mirrors the SDFG override at
    # ``sdfg.py:3099``).
    free_syms |= set(sdfg.symbols.keys())
    free_syms -= defined_syms
    # USED-array shape / stride / offset symbols.  Restrict to
    # arrays actually referenced by an AccessNode or a memlet
    # ``data`` field; an unused transient contributes nothing.
    used_arrays: set = set()
    for state in sdfg.states():
        for n in state.nodes():
            if isinstance(n, AccessNode):
                used_arrays.add(n.data)
        for edge in state.edges():
            m = edge.data
            if m is not None and m.data:
                used_arrays.add(m.data)
    for name in used_arrays:
        arr = sdfg.arrays.get(name)
        if arr is None:
            continue
        free_syms |= {str(s) for s in arr.used_symbols(all_symbols=True)}
    # ``dace.float32(...)`` casts in tasklet code surface a bare ``dace`` name, which is not a runtime symbol.
    free_syms.discard("dace")
    return (free_syms - defined_syms) - set(sdfg.arrays.keys())


def diagnose_unresolved_free_symbols(sdfg: SDFG, needed: set) -> None:
    """Raise a named error before ``sdfg.arglist()`` raises a bare ``KeyError``, pointing at a use site of the
    unresolved symbol. The usual cause is an unflattened struct-member chain collapsed to the struct base name.

    :param sdfg: The freshly built SDFG.
    :param needed: The result of :func:`collect_needed_symbols`.
    :raises RuntimeError: If a used symbol is neither registered nor dace-internal.
    """
    unresolved = sorted(
        k for k in needed if k not in sdfg.symbols and k not in sdfg.arrays and not k.startswith("__dace")
    )
    if not unresolved:
        return
    # Word-boundary match, so ``p_patch`` does not match ``p_patch_nlev``.
    target = unresolved[0]
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(target)}(?![A-Za-z0-9_])")

    def use_sites() -> Iterator[str]:
        for state in sdfg.states():
            for edge in state.edges():
                m = edge.data
                if m is None or not m.data:
                    continue
                subset_str = f"{m.subset}"
                if pat.search(subset_str):
                    yield f"memlet[{state.label}] data={m.data} subset={subset_str[:_MAX_REPORTED_TEXT]}"
            for n in state.nodes():
                if isinstance(n, Tasklet) and pat.search(n.code.as_string):
                    yield f"tasklet[{state.label}::{n.label}] code={n.code.as_string[:_MAX_REPORTED_TEXT]}"
                if isinstance(n, NestedSDFG):
                    for k, v in n.symbol_mapping.items():
                        if pat.search(str(v)):
                            yield f"nsdfg[{state.label}::{n.label}] symbol_mapping[{k}]={v}"

    examples = list(islice(use_sites(), _MAX_REPORTED_USE_SITES))
    hint = (
        "Most likely cause: the bridge collapsed an unflattened struct-"
        "member access chain (e.g. ``s%X(...)%Y``) to the bare struct "
        "base name.  Common pattern: an alloc-array-of-records member "
        "(``box<heap<array<? x record>>>``) whose inner record-element "
        "members are read as scalars -- the flatten pass skips the "
        "member and the access chain dead-ends at the struct root."
    )
    bullet = "\n  ".join(examples) if examples else "(no use site found)"
    raise RuntimeError(
        f"unresolved free symbol(s) in SDFG: {unresolved[:_MAX_REPORTED_SITES]}"
        f"{'' if len(unresolved) <= _MAX_REPORTED_SITES else f' (+{len(unresolved) - _MAX_REPORTED_SITES} more)'}"
        f"\nfirst representative use site(s) for {target!r}:\n  {bullet}"
        f"\n\n{hint}"
    )
