# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pre-arglist diagnostics: name the use site before DaCe raises an opaque KeyError."""

from __future__ import annotations

from typing import TYPE_CHECKING

from dace.sdfg.state import ControlFlowRegion

if TYPE_CHECKING:
    from dace import SDFG

#: How many offending sites, use sites per symbol, and characters of each error lists.
_MAX_REPORTED_SITES = 5
_MAX_REPORTED_USE_SITES = 3
_MAX_REPORTED_TEXT = 160


def diagnose_unresolved_access_nodes(sdfg: SDFG) -> None:
    """Raise if any ``AccessNode`` references a ``data`` field that
    isn't registered in ``sdfg.arrays``.

    Same dominant cause as :func:`diagnose_unresolved_free_symbols`:
    the bridge collapsed an unflattened struct-member access chain
    (e.g. ``s%X(...)%Y``) to the bare struct base name and landed
    the result as an access node.  Walked up front because the
    downstream dace walker ``n.desc(sdfg)`` raises an opaque
    ``KeyError`` on the first unresolved name with no use-site
    information attached.

    :param sdfg: The SDFG to walk.
    :raises RuntimeError: If at least one access node references an
        unregistered name.
    """
    from dace.sdfg.nodes import AccessNode

    bad: list = []
    for state in sdfg.states():
        for n in state.nodes():
            if isinstance(n, AccessNode) and n.data not in sdfg.arrays:
                bad.append((state.label, n.data))
                if len(bad) >= _MAX_REPORTED_SITES:
                    break
        if len(bad) >= _MAX_REPORTED_SITES:
            break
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
    """Return the set of symbol names ACTUALLY referenced at a use
    site in the SDFG.

    Equivalent to ``sdfg.free_symbols`` except for the
    array-descriptor sweep at the end of
    :meth:`dace.SDFG._used_symbols_internal`, which adds the shape /
    stride / offset symbols of EVERY array -- including unused
    transients the SDFG never accesses.  Here we restrict that
    sweep to arrays that appear as an ``AccessNode``'s data or as a
    memlet's ``data`` field, so a transient whose shape symbol is
    never referenced anywhere doesn't bloat the signature.

    Implemented on top of each node's / region's / edge's own
    ``free_symbols`` (the dace public API), so no string parsing or
    whitelist is required.

    :param sdfg: SDFG to walk.
    :returns: A set of symbol names (str) referenced at some use
        site, with array names removed.
    """
    from dace.sdfg.nodes import AccessNode

    # Defined-at-SDFG: array names + module constants are not free
    # symbols.  Seed ``defined_syms`` with them so the walker
    # excludes them from the free set.
    defined = set(sdfg.arrays.keys()) | set(sdfg.constants_prop.keys())
    # Call the parent class's walker (``ControlFlowRegion``)
    # directly to get the correct block-scope handling (LoopRegion
    # loop_variables, MapEntry params, interstate-edge LHS
    # assignments) WITHOUT triggering the SDFG override's
    # array-descriptor sweep at the bottom of
    # ``SDFG._used_symbols_internal`` -- which adds every array's
    # shape / stride symbols regardless of whether the array is
    # referenced anywhere.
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
    # ``dace`` is the module namespace tasklet bodies reference for
    # typed casts (``dace.float32(...)`` / ``dace.int64(...)`` -- the
    # bridge emits these when a Fortran expression mixes kinds, e.g.
    # ``nqs_inv = 1.0 / nqs`` where the ``1.0`` literal is REAL(4)).
    # DaCe's code free-symbol walker surfaces the bare ``dace`` Name,
    # but it is NOT a runtime symbol: codegen resolves
    # ``dace.float32`` to the C++ cast.  Drop it like ``__dace``
    # internals so it never lands in the required-symbol signature.
    free_syms.discard("dace")
    return (free_syms - defined_syms) - set(sdfg.arrays.keys())


def diagnose_unresolved_free_symbols(sdfg: SDFG, needed: set) -> None:
    """Surface a precise error before ``sdfg.arglist()`` raises an
    opaque ``KeyError``.

    ``sdfg.arglist`` looks every free symbol up in ``sdfg.symbols`` and
    raises a bare ``KeyError`` on the first missing name -- with no
    indication of where the symbol is referenced or why it's unresolved.
    The dominant cause is the bridge collapsing an unflattened
    struct-member access chain (e.g. ``s%X(...)%Y``) to the bare struct
    base name in ``expressions.cpp::buildExpr`` -- the chain dead-ends
    at the struct dummy because flatten-structs left the member
    untouched (typically an alloc-array-of-records inner member).

    The check fires only on symbols ACTUALLY USED at some site (so an
    unused-transient shape symbol leaking through
    ``sdfg.free_symbols`` is filtered out).  For each unresolved
    symbol, point at a representative tasklet / memlet that
    references it.

    :param sdfg: The freshly built SDFG, immediately before
        ``arglist()`` is consulted.
    :param needed: The use-site-derived symbol set produced by
        :func:`collect_needed_symbols`.
    :raises RuntimeError: If any actually-used symbol is neither
        registered on the SDFG nor a dace-internal name.
    """
    import re

    from dace.sdfg.nodes import NestedSDFG, Tasklet

    unresolved = sorted(
        k for k in needed if k not in sdfg.symbols and k not in sdfg.arrays and not k.startswith("__dace")
    )
    if not unresolved:
        return
    # Find up to three representative use sites for the first symbol so
    # the user sees the exact tasklet / memlet that's referencing the
    # bare name.  Word-boundary match to avoid substring noise (e.g. a
    # symbol ``p_patch`` would otherwise match ``p_patch_nlev``).
    target = unresolved[0]
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(target)}(?![A-Za-z0-9_])")
    examples: list = []
    for state in sdfg.states():
        for edge in state.edges():
            m = edge.data
            if m is None or not m.data:
                continue
            subset_str = f"{m.subset}"
            if pat.search(subset_str):
                examples.append(f"memlet[{state.label}] data={m.data} subset={subset_str[:_MAX_REPORTED_TEXT]}")
                if len(examples) >= _MAX_REPORTED_USE_SITES:
                    break
        if len(examples) >= _MAX_REPORTED_USE_SITES:
            break
        for n in state.nodes():
            if isinstance(n, Tasklet) and pat.search(n.code.as_string):
                examples.append(f"tasklet[{state.label}::{n.label}] code={n.code.as_string[:_MAX_REPORTED_TEXT]}")
                if len(examples) >= _MAX_REPORTED_USE_SITES:
                    break
            if isinstance(n, NestedSDFG):
                for k, v in n.symbol_mapping.items():
                    if pat.search(str(v)):
                        examples.append(f"nsdfg[{state.label}::{n.label}] symbol_mapping[{k}]={v}")
                        if len(examples) >= _MAX_REPORTED_USE_SITES:
                            break
        if len(examples) >= _MAX_REPORTED_USE_SITES:
            break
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
