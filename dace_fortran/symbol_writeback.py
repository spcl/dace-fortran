# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A module variable or dummy that is an SDFG symbol and that the kernel writes leaves in a container next to it.

A symbol is passed by value, so the caller would keep the old value.  Each assignment of the symbol is followed by a
copy into a one-element array.  The entry value is stored in it first, which covers assignments that do not run.
"""

import re
from collections.abc import Collection, Mapping
from typing import Any, cast

import dace


def assigned_symbols(sdfg: dace.SDFG) -> set[str]:
    """The names some interstate edge of ``sdfg`` assigns."""
    regions = sdfg.all_control_flow_regions()
    return {name for region in regions for edge in region.edges() for name in edge.data.assignments}


def output_name(name: str, taken: Collection[str]) -> str:
    """``<name>_out``, numbered when the program uses that name itself. ``taken`` holds lower-case names."""
    out, number = f"{name}_out", 1
    while out.lower() in taken:
        number += 1
        out = f"{name}_out{number}"
    return out


def write_back_assigned_symbols(sdfg: dace.SDFG, outputs: dict[str, str]) -> None:
    """Copy each symbol ``name`` of ``outputs`` into the array ``outputs[name]`` after every edge that assigns it."""
    for region in list(sdfg.all_control_flow_regions()):
        for edge in list(region.edges()):
            assigned = [name for name in outputs if name in edge.data.assignments]
            if not assigned:
                continue
            state = region.add_state("write_back_" + "_".join(assigned))
            region.remove_edge(edge)
            region.add_edge(edge.src, state, edge.data)
            region.add_edge(state, edge.dst, dace.InterstateEdge())
            for name in assigned:
                tasklet = state.add_tasklet(f"write_back_{name}", {}, {"_out"}, f"_out = {name}")
                state.add_edge(
                    tasklet, "_out", state.add_write(outputs[name]), None, dace.Memlet(f"{outputs[name]}[0]")
                )


def store_entry_values(sdfg: dace.SDFG, values: dict[str, str]) -> None:
    """Store ``values[array]``, a symbol or a constant, into each ``array`` before anything else runs."""
    if not values:
        return
    state = sdfg.add_state_before(cast(Any, sdfg.start_block), "store_entry_values", is_start_block=True)
    for array, value in values.items():
        tasklet = state.add_tasklet(f"store_{array}", {}, {"_out"}, f"_out = {value}")
        state.add_edge(tasklet, "_out", state.add_write(array), None, dace.Memlet(f"{array}[0]"))


def record_member_targets(plan: Mapping[str, Any] | None, intents: Mapping[str, str]) -> dict[str, str]:
    """Flat name -> the Fortran expression it was read from, for each scalar member of a record dummy that the caller
    gets back when written: ``intents`` maps the dummies (lower case) to their INTENT. A local record and an
    INTENT(IN) dummy are not listed.
    """
    targets = {}
    for entry in (plan or {}).get("entries") or []:
        recipe = entry["recipe"]
        if recipe["rank"] != 0:
            continue
        for flat, read in zip(recipe["flat_names"], recipe["read_exprs"], strict=False):
            root = re.match(r"\w+", read)
            if root is not None and intents.get(root[0].lower(), "in") != "in":
                targets[flat] = read
    return targets


def assignable_member(designator: str) -> bool:
    """Whether the bindings can assign ``designator``: a member reached through no element of an array."""
    return re.fullmatch(r"\w+(%\w+)+", designator) is not None
