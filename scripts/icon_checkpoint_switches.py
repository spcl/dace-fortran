# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The namelist switches of the solve_nh checkpoint must be read from the running ICON.

The single-TU checkpoint declares ICON's configuration (``itime_scheme``, ``igradp_method``, ``rayleigh_type``, ...) as
variables of stub modules.  The binding imports each of them from ICON's own module, so the SDFG follows the namelist
of the run.  A variable the binding does not import was folded into the SDFG (or lost), and the DaCe ``solve_nh`` would
silently ignore what the experiment sets.
"""

import re

from fparser.common.readfortran import FortranStringReader
from fparser.two import Fortran2003 as f2003
from fparser.two.parser import ParserFactory
from fparser.two.utils import walk

#: ``use <module>, only: a, b__mod => b`` of the generated binding, continuation lines joined.
_USE_ONLY = re.compile(r"^\s*use\s+(\w+)\s*,\s*only\s*:\s*(.*)$", re.MULTILINE | re.IGNORECASE)


def module_variables(checkpoint: str) -> dict[str, str]:
    """Every module variable of ``checkpoint`` (``PARAMETER`` constants aside), lower case, with its module."""
    tree = ParserFactory().create(std="f2008")(FortranStringReader(checkpoint))
    variables = {}
    for module in walk(tree, f2003.Module):
        name = str(walk(module, f2003.Module_Stmt)[0].items[1]).lower()
        specifications = [part for part in module.content if isinstance(part, f2003.Specification_Part)]
        for declaration in (stmt for part in specifications for stmt in part.content):
            if not isinstance(declaration, f2003.Type_Declaration_Stmt):
                continue
            _type, attributes, entities = declaration.items
            if attributes and any(str(attribute).upper() == "PARAMETER" for attribute in attributes.items):
                continue
            for entity in entities.items:
                variables[str(entity.items[0]).lower()] = name
    return variables


def check_switches_read_from_icon(checkpoint: str, binding: str) -> None:
    """Raise unless ``binding`` imports every module variable of ``checkpoint`` from the module of the same name."""
    variables = module_variables(checkpoint)
    if not variables:
        raise ValueError("the solve_nh checkpoint declares no module variable, so nothing could be checked")
    joined = re.sub(r"&[ \t]*\n[ \t]*&?", " ", binding)
    imported = {
        (item.split("=>")[-1].strip().lower(), module.lower())
        for module, items in _USE_ONLY.findall(joined)
        for item in items.split(",")
    }
    if folded := sorted(f"{module}::{name}" for name, module in variables.items() if (name, module) not in imported):
        raise ValueError(
            "the solve_nh binding does not read these switches of the checkpoint from ICON, so the SDFG would ignore "
            f"the namelist of the run: {', '.join(folded)}"
        )
