# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from typing import NamedTuple, Union

import fparser.two.Fortran2003 as f03
from fparser.api import get_reader
from fparser.two.utils import Base, BlockBase, walk

from dace_fortran.inliner import ast_utils

# Type Aliases for common node groupings
# Represents program entry points like the main program, subroutines, and functions.
ENTRY_POINT_OBJECT_CLASSES = (f03.Main_Program, f03.Subroutine_Subprogram, f03.Function_Subprogram)
# Represents nodes that define a new scope (e.g., modules, functions, derived types).
SCOPE_OBJECT_TYPES = Union[
    f03.Main_Program,
    f03.Module,
    f03.Function_Subprogram,
    f03.Subroutine_Subprogram,
    f03.Derived_Type_Def,
    f03.Interface_Block,
    f03.Subroutine_Body,
    f03.Function_Body,
    f03.Stmt_Function_Stmt,
]
SCOPE_OBJECT_CLASSES = (
    f03.Main_Program,
    f03.Module,
    f03.Function_Subprogram,
    f03.Subroutine_Subprogram,
    f03.Derived_Type_Def,
    f03.Interface_Block,
    f03.Subroutine_Body,
    f03.Function_Body,
    f03.Stmt_Function_Stmt,
)
# Represents statements that have a name and are of interest for analysis.
NAMED_STMTS_OF_INTEREST_TYPES = Union[
    f03.Program_Stmt,
    f03.Module_Stmt,
    f03.Function_Stmt,
    f03.Subroutine_Stmt,
    f03.Derived_Type_Stmt,
    f03.Component_Decl,
    f03.Entity_Decl,
    f03.Specific_Binding,
    f03.Generic_Binding,
    f03.Interface_Stmt,
    f03.Stmt_Function_Stmt,
    f03.Proc_Component_Def_Stmt,
    f03.Proc_Decl,
]
NAMED_STMTS_OF_INTEREST_CLASSES = (
    f03.Program_Stmt,
    f03.Module_Stmt,
    f03.Function_Stmt,
    f03.Subroutine_Stmt,
    f03.Derived_Type_Stmt,
    f03.Component_Decl,
    f03.Entity_Decl,
    f03.Specific_Binding,
    f03.Generic_Binding,
    f03.Interface_Stmt,
    f03.Stmt_Function_Stmt,
    f03.Proc_Component_Def_Stmt,
    f03.Proc_Decl,
)


def find_name_of_stmt(node: NAMED_STMTS_OF_INTEREST_TYPES) -> str | None:
    """Name of a statement node, or None for anonymous blocks."""
    if isinstance(node, f03.Specific_Binding):
        # Ref: https://github.com/stfc/fparser/blob/8c870f84edbf1a24dfbc886e2f7226d1b158d50b/src/fparser/two/Fortran2003.py#L2504
        _, _, _, bname, _ = node.children
        name = bname
    elif isinstance(node, f03.Generic_Binding):
        _, bname, _ = node.children
        name = bname
    elif isinstance(node, f03.Interface_Stmt):
        (name,) = node.children
        if name == "ABSTRACT":
            return None
    elif isinstance(node, f03.Proc_Component_Def_Stmt):
        _tgt, _attrs, plist = node.children
        assert len(plist.children) == 1, (
            f"Only one procedure per statement is accepted due to Fparser bug. Break down the line: {node}"
        )
        # Name comes from the proc-decl list, not ``tgt``: for ``procedure(fun), pointer :: nofun``,
        # ``tgt`` is ``fun``, which would mis-name the ``nofun`` component.
        decl = plist.children[0]
        name = decl if isinstance(decl, f03.Name) else ast_utils.singular(ast_utils.children_of_type(decl, f03.Name))
    else:
        # TODO: Test out other type specific ways of finding names.
        name = ast_utils.singular(ast_utils.children_of_type(node, f03.Name))
    if name:
        name = f"{name}"
    return name


def function_result_name(func_stmt: f03.Function_Stmt) -> str:
    """The result variable name of a FUNCTION: the ``RESULT(name)`` suffix
    when present, else the function's own name (nameless statements raise)."""
    suffix = ast_utils.atmost_one(ast_utils.children_of_type(func_stmt, f03.Suffix))
    if suffix is not None:
        result = ast_utils.atmost_one(ast_utils.children_of_type(suffix, f03.Name))
        if result is not None:
            return result.string
    name = find_name_of_stmt(func_stmt)
    if name is None:
        raise ValueError(f"function statement without a name: {func_stmt}")
    return name


def find_name_of_node(node: Base) -> str | None:
    """Name of a node's contained named statement, or None."""
    if isinstance(node, NAMED_STMTS_OF_INTEREST_CLASSES):
        return find_name_of_stmt(node)
    stmt = ast_utils.atmost_one(ast_utils.children_of_type(node, NAMED_STMTS_OF_INTEREST_CLASSES))
    if not stmt:
        return None
    return find_name_of_stmt(stmt)


def defined_proc_names(ast: f03.Program) -> set[str]:
    """Lowercased names of procedures with a body. Interface declarations are not subprograms."""
    subprograms = walk(ast, (f03.Subroutine_Subprogram, f03.Function_Subprogram))
    return {nm.lower() for sp in subprograms if (nm := find_name_of_node(sp))}


def find_ancestor(node: Base, classes: type | tuple[type, ...]) -> Base | None:
    """Nearest strict ancestor of ``node`` that is an instance of ``classes``, or None."""
    anc = node.parent
    while anc is not None and not isinstance(anc, classes):
        anc = anc.parent
    return anc


def enclosing_unit_name(node: Base, ast: f03.Program) -> str:
    """Lowercased name of the module / main program around ``node``, else of the first top-level subroutine."""
    unit = find_ancestor(node, (f03.Module, f03.Main_Program))
    if unit:
        stmt = get_module_or_program_parts(unit)[0]
    else:
        subroutines = list(ast_utils.children_of_type(ast, f03.Subroutine_Subprogram))
        assert subroutines
        stmt = ast_utils.singular(ast_utils.children_of_type(subroutines[0], f03.Subroutine_Stmt))
    return ast_utils.singular(ast_utils.children_of_type(stmt, f03.Name)).string.lower()


def find_scope_ancestor(node: Base) -> SCOPE_OBJECT_TYPES | None:
    """Nearest ancestor node that defines a scope, or None."""
    return find_ancestor(node, SCOPE_OBJECT_CLASSES)


def find_named_ancestor(node: Base) -> NAMED_STMTS_OF_INTEREST_TYPES | None:
    """Nearest named-statement-of-interest ancestor, or None."""
    anc = find_scope_ancestor(node)
    if not anc:
        return None
    return ast_utils.atmost_one(ast_utils.children_of_type(anc, NAMED_STMTS_OF_INTEREST_CLASSES))


def lineage(anc: Base, des: Base) -> tuple[Base, ...] | None:
    """Path from anc to des, or None if des is not a descendant of anc."""
    if anc is des:
        return (anc,)
    if not des.parent:
        return None
    lin = lineage(anc, des.parent)
    if not lin:
        return None
    return (*lin, des)


def _reparent_children(node: Base) -> None:
    """Fixes up `parent` pointers on all children to point back to `node`."""
    for c in node.children:
        if isinstance(c, Base):
            c.parent = node


def set_children(par: Base, children: Iterable[Union[Base, str, None]]) -> None:
    """Replaces `par`'s children, handling both `.items`- and `.content`-based nodes."""
    if isinstance(par, BlockBase):
        if not children:
            remove_self(par)
        else:
            par.content = list(children)
    else:
        par.items = tuple(children)
    if children:
        _reparent_children(par)


def remove_self(nodes: Union[Base, list[Base]]) -> None:
    """Removes one or more nodes from their parent's children."""
    if isinstance(nodes, Base):
        nodes = [nodes]
    for n in nodes:
        remove_children(n.parent, n)


def replace_node(node: Base, subst: Union[None, Base, Iterable[Base]]) -> None:
    """Replaces `node` with `subst` (None deletes it; can be a single node or iterable)."""
    # Ensure substituted nodes aren't the same object reused at multiple sites.
    par = node.parent
    repls: list[Union[Base, str, None]] = []
    found = False
    for c in par.children:
        if c is not node:
            repls.append(c)
            continue
        found = True
        repls.extend([subst] if subst is None or isinstance(subst, Base) else subst)
    if not found and isinstance(par, f03.Loop_Control) and isinstance(subst, Base):
        _, cntexpr, _, _ = par.children
        if cntexpr:
            _loopvar, looprange = cntexpr
            for i in range(len(looprange)):
                if looprange[i] is node:
                    looprange[i] = subst
                    subst.parent = par
    set_children(par, repls)


def append_children(par: Base, children: Union[Base, list[Base]]) -> None:
    """Appends one or more children (a single node or a list) to `par`."""
    if isinstance(children, Base):
        children = [children]
    set_children(par, list(par.children) + children)


def prepend_children(par: Base, children: Union[Base, list[Base]]) -> None:
    """Prepends one or more children (a single node or a list) to `par`."""
    if isinstance(children, Base):
        children = [children]
    set_children(par, children + list(par.children))


def remove_children(par: Base, children: Union[Base, list[Base]]) -> None:
    """Removes specific children (a single node or a list) from `par`."""
    if isinstance(children, Base):
        children = [children]
    cids = {id(c) for c in children}
    repl = [c for c in par.children if id(c) not in cids]
    set_children(par, repl)


def copy_fparser_node(n: Base) -> Base:
    """Copies a node by re-parsing its Fortran text; falls back to deepcopy on failure."""
    try:
        nstr = n.tofortran()
        x = Base.__new__(type(n), get_reader(nstr)) if isinstance(n, BlockBase) else Base.__new__(type(n), nstr)
        assert x is not None
        return x
    except (RuntimeError, AssertionError):
        return deepcopy(n)


class ModuleParts(NamedTuple):
    stmt: Union[f03.Module_Stmt, f03.Program_Stmt]
    spec: f03.Specification_Part | None
    execution: f03.Execution_Part | None
    subprograms: f03.Module_Subprogram_Part | None


def get_module_or_program_parts(
    mod: Union[f03.Module, f03.Main_Program],
) -> ModuleParts:
    """Splits a Module/Main_Program node into (stmt, spec_part, exec_part, subprogram_part)."""
    # A module/program statement must exist.
    stmt = ast_utils.singular(
        ast_utils.children_of_type(mod, f03.Module_Stmt if isinstance(mod, f03.Module) else f03.Program_Stmt)
    )
    specs = list(ast_utils.children_of_type(mod, f03.Specification_Part))
    assert len(specs) <= 1, f"A module/program cannot have more than one specification parts, found {specs} in {mod}"
    exparts = list(ast_utils.children_of_type(mod, f03.Execution_Part))
    assert len(exparts) <= 1, f"A module/program cannot have more than one execution parts, found {exparts} in {mod}"
    subps = list(ast_utils.children_of_type(mod, f03.Module_Subprogram_Part))
    assert len(subps) <= 1, f"A module/program cannot have more than one subprogram parts, found {subps} in {mod}"
    return ModuleParts(stmt, specs[0] if specs else None, exparts[0] if exparts else None, subps[0] if subps else None)
