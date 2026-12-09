# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""fparser-tree helpers used by the vendored ``ast_desugaring`` package.

Minimal slice of upstream ``dace.frontend.fortran.ast_utils`` -- only the
three pure-fparser helpers the desugaring/pruning/cleanup passes call
(``singular``, ``atmost_one``, ``children_of_type``); the SDFG-construction
helpers there aren't needed here.  Kept import-compatible so the copied
``ast_desugaring`` modules need no source edits.
"""

from collections.abc import Iterator
from typing import Literal, TypeVar, Union, overload

import fparser.two.Fortran2003 as f03
from fparser.two.utils import Base

T = TypeVar("T")


def singular(items: Iterator[T]) -> T:
    """Asserts `items` has exactly 1 item and returns it."""
    it = atmost_one(items)
    assert it is not None, "`items` must not be empty."
    return it


def atmost_one(items: Iterator[T]) -> T | None:
    """Asserts `items` has at most 1 item; returns it or `None`."""
    try:
        it = next(items)
    except StopIteration:
        return None
    try:
        nit = next(items)
    except StopIteration:
        return it
    raise ValueError(f"`items` must have at most 1 item, got: {it}, {nit}, ...")


@overload
def children_of_type(node: Base, typ: str) -> Iterator[Base]: ...


@overload
def children_of_type(node: Base, typ: type[T]) -> Iterator[T]: ...


@overload
def children_of_type(node: Base, typ: tuple[type[T], ...]) -> Iterator[T]: ...


def children_of_type(node: Base, typ: Union[str, type[T], tuple[type[T], ...]]) -> Iterator[Base] | Iterator[T]:
    """Generator over `node`'s children that are of type `typ`."""
    if isinstance(typ, str):
        return (c for c in node.children if type(c).__name__ == typ)
    return (c for c in node.children if isinstance(c, typ))


def function_result_name(fn: f03.Function_Stmt, *, on_missing: Literal["raise", "empty"] = "raise") -> str:
    """The name of a function's result variable: the ``RESULT(name)`` suffix when present, else the function's own name.

    ``on_missing`` controls the no-name fallback: ``"raise"`` raises ``ValueError``
    (the :mod:`fparser_inliner` behaviour), ``"empty"`` returns ``""`` (the
    :mod:`specialize_at_source` behaviour).
    """
    suffix = atmost_one(children_of_type(fn, f03.Suffix))
    if suffix is not None:
        result = atmost_one(children_of_type(suffix, f03.Name))
        if result is not None:
            return result.string
    # Local import: ast_desugaring.utils imports this module, so a top-level
    # import would be circular.
    from dace_fortran.inliner.ast_desugaring.utils import find_name_of_stmt

    name = find_name_of_stmt(fn)
    if name is None:
        if on_missing == "empty":
            return ""
        raise ValueError(f"function statement without a name: {fn}")
    return name


def dummy_arg_names_of_stmt(stmt: Base) -> list[str]:
    """The dummy-argument names of a Subroutine_Stmt / Function_Stmt, in order."""
    dal = next(children_of_type(stmt, (f03.Dummy_Arg_List, f03.Dummy_Arg_Name_List)), None)
    if dal is None:
        return []
    return [str(c) for c in dal.children]
