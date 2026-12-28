# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import contextlib
import functools
import math
import operator
from collections.abc import Callable, Iterable, Iterator
from copy import copy
from dataclasses import dataclass
from typing import Any, NamedTuple, Union

import fparser.two.Fortran2003 as f03
import fparser.two.Fortran2008 as f08
import numpy as np
from fparser.two.utils import Base, BinaryOpBase, NoMatchError, UnaryOpBase, walk

from dace_fortran.inliner import ast_utils

from . import optimizations, types, utils

# Namespace for anonymous interfaces
INTERFACE_NAMESPACE = "__interface__"

#: Length of the spec ``(module, name)`` of an entity declared directly in a module.
MODULE_MEMBER_DEPTH = 2


def is_interface_member(spec: types.SPEC) -> bool:
    """Whether ``spec`` names a procedure declared in an anonymous interface block."""
    return len(spec) >= MODULE_MEMBER_DEPTH and spec[-2] == INTERFACE_NAMESPACE


def ident_spec(node: utils.NAMED_STMTS_OF_INTEREST_TYPES) -> types.SPEC:
    """
    Constructs a unique specifier (a tuple of strings) for a named statement node.
    The spec is built by traversing up the AST and collecting the names of parent scopes,
    creating a fully qualified name for the node.

    :param node: The named statement node to generate a spec for.
    :return: A tuple of strings representing the unique specifier.
    """

    def _ident_spec(_node: utils.NAMED_STMTS_OF_INTEREST_TYPES) -> tuple[str | None, ...]:
        """
        Recursively constructs the spec by prepending the names of ancestor scopes; anonymous blocks contribute ``None``.
        """
        ident_base: tuple[str | None, ...]
        if isinstance(_node, f03.Interface_Stmt):
            ident_base = (INTERFACE_NAMESPACE, utils.find_name_of_stmt(_node))
        else:
            ident_base = (utils.find_name_of_stmt(_node),)
        # Find the next named ancestor.
        anc = utils.find_named_ancestor(_node.parent)
        if not anc:
            return ident_base
        assert isinstance(anc, utils.NAMED_STMTS_OF_INTEREST_CLASSES)
        return _ident_spec(anc) + ident_base

    raw_spec = _ident_spec(node)
    # The last part of the spec cannot be nothing, because we cannot refer to the anonymous blocks.
    assert raw_spec and raw_spec[-1]
    # For the rest, the anonymous blocks puts their content onto their parents.
    return tuple(c for c in raw_spec if c)


def search_scope_spec(node: Base) -> types.SPEC | None:
    """
    Finds the specifier for the scope that contains the given AST node.

    :param node: The node to find the scope for.
    :return: The spec of the containing scope, or None if not found.
    """
    # A basic check to make sure that it is not on the tail of a data-ref.
    if isinstance(node.parent, (f03.Part_Ref, f03.Data_Ref)):
        cnode, par = node, node.parent
        while par and isinstance(par, (f03.Part_Ref, f03.Data_Ref)):
            if par.children[0] is not cnode:
                return None
            cnode, par = par, par.parent

    scope = utils.find_scope_ancestor(node)
    if not scope:
        return None
    lin = utils.lineage(scope, node)
    assert lin

    par = node.parent
    if isinstance(scope, f03.Derived_Type_Def) and any(
        isinstance(x, (f03.Explicit_Shape_Spec, f03.Component_Initialization, f03.Kind_Selector, f03.Char_Selector))
        for x in lin
    ):
        # We're using `node` to describe a shape, an initialization etc. inside a type def. So, `node`` must have been
        # defined earlier.
        return search_scope_spec(scope)
    if isinstance(par, f03.Actual_Arg_Spec):
        kw, _ = par.children
        if node is kw:
            # We're describing a keyword, which is not really an identifiable object.
            # Identity, NOT name equality: a ``kw=value`` argument whose value name
            # happens to equal the keyword (e.g. ``use_g2g=use_g2g``) must still
            # resolve the VALUE name to its real declaration.
            return None
    if isinstance(scope, f03.Stmt_Function_Stmt):
        stmt = scope
    else:
        stmt = ast_utils.atmost_one(ast_utils.children_of_type(scope, utils.NAMED_STMTS_OF_INTEREST_CLASSES))
    assert stmt is not None, f"scope `{scope}` carries no named statement"
    if not utils.find_name_of_stmt(stmt):
        # If this is an anonymous object, the scope has to be outside.
        return search_scope_spec(scope.parent)
    return ident_spec(stmt)


def find_scope_spec(node: Base) -> types.SPEC:
    """
    A wrapper around `search_scope_spec` that asserts a scope is always found.

    :param node: The node to find the scope for.
    :return: The spec of the containing scope.
    """
    spec = search_scope_spec(node)
    assert spec, f"cannot find scope for: ```\n{node.tofortran()}```"
    return spec


def search_local_alias_spec(node: f03.Name) -> types.SPEC | None:
    """
    Constructs a potential alias spec for a name node in its local scope.
    This spec represents how the name would be identified if it were defined in the current scope.

    :param node: The Name node.
    :return: The potential local alias spec, or None if it cannot be formed.
    """
    name, par = node.string, node.parent
    scope_spec = search_scope_spec(node)
    if scope_spec is None:
        return None
    if isinstance(par, (f03.Part_Ref, f03.Data_Ref, f03.Data_Pointer_Object)):
        # If we are in a data-ref then we need to get to the root.
        while isinstance(par.parent, f03.Data_Ref):
            par = par.parent
        while isinstance(par, (f03.Data_Ref, f03.Part_Ref, f03.Data_Pointer_Object)):
            par, _ = par.children[0], par.children[1:]
        assert isinstance(par, f03.Name)
        if par != node:
            # Components do not really have a local alias.
            return None
    elif isinstance(par, f03.Kind_Selector):
        # Reserved name in this context.
        if name.upper() == "KIND":
            return None
    elif isinstance(par, f03.Char_Selector):
        # Reserved name in this context.
        if name.upper() in {"KIND", "LEN"}:
            return None
    elif isinstance(par, f03.Actual_Arg_Spec):
        # Keywords cannot be aliased.  Identity, NOT name equality: the VALUE of a
        # ``kw=value`` argument whose value name equals the keyword (e.g.
        # ``use_g2g=use_g2g``) is a real reference and must alias normally.
        kw, _ = par.children
        if node is kw:
            return None
    return (*scope_spec, name)


def search_real_local_alias_spec_from_spec(loc: types.SPEC, alias_map: types.SPEC_TABLE) -> types.SPEC | None:
    """
    Given a potential local spec, this function finds the actual spec it maps to in the alias table.
    It searches the current scope and parent scopes.

    :param loc: The local spec to resolve.
    :param alias_map: The table mapping alias specs to their canonical defining nodes.
    :return: The resolved spec from the alias map, or None if not found.
    """
    while len(loc) > 1 and loc not in alias_map:
        # The name is not immediately available in the current scope, but may be it is in the parent's scope.
        iface_loc = (*loc[:-2], INTERFACE_NAMESPACE, loc[-1])
        if iface_loc in alias_map:
            return iface_loc
        loc = (*loc[:-2], loc[-1])
    return loc if loc in alias_map else None


def search_real_local_alias_spec(node: f03.Name, alias_map: types.SPEC_TABLE) -> types.SPEC | None:
    """
    Finds the canonical spec for a Name node by first finding its local alias spec
    and then resolving it using the alias map.

    :param node: The Name node to resolve.
    :param alias_map: The alias map.
    :return: The resolved canonical spec, or None if not found.
    """
    loc = search_local_alias_spec(node)
    if not loc:
        return None
    return search_real_local_alias_spec_from_spec(loc, alias_map)


def identifier_specs(ast: f03.Program) -> types.SPEC_TABLE:
    """
    Walks the AST and creates an initial mapping from a unique specifier (SPEC) to the
    node that defines it for all named entities of interest.

    :param ast: The root of the fparser AST.
    :return: A dictionary mapping canonical specs to their defining fparser nodes.
    """
    ident_map: types.SPEC_TABLE = {}
    for stmt in walk(ast, utils.NAMED_STMTS_OF_INTEREST_CLASSES):
        assert isinstance(stmt, utils.NAMED_STMTS_OF_INTEREST_CLASSES)
        if isinstance(stmt, f03.Interface_Stmt) and not utils.find_name_of_stmt(stmt):
            # There can be anonymous blocks, e.g., interface blocks, which cannot be identified.
            continue
        spec = ident_spec(stmt)
        if isinstance(stmt, f03.Stmt_Function_Stmt):
            # An exception is statement-functions, which must have a dummy variable already declared in the same scope.
            continue
        if isinstance(stmt, f03.Target_Entity_Decl) and spec in ident_map:
            # Some target functions have dummy variables already declared as well.
            continue
        assert spec not in ident_map, f"{spec}"
        ident_map[spec] = stmt
    return ident_map


class AnalysisOptions:
    """Process-wide switches of the inliner analysis passes."""

    __slots__ = ("tolerate_external_uses",)

    #: When True, :func:`alias_specs` does not assert on a ``USE`` of a module
    #: (or of a name from a module) that is absent from the parsed sources --
    #: it skips aliasing that import and leaves the name unresolved.  This lets
    #: the inliner ingest a kernel whose enclosing module ``USE``s an external
    #: library that has no Fortran source on the search path (ICON: ``netcdf``,
    #: ``mpi``, ``cdi`` ...): the import is left dangling and the reachability
    #: pruning then drops the (unused) procedures that referenced it.  Enabled
    #: only around the inliner pipeline (see
    #: :func:`dace_fortran.fparser_inliner.inline_to_ast`); default-off keeps the
    #: strict resolution the upstream desugaring tests rely on.
    tolerate_external_uses: bool

    def __init__(self) -> None:
        self.tolerate_external_uses = False


OPTIONS = AnalysisOptions()


@contextlib.contextmanager
def tolerate_external_uses(enabled: bool = True) -> Iterator[None]:
    """Temporarily set ``OPTIONS.tolerate_external_uses`` (see its docstring)."""
    prev = OPTIONS.tolerate_external_uses
    OPTIONS.tolerate_external_uses = enabled
    try:
        yield
    finally:
        OPTIONS.tolerate_external_uses = prev


def alias_specs(ast: f03.Program) -> types.SPEC_TABLE:
    """
    Builds a comprehensive map of all identifiers, resolving `USE` statements, `ONLY` clauses,
    renames, and derived type inheritance (`EXTENDS`). This allows any name in any scope to be
    resolved to its original declaration.

    :param ast: The root of the fparser AST.
    :return: A complete alias map from any accessible name spec to its canonical declaration node.
    """
    ident_map = identifier_specs(ast)
    alias_map: types.SPEC_TABLE = dict(ident_map.items())

    for stmt in walk(ast, f03.Use_Stmt):
        mod_name = ast_utils.singular(ast_utils.children_of_type(stmt, f03.Name)).string
        mod_spec = (mod_name,)

        scope_spec = find_scope_spec(stmt)
        use_spec = (*scope_spec, mod_name)

        if mod_spec not in ident_map:
            # An external module with no Fortran source on the search path
            # (e.g. ICON's ``netcdf`` / ``mpi``).  When tolerating, leave its
            # imports unresolved and let pruning drop the code that used them.
            if OPTIONS.tolerate_external_uses:
                continue
            assert mod_spec in ident_map, mod_spec
        # The module's name cannot be used as an identifier in this scope anymore, so just point to the module.
        alias_map[use_spec] = ident_map[mod_spec]

        olist = ast_utils.atmost_one(ast_utils.children_of_type(stmt, f03.Only_List))
        if not olist:
            # If there is no only list, all the top level (public) symbols are considered aliased.
            alias_updates: types.SPEC_TABLE = {}
            for k, v in alias_map.items():
                if len(k) < len(mod_spec) + 1 or len(k) > len(mod_spec) + 2 or k[: len(mod_spec)] != mod_spec:
                    continue
                if len(k) == len(mod_spec) + 2 and k[len(mod_spec)] != INTERFACE_NAMESPACE:
                    continue
                alias_spec = scope_spec + k[-1:]
                if alias_spec in alias_updates and not isinstance(v, f03.Interface_Stmt):
                    continue
                alias_updates[alias_spec] = v
            alias_map.update(alias_updates)
        else:
            # Otherwise, only specific identifiers are aliased.
            for c in olist.children:
                assert isinstance(c, (f03.Name, f03.Rename, f03.Generic_Spec))
                if isinstance(c, f03.Name):
                    src, tgt = c, c
                elif isinstance(c, f03.Rename):
                    _, src, tgt = c.children
                else:  # Generic_Spec, by the assertion above
                    src, tgt = c, c
                src, tgt = f"{src}", f"{tgt}"
                src_spec: types.SPEC = (*scope_spec, src)
                tgt_spec: types.SPEC = (*mod_spec, tgt)
                if (*mod_spec, INTERFACE_NAMESPACE, tgt) in alias_map:
                    # If there is an interface and a subroutine of the same name, the interface is selected.
                    tgt_spec = (*mod_spec, INTERFACE_NAMESPACE, tgt)
                # `tgt_spec` must have already been resolved if we have sorted the modules properly.
                if tgt_spec not in alias_map:
                    # A specific name imported from a module that is present but
                    # does not define it (e.g. a partial external/stub module).
                    # Tolerate as above: leave it unresolved for pruning to drop.
                    if OPTIONS.tolerate_external_uses:
                        continue
                    assert tgt_spec in alias_map, f"{src_spec} => {tgt_spec}"
                alias_map[src_spec] = alias_map[tgt_spec]

    for dt in walk(ast, f03.Derived_Type_Stmt):
        attrs, _name, _ = dt.children
        if not attrs:
            continue
        dtspec = ident_spec(dt)
        extends = ast_utils.atmost_one(
            a.children[1] for a in attrs.children if isinstance(a, f03.Type_Attr_Spec) and a.children[0] == "EXTENDS"
        )
        if not extends:
            continue
        scope_spec = find_scope_spec(dt)
        base_dtspec = find_real_ident_spec(extends.string, scope_spec, alias_map)
        updates = {}
        for k, v in alias_map.items():
            if k[: len(base_dtspec)] != base_dtspec:
                continue
            # Parent-component access: ``derived % base_type_name % comp`` keeps
            # the base type name as an explicit selector.
            updates[dtspec + k[len(base_dtspec) - 1 :]] = v
            # Direct inherited access: Fortran flattens an extended type's
            # inherited components and type-bound procedures into the derived
            # type's own namespace, so ``derived % comp`` must resolve too.  A
            # member the derived type redefines (override) already owns its key
            # and must NOT be shadowed by the inherited one.
            rel = k[len(base_dtspec) :]
            if rel and dtspec + rel not in alias_map:
                updates[dtspec + rel] = v
        alias_map.update(updates)

    assert set(ident_map.keys()).issubset(alias_map.keys())
    return alias_map


def search_real_ident_spec(
    ident: str,
    in_spec: types.SPEC,
    alias_map: types.SPEC_TABLE,
    node_types: Union[type, tuple[type, ...]] | None = None,
) -> types.SPEC | None:
    """
    Searches for the canonical (real) specifier for an identifier string within a given scope.
    It traverses up the scope hierarchy until the identifier is found in the alias map.

    :param ident: The identifier string to search for.
    :param in_spec: The spec of the scope to start the search from.
    :param alias_map: The complete alias map.
    :param node_type: (Optional) A node type or a tuple of node types to which identifier should map.
    :return: The canonical spec of the identifier, or None if not found.
    """
    k = (*in_spec, ident)
    if k in alias_map and (
        (node_types is None) or isinstance(alias_map[k], node_types)
    ):  # if type specified, only return if node matches desired type
        return ident_spec(alias_map[k])
    k = (*in_spec, INTERFACE_NAMESPACE, ident)
    if k in alias_map and (
        (node_types is None) or isinstance(alias_map[k], node_types)
    ):  # if type specified, only return if node matches desired type
        return ident_spec(alias_map[k])
    if not in_spec:
        return None
    return search_real_ident_spec(ident, in_spec[:-1], alias_map, node_types)


def find_real_ident_spec(
    ident: str,
    in_spec: types.SPEC,
    alias_map: types.SPEC_TABLE,
    node_types: Union[type, tuple[type, ...]] | None = None,
) -> types.SPEC:
    """
    A wrapper around `search_real_ident_spec` that asserts an identifier is always found.

    :param ident: The identifier string to search for.
    :param in_spec: The spec of the scope to start the search from.
    :param alias_map: The complete alias map.
    :param node_type: (Optional) A node type or a tuple of node types to which identifier should map.
    :return: The canonical spec of the identifier.
    """
    spec = search_real_ident_spec(ident, in_spec, alias_map, node_types)
    assert spec, f"cannot find {ident} / {in_spec}"
    return spec


def find_real_ident_spec_tolerant(
    ident: str,
    in_spec: types.SPEC,
    alias_map: types.SPEC_TABLE,
    node_types: Union[type, tuple[type, ...]] | None = None,
) -> types.SPEC | None:
    """Resolve ``ident`` to its canonical spec with a single lookup.  Under
    :data:`OPTIONS` an unresolved external symbol returns ``None``
    (the caller substitutes a match-anything type) instead of asserting;
    otherwise this asserts exactly like :func:`find_real_ident_spec`."""
    spec = search_real_ident_spec(ident, in_spec, alias_map, node_types)
    if spec is None and not OPTIONS.tolerate_external_uses:
        raise AssertionError(f"cannot find {ident} / {in_spec}")
    return spec


def _find_type_decl_node(node: f03.Entity_Decl) -> Base | None:
    anc = node.parent
    while anc and not ast_utils.atmost_one(
        ast_utils.children_of_type(anc, (f03.Intrinsic_Type_Spec, f03.Declaration_Type_Spec))
    ):
        anc = anc.parent
    return anc


# --- Start of Constant Evaluation Logic ---
# This section contains functions to evaluate constant expressions at "compile time".
# It handles intrinsic functions, type kinds, and arithmetic/logical operations.


_BITS_PER_BYTE = 8

#: ``SELECTED_REAL_KIND(p, r)``: the first kind whose (max decimal precision, max decimal exponent range) holds both;
#: limits are flang's; anything larger is DOUBLE_KIND.
_REAL_KIND_LIMITS = ((2, 3, 4), (3, 2, 37), (4, 6, 37))


def _eval_selected_int_kind(p: Union[int, np.integer]) -> int:
    """Calculates the integer kind value from a given precision."""
    # Copied logic from `replace_int_kind()` elsewhere in the project.
    # avoid int overflow in numpy 2.0
    precision = int(p)
    # magnitude bits plus the sign bit, rounded up to whole bytes, then to the next kind that exists
    min_bytes = math.ceil((math.log2(10**precision) + 1) / _BITS_PER_BYTE)
    fitting = [k for k in types.INT_KIND_TYPES if k >= min_bytes]
    assert fitting, f"no INTEGER kind holds {precision} decimal digits"
    return fitting[0]


def _eval_selected_real_kind(p: int, r: int) -> int:
    """Calculates the real kind value from a given precision and range."""
    # Copied logic from `replace_real_kind()` elsewhere in the project.
    for kind, max_precision, max_range in _REAL_KIND_LIMITS:
        if p <= max_precision and r <= max_range:
            return kind
    return types.DOUBLE_KIND


def _cdiv(x: types.NUMPY_TYPES, y: types.NUMPY_TYPES) -> types.NUMPY_TYPES:
    """Fortran ``/``: integer division truncates toward zero, real division is exact."""
    if not (types.is_numpy_int(x) and types.is_numpy_int(y)):
        return operator.truediv(x, y)
    quotient = operator.floordiv(x, y)
    # Python floors; step back toward zero when the quotient is negative and inexact.
    if (x % y != 0) and ((x < 0) != (y < 0)):
        quotient += 1
    return quotient


def _anint(x: types.NUMPY_REALS_TYPES) -> types.NUMPY_REALS_TYPES:
    """Fortran ``ANINT``: the nearest whole number, halves away from zero."""
    whole = np.trunc(x)
    return whole + np.copysign(1.0, x) if np.abs(x - whole) >= 0.5 else whole


def _kind_of(value: types.NUMPY_TYPES) -> np.int32:
    """Fortran ``KIND`` of an evaluated constant."""
    return np.int32(4 if isinstance(value, np.bool_) else value.dtype.itemsize)


UNARY_OPS: dict[str, Callable[..., Any]] = {
    ".NOT.": np.logical_not,
    "-": operator.neg,
}

BINARY_OPS: dict[str, Callable[..., Any]] = {
    "<": operator.lt,
    ">": operator.gt,
    "==": operator.eq,
    "/=": operator.ne,
    "<=": operator.le,
    ">=": operator.ge,
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": _cdiv,
    ".OR.": np.logical_or,
    ".AND.": np.logical_and,
    ".XOR.": np.logical_xor,
    "**": operator.pow,
}

# A mapping of Fortran intrinsic function names to their numpy equivalents.
# TODO: Bessel, Complex constructors, DiM, ErF, ErFC
INTR_FNS: dict[str, Callable[..., Any]] = {
    "ABS": np.fabs,
    "ACOS": np.arccos,
    "AIMAG": np.imag,
    "AINT": np.trunc,
    "AND": np.logical_and,
    "ANINT": _anint,
    "ASIN": np.arcsin,
    "ATAN": np.arctan,
    "ATAN2": np.arctan2,
    "CONJ": np.conj,
    "COS": np.cos,
    "COSH": np.cosh,
    "EXP": np.exp,
    "IMAG": np.imag,
    "IMAGPART": np.imag,
    "LOG": np.log,
    "LOG10": np.log10,
    "MAX": lambda *x: functools.reduce(np.maximum, x),
    "MIN": lambda *x: functools.reduce(np.minimum, x),
    # MOD truncates (sign of the dividend), MODULO floors (sign of the divisor).
    "MOD": np.fmod,
    "MODULO": np.mod,
    "NOT": np.logical_not,
    "OR": np.logical_or,
    "REALPART": np.real,
    "SIGN": np.copysign,
    "SIN": np.sin,
    "SINH": np.sinh,
    "SQRT": np.sqrt,
    "TAN": np.tan,
    "TANH": np.tanh,
    "XOR": np.logical_xor,
}

# The ``INTR_FNS`` entries that also fold on integer operands.
INTEGER_INTR_FNS = frozenset({"MOD", "MODULO"})


def _eval_int_literal(
    x: Union[f03.Signed_Int_Literal_Constant, f03.Int_Literal_Constant], alias_map: types.SPEC_TABLE
) -> types.NUMPY_INTS_TYPES:
    """Evaluates an integer literal constant, resolving its kind if specified."""
    num, kind = x.children
    # A named kind (`0_wp`, `1_i8`) parses as a Name node; normalize it to its
    # string form before the comparisons below, mirroring _eval_real_literal.
    if isinstance(kind, f03.Name):
        kind = kind.string
    if kind is None:
        kind = types.DEFAULT_KIND
    if str(kind) in types.ISO_C_KINDS:
        kind = types.ISO_C_KINDS[str(kind)]
    elif kind in {str(k) for k in types.INT_KIND_TYPES}:
        kind = np.int32(kind)
    else:
        kind_spec = search_real_local_alias_spec_from_spec((*find_scope_spec(x), str(kind)), alias_map)
        if kind_spec:
            kind_decl = alias_map[kind_spec]
            kind_node, _, _, _ = kind_decl.children
            kind = const_eval_basic_type(kind_node, alias_map)
            assert type(kind) is np.int32
    assert kind in types.INT_KIND_TYPES
    return types.INT_KIND_TYPES[int(kind)](num)


def _eval_real_literal(
    x: Union[f03.Signed_Real_Literal_Constant, f03.Real_Literal_Constant], alias_map: types.SPEC_TABLE
) -> types.NUMPY_REALS_TYPES | None:
    """Evaluate a real literal constant, resolving its kind if specified.

    Returns ``None`` when the kind cannot be reduced to a supported single/double
    width (an unresolvable kind name, a kind chain the evaluator can't fold, or a
    non-{4,8} kind such as FP16).  Const-evaluation is best-effort: a literal that
    can't be folded is left for flang to resolve, so callers treat ``None`` as
    "not a compile-time constant" rather than an error.
    """
    num, kind = x.children
    if isinstance(kind, f03.Name):
        kind = kind.string
    if kind is None:
        if "D" in num.upper():
            num = num.upper().replace("D", "e")
            kind = 8
        else:
            kind = 4
    elif isinstance(kind, str):
        # Named kind parameter (``1.0_JPRB``): resolve it through the alias map.
        kind_spec = search_real_local_alias_spec_from_spec((*find_scope_spec(x), str(kind)), alias_map)
        if not kind_spec:
            return None
        kind_decl = alias_map[kind_spec]
        kind_node, _, _, _ = kind_decl.children
        kind = const_eval_basic_type(kind_node, alias_map)
        if type(kind) is not np.int32:
            return None
    else:
        # Numeric kind literal (``1.0_8``): evaluate the kind expression directly.
        kind_val = const_eval_basic_type(kind, alias_map)
        if kind_val is None or type(kind_val) not in (np.int32, np.int64):
            return None
        kind = int(kind_val)
    if kind not in types.REAL_KIND_TYPES:
        return None
    return types.REAL_KIND_TYPES[int(kind)](num)


def const_eval_basic_type(expr: Base, alias_map: types.SPEC_TABLE) -> types.NUMPY_TYPES | None:
    """
    Recursively evaluates a constant expression tree.

    :param expr: The fparser expression node.
    :param alias_map: The alias map for resolving symbols.
    :return: The evaluated value as a numpy scalar, or None if the expression is not constant.
    """
    if isinstance(expr, f03.Data_Ref):
        return None
    if isinstance(expr, (f03.Name, f03.Part_Ref)):
        name, subsc = expr.children if isinstance(expr, f03.Part_Ref) else (expr, None)
        spec = search_real_local_alias_spec(name, alias_map)
        if not spec:
            return None
        decl = alias_map[spec]
        if not isinstance(decl, f03.Entity_Decl):
            return None
        typ = find_type_of_entity(decl, alias_map)
        if not typ or not typ.const or len(typ.shape) != bool(subsc):
            return None
        init = ast_utils.atmost_one(ast_utils.children_of_type(decl, f03.Initialization))
        if init is None:
            return None
        _, iexpr = init.children
        if f"{iexpr}" == "NULL()":
            return None
        if subsc:
            # Rank-1 element: all values must fold, else a value's position is unknown.
            shape = walk(decl.children[1] or decl.parent.parent.children[1], f03.Explicit_Shape_Spec)
            idx = const_eval_basic_type(subsc.children[0], alias_map)
            if idx is None or len(shape) != 1 or not isinstance(iexpr, f03.Array_Constructor):
                return None
            lbound = shape[0].children[0]
            lbound = const_eval_basic_type(lbound, alias_map) if lbound else 1
            elements: list[Any] = [const_eval_basic_type(v, alias_map) for v in iexpr.children[1].children]
            if lbound is None or any(v is None for v in elements) or not lbound <= idx < lbound + len(elements):
                return None
            try:
                return optimizations.val_2_np_lit(elements[int(idx) - int(lbound)], typ.spec)
            except (NotImplementedError, ValueError):
                return None
        val = const_eval_basic_type(iexpr, alias_map)
        if val is None:
            # A self-contained program's PARAMETER always has a constant
            # initializer (the assert is a real invariant); in a large
            # tolerate-externals closure the initializer can reference an
            # unresolved external entity, so the entity is simply not a
            # compile-time constant here -- return None per this evaluator's
            # contract instead of asserting.
            assert OPTIONS.tolerate_external_uses
            return None
        # A literal cannot carry a non-default LOGICAL kind, so such a constant stays a name.
        if typ.spec[0].startswith("LOGICAL") and typ.spec not in (("LOGICAL",), ("LOGICAL4",)):
            return None
        return optimizations.val_2_np_lit(val, typ.spec)
    if isinstance(expr, f03.Intrinsic_Function_Reference):
        intr, raw_args = expr.children
        args: list[Base] = list(raw_args.children) if raw_args else []
        if intr.string == "EPSILON":
            (a,) = args
            a = const_eval_basic_type(a, alias_map)
            if types.is_numpy_real(a):
                return type(a)(np.finfo(type(a)).eps)
        elif intr.string == "KIND":
            (a,) = args
            a = const_eval_basic_type(a, alias_map)
            if a is not None:
                return _kind_of(a)
        elif intr.string in INTR_FNS:
            avals = tuple(const_eval_basic_type(a, alias_map) for a in args)
            if all(types.is_numpy_real(a) for a in avals) or (
                intr.string in INTEGER_INTR_FNS and all(types.is_numpy_int(a) for a in avals)
            ):
                return INTR_FNS[intr.string](*avals)
        elif intr.string == "SELECTED_REAL_KIND":
            # P and R are optional and bind by position or keyword; an absent one is 0.
            x = (a.children if isinstance(a, f03.Actual_Arg_Spec) else (k, a) for k, a in zip("PR", args, strict=False))
            vals = {str(k).upper(): const_eval_basic_type(v, alias_map) for k, v in x}
            p, r = vals.get("P", 0), vals.get("R", 0)
            if p is None or r is None or "RADIX" in vals:
                return None
            return np.int32(_eval_selected_real_kind(int(p), int(r)))
        elif intr.string == "SELECTED_INT_KIND":
            (p,) = args
            p = const_eval_basic_type(p, alias_map)
            if p is None:
                return None
            return np.int32(_eval_selected_int_kind(int(p)))
        elif intr.string == "INT":
            kind: Union[int, types.NUMPY_TYPES] | None = types.DEFAULT_KIND
            value_arg, *kind_arg = args
            if kind_arg:
                kind = const_eval_basic_type(kind_arg[0], alias_map)
            num = const_eval_basic_type(value_arg, alias_map)
            if num is None or kind is None or int(kind) not in types.INT_KIND_TYPES:
                return None
            return types.INT_KIND_TYPES[int(kind)](int(num))
        elif intr.string == "REAL":
            value_arg, *kind_arg = args
            kind = const_eval_basic_type(kind_arg[0], alias_map) if kind_arg else types.DEFAULT_KIND
            num = const_eval_basic_type(value_arg, alias_map)
            if num is None or kind is None or int(kind) not in types.REAL_KIND_TYPES:
                return None
            return types.REAL_KIND_TYPES[int(kind)](num)
    elif isinstance(expr, (f03.Int_Literal_Constant, f03.Signed_Int_Literal_Constant)):
        return _eval_int_literal(expr, alias_map)
    elif isinstance(expr, f03.Logical_Literal_Constant):
        return np.bool_(expr.tofortran().upper() == ".TRUE.")
    elif isinstance(expr, (f03.Real_Literal_Constant, f03.Signed_Real_Literal_Constant)):
        return _eval_real_literal(expr, alias_map)
    elif isinstance(expr, BinaryOpBase):
        lv, op, rv = expr.children
        if op in BINARY_OPS:
            lv = const_eval_basic_type(lv, alias_map)
            rv = const_eval_basic_type(rv, alias_map)
            if op == ".AND." and (lv is np.bool_(False) or rv is np.bool_(False)):
                return np.bool_(False)
            if op == ".OR." and (lv is np.bool_(True) or rv is np.bool_(True)):
                return np.bool_(True)
            if lv is None or rv is None:
                return None
            return BINARY_OPS[op](lv, rv)
    elif isinstance(expr, UnaryOpBase):
        op, val = expr.children
        if op in UNARY_OPS:
            val = const_eval_basic_type(val, alias_map)
            if val is None:
                return None
            return UNARY_OPS[op](val)
    elif isinstance(expr, f03.Parenthesis):
        _, x, _ = expr.children
        return const_eval_basic_type(x, alias_map)
    elif isinstance(expr, f03.Hex_Constant):
        x = expr.string
        assert f"{x[:2]}{x[-1:]}" in {'Z""', "Z''"}
        x = x[2:-1]
        return np.int64(int(x, 16))

    return None


# --- End of Constant Evaluation Logic ---


def find_type_of_entity(
    node: Union[f03.Entity_Decl, f03.Component_Decl], alias_map: types.SPEC_TABLE
) -> types.TYPE_SPEC | None:
    """
    Determines the type (as a TYPE_SPEC object) of a declared entity or component.

    :param node: The entity or component declaration node.
    :param alias_map: The alias map for resolving type names and kinds.
    :return: A TYPE_SPEC object representing the entity's type, or None if it cannot be determined.
    """
    anc = _find_type_decl_node(node)
    if not anc:
        return None
    node_name, _, _, _ = node.children
    typ, attrs, _ = anc.children
    assert isinstance(typ, (f03.Intrinsic_Type_Spec, f03.Declaration_Type_Spec))
    attrs = attrs.tofortran() if attrs else ""

    extra_dim = None
    spec: types.SPEC
    if isinstance(typ, f03.Intrinsic_Type_Spec):
        ACCEPTED_TYPES = {"INTEGER", "REAL", "COMPLEX", "DOUBLE PRECISION", "DOUBLE COMPLEX", "LOGICAL", "CHARACTER"}
        typ_name, kind = typ.children
        assert typ_name in ACCEPTED_TYPES, typ_name

        if isinstance(kind, f03.Length_Selector):
            assert typ_name == "CHARACTER"
            extra_dim = (":",)
        elif isinstance(kind, f03.Kind_Selector):
            assert typ_name in {"INTEGER", "REAL", "COMPLEX", "LOGICAL"}
            # ``(KIND = expr)`` parses to 3 children ('(', expr, ')'); the
            # star-kind form ``TYPE*N`` to 2 children ('*', expr).
            kind = kind.children[1] if kind.children[0] == "(" else kind.children[-1]
            kind_val = const_eval_basic_type(kind, alias_map) or types.DEFAULT_KIND
            # For COMPLEX the kind names the width of EACH real component
            # (COMPLEX(4) -> COMPLEX4 -> 2xFP32; COMPLEX(8) -> COMPLEX8 -> 2xFP64),
            # matching the REAL suffix convention.
            typ_name = f"{typ_name}{int(kind_val)}"
        elif kind is None:
            if typ_name in {"INTEGER", "REAL", "COMPLEX"}:
                typ_name = f"{typ_name}4"
            elif typ_name == "DOUBLE PRECISION":
                typ_name = "REAL8"
            elif typ_name == "DOUBLE COMPLEX":
                typ_name = "COMPLEX8"
        spec = (typ_name,)
    else:  # Declaration_Type_Spec, by the assertion above
        _, typ_name_node = typ.children
        typ_name = typ_name_node.string if isinstance(typ_name_node, f03.Name) else str(typ_name_node)
        resolved_spec = find_real_ident_spec_tolerant(typ_name, ident_spec(node), alias_map)
        # An unresolvable declared type under tolerance -- a ``CLASS(*)`` unlimited polymorphic component
        # (``typ_name == '*'``) or a type whose definition has no source (external) -- gets the match-anything
        # spec but KEEPS the entity's real shape/attributes (built below) so downstream subscript/component
        # tracing does not crash on it.
        spec = resolved_spec if resolved_spec is not None else ("*",)

    is_arg = False
    scope_spec = find_scope_spec(node)
    assert scope_spec in alias_map
    if isinstance(alias_map[scope_spec], (f03.Function_Stmt, f03.Subroutine_Stmt)):
        _, _, dummy_args, _ = alias_map[scope_spec].children
        dummy_args = dummy_args.children if dummy_args else tuple()
        is_arg = any(a.string == node_name.string for a in dummy_args)

    attrs_list = [attrs] if attrs else []
    _, shape, _, _ = node.children
    if shape is not None:
        attrs_list.append(f"DIMENSION({shape.tofortran()})")
    attrs_str = ", ".join(attrs_list)
    tspec = types.TYPE_SPEC(spec, attrs_str, is_arg)
    if extra_dim:
        tspec.shape += extra_dim
    return tspec


class DataRefRoot(NamedTuple):
    root: Base
    root_type: types.TYPE_SPEC
    components: list[Base]


def dataref_root(
    dref: Union[f03.Name, f03.Data_Ref, f03.Data_Pointer_Object], scope_spec: types.SPEC, alias_map: types.SPEC_TABLE
) -> DataRefRoot:
    """
    Helper function to deconstruct a data reference (e.g., `a % b % c`) into its root variable
    and the list of subsequent component accesses.

    :param dref: The data reference node.
    :param scope_spec: The scope in which the reference appears.
    :param alias_map: The alias map for resolving the root variable.
    :return: A tuple of (root_node, root_type, list_of_component_nodes).
    """
    if isinstance(dref, f03.Name):
        root, rest = dref, []
    else:
        root, *rest = dref.children
        assert rest, f"a data reference names a component after its root: {dref}"
        rest = [r for r in rest if r != "%"]

    if isinstance(root, f03.Name):
        root_spec = find_real_ident_spec(root.string, scope_spec, alias_map)
        assert root_spec in alias_map, f"cannot find: {root_spec} / {dref} in {scope_spec}"
        root_type = find_type_of_entity(alias_map[root_spec], alias_map)
    else:
        root_type = find_type_dataref(root, scope_spec, alias_map)
    assert root_type

    return DataRefRoot(root, root_type, rest)


def find_dataref_component_spec(
    dref: Union[f03.Name, f03.Data_Ref], scope_spec: types.SPEC, alias_map: types.SPEC_TABLE
) -> types.SPEC:
    """
    Finds the canonical spec for the final component in a data reference.
    For `a % b % c`, this would return the spec for `c`.

    :param dref: The data reference node.
    :param scope_spec: The scope of the reference.
    :param alias_map: The alias map.
    :return: The canonical spec of the final component.
    """
    _, root_type, rest = dataref_root(dref, scope_spec, alias_map)
    cur_type = root_type
    for comp in rest[:-1]:
        if cur_type.spec == MATCH_ALL.spec:
            # A component of an externalised/unresolvable type (MATCH_ALL has no
            # members to resolve against) is itself unknown -- return MATCH_ALL,
            # mirroring find_type_dataref. Strict mode keeps the assert.
            assert OPTIONS.tolerate_external_uses
            return MATCH_ALL.spec
        part_name = comp.children[0] if isinstance(comp, f03.Part_Ref) else comp
        comp_spec = find_real_ident_spec(part_name.string, cur_type.spec, alias_map)
        assert comp_spec in alias_map, f"cannot find: {comp_spec} / {dref} in {scope_spec}"
        comp_type = find_type_of_entity(alias_map[comp_spec], alias_map)
        assert comp_type
        cur_type = comp_type

    if cur_type.spec == MATCH_ALL.spec:
        assert OPTIONS.tolerate_external_uses
        return MATCH_ALL.spec
    comp = rest[-1]
    part_name = comp.children[0] if isinstance(comp, f03.Part_Ref) else comp
    comp_spec = find_real_ident_spec(part_name.string, cur_type.spec, alias_map)
    assert comp_spec in alias_map, f"cannot find: {comp_spec} / {dref} in {scope_spec}"
    return comp_spec


def find_type_dataref(
    dref: Union[f03.Name, f03.Part_Ref, f03.Data_Ref, f03.Data_Pointer_Object],
    scope_spec: types.SPEC,
    alias_map: types.SPEC_TABLE,
) -> types.TYPE_SPEC:
    """
    Determines the type of a data reference by traversing its components.
    Handles array slicing by adjusting the shape of the returned type.

    :param dref: The data reference node.
    :param scope_spec: The scope of the reference.
    :param alias_map: The alias map.
    :return: A TYPE_SPEC object for the final component in the data reference.
    """
    _, root_type, rest = dataref_root(dref, scope_spec, alias_map)
    cur_type = root_type

    def _subscripted_type(t: types.TYPE_SPEC, pref: f03.Part_Ref) -> types.TYPE_SPEC:
        pname, subs = pref.children
        if not t.shape:
            # A match-anything type (external / ``CLASS(*)`` under tolerance) has
            # an unknown rank, so allow subscripts on it; a genuine scalar cannot
            # be indexed and still asserts.
            assert not subs or (OPTIONS.tolerate_external_uses and t.spec == ("*",)), f"{t} / {pname}, {t.spec}, {dref}"
        elif subs:
            t.shape = tuple(s.tofortran() for s in subs.children if ":" in s.tofortran())
        return t

    if isinstance(dref, f03.Part_Ref):
        return _subscripted_type(cur_type, dref)
    for comp in rest:
        assert isinstance(comp, (f03.Name, f03.Part_Ref))
        if OPTIONS.tolerate_external_uses and cur_type.spec == ("*",):
            # Cannot trace a component of a match-anything type; stay match-anything.
            return MATCH_ALL
        part_name = comp.children[0] if isinstance(comp, f03.Part_Ref) else comp
        comp_spec = find_real_ident_spec(part_name.string, cur_type.spec, alias_map)
        assert comp_spec in alias_map, f"cannot find {comp_spec} / {dref} in {scope_spec}"
        comp_type = find_type_of_entity(alias_map[comp_spec], alias_map)
        if comp_type is None:
            # A component whose declaration carries no resolvable type (an
            # externalized / opaque member reached under tolerance): stay
            # match-anything, consistent with the spec==('*',) branch above.
            assert OPTIONS.tolerate_external_uses, f"{comp_spec} / {dref} in {scope_spec}"
            return MATCH_ALL
        cur_type = comp_type
        if isinstance(comp, f03.Part_Ref):
            cur_type = _subscripted_type(cur_type, comp)
        assert cur_type
    return cur_type


def procedure_specs(ast: f03.Program) -> dict[types.SPEC, types.SPEC]:
    """
    Creates a map from a type-bound procedure's spec to the spec of the subroutine/function
    that implements it.

    :param ast: The root of the fparser AST.
    :return: A dictionary mapping binding specs to implementation specs.
    """
    proc_map: dict[types.SPEC, types.SPEC] = {}
    for pb in walk(ast, f03.Specific_Binding):
        _, _, _, bname, pname = pb.children
        proc_name = bname.string
        subp_name = pname.string if pname else bname.string

        typedef = pb.parent.parent
        typedef_stmt = ast_utils.singular(ast_utils.children_of_type(typedef, f03.Derived_Type_Stmt))
        typedef_name = ast_utils.singular(ast_utils.children_of_type(typedef_stmt, f03.Type_Name)).string

        mod = typedef.parent.parent
        mod_stmt = ast_utils.singular(ast_utils.children_of_type(mod, (f03.Module_Stmt, f03.Program_Stmt)))
        _, mod_name = mod_stmt.children

        proc_spec = (mod_name.string, typedef_name, proc_name)
        subp_spec = (mod_name.string, subp_name)
        proc_map[proc_spec] = subp_spec
    return proc_map


def generic_specs(ast: f03.Program) -> dict[types.SPEC, tuple[types.SPEC, ...]]:
    """
    Creates a map from a generic type-bound procedure to the list of specific procedures it resolves to.

    :param ast: The root of the fparser AST.
    :return: A dictionary mapping generic binding specs to a tuple of specific procedure specs.
    """
    genc_map: dict[types.SPEC, tuple[types.SPEC, ...]] = {}
    for gb in walk(ast, f03.Generic_Binding):
        _, bname, plist = gb.children
        plist = plist.children if plist else []
        scope_spec = find_scope_spec(gb)
        genc_spec = (*scope_spec, bname.string)
        proc_specs = [(*scope_spec, pname.string) for pname in plist]
        genc_map[genc_spec] = tuple(proc_specs)
    return genc_map


def interface_specs(ast: f03.Program, alias_map: types.SPEC_TABLE) -> dict[types.SPEC, tuple[types.SPEC, ...]]:
    """
    Creates a map from an interface spec to the list of procedures it exposes.
    Handles both named interfaces and anonymous interfaces for individual procedures.

    :param ast: The root of the fparser AST.
    :param alias_map: The alias map for resolving procedure names.
    :return: A dictionary mapping interface specs to a tuple of procedure specs.
    """
    iface_map: dict[types.SPEC, tuple[types.SPEC, ...]] = {}
    for ifs in walk(ast, f03.Interface_Stmt):
        name = utils.find_name_of_stmt(ifs)
        if not name:
            continue
        ib = ifs.parent
        scope_spec = find_scope_spec(ib)
        ifspec = ident_spec(ifs)
        fns: list[str] = []
        for fn in walk(ib, (f03.Function_Stmt, f03.Subroutine_Stmt, f03.Procedure_Stmt)):
            if isinstance(fn, (f03.Function_Stmt, f03.Subroutine_Stmt)):
                stmt_name = utils.find_name_of_stmt(fn)
                assert stmt_name is not None, f"unnamed procedure statement in interface block: {fn}"
                fns.append(stmt_name)
            elif isinstance(fn, f03.Procedure_Stmt):
                fns.extend(nm.string for nm in walk(fn, f03.Name))
        # A generic interface in a large tolerate-externals closure can name a
        # specific procedure that lives in an externalized/stubbed module
        # (ICON's `init => init_zero_1d_dp` from a not-on-path `mo_fortran_tools`).
        # Such a member resolves to None and is simply dropped -- it is not in
        # the parsed AST, so the pruner has nothing to keep for it.
        fn_specs = tuple(
            s
            for s in (
                find_real_ident_spec_tolerant(f, scope_spec, alias_map, (f03.Function_Stmt, f03.Subroutine_Stmt))
                for f in fns
            )
            if s is not None
        )
        assert ifspec not in fn_specs
        iface_map[ifspec] = fn_specs

    for ifs in walk(ast, f03.Interface_Stmt):
        if utils.find_name_of_stmt(ifs):
            continue
        ib = ifs.parent
        scope_spec = find_scope_spec(ib)
        assert not walk(ib, f03.Procedure_Stmt)
        for fn in walk(ib, (f03.Function_Stmt, f03.Subroutine_Stmt)):
            fn_name = utils.find_name_of_stmt(fn)
            assert fn_name is not None, f"unnamed procedure statement in interface block: {fn}"
            ifspec = ident_spec(fn)
            fn_impl_spec = search_real_local_alias_spec_from_spec((*scope_spec, fn_name), alias_map)
            iface_map[ifspec] = (fn_impl_spec,) if fn_impl_spec else tuple()
    return iface_map


def compute_argument_signature(
    args: Base | None, scope_spec: types.SPEC, alias_map: types.SPEC_TABLE
) -> tuple[types.TYPE_SPEC, ...]:
    if not args:
        return tuple()

    args_sig = []
    for c in args.children:

        def _deduct_type(x: Base) -> types.TYPE_SPEC:
            if isinstance(x, (f03.Real_Literal_Constant, f03.Signed_Real_Literal_Constant)):
                return types.TYPE_SPEC("REAL")
            if isinstance(x, (f03.Int_Literal_Constant, f03.Signed_Int_Literal_Constant)):
                val = _eval_int_literal(x, alias_map)
                return types.TYPE_SPEC(f"INTEGER{types.count_bytes(type(val))}")
            if isinstance(x, f03.Char_Literal_Constant):
                return types.TYPE_SPEC("CHARACTER", "DIMENSION(:)")
            if isinstance(x, f03.Logical_Literal_Constant):
                return types.TYPE_SPEC("LOGICAL")
            if isinstance(x, f03.Name):
                x_spec = find_real_ident_spec_tolerant(x.string, scope_spec, alias_map)
                if x_spec is None:
                    # An unresolved external symbol used as a call argument --
                    # e.g. an MPI constant (``mpi_max`` / ``mpi_sum``) inside a
                    # stubbed/unreachable wrapper.  Treat its type as
                    # match-anything so signature computation proceeds.
                    return MATCH_ALL
                t = find_type_of_entity(alias_map[x_spec], alias_map)
                if t is None:
                    # The name resolves to a non-data entity (e.g. a type-bound
                    # procedure such as ``group_id`` used as an actual argument):
                    # it has no value type, so treat it as match-anything.
                    assert OPTIONS.tolerate_external_uses, f"{x} has no value type"
                    return MATCH_ALL
                return t
            if isinstance(x, f03.Data_Ref):
                return find_type_dataref(x, scope_spec, alias_map)
            if isinstance(x, f03.Part_Ref):
                part_name, subsc = x.children
                orig_type = find_type_dataref(part_name, scope_spec, alias_map)
                if not orig_type.shape:
                    # A match-anything type has unknown rank, so tolerate subscripts.
                    assert not subsc or (OPTIONS.tolerate_external_uses and orig_type.spec == ("*",))
                    return orig_type
                if not subsc:
                    return orig_type
                subsc_tuple = tuple(s.tofortran() for s in subsc.children if ":" in s.tofortran())
                orig_type.shape = subsc_tuple
                return orig_type
            if isinstance(x, f03.Actual_Arg_Spec):
                kw, val = x.children
                t = _deduct_type(val)
                if isinstance(kw, f03.Name):
                    t = t.copy()  # never mutate a shared sentinel (e.g. MATCH_ALL)
                    t.keyword = kw.string
                return t
            if isinstance(x, f03.Intrinsic_Function_Reference):
                fname, _args = x.children
                _args = _args.children if _args else tuple()
                if fname.string in {"TRIM"}:
                    return types.TYPE_SPEC("CHARACTER", "DIMENSION(:)")
                if fname.string in {"SIZE"}:
                    return types.TYPE_SPEC("INTEGER")
                kind = types.DEFAULT_KIND
                kind_arg = _args[1:2]  # the KIND of INT(x, KIND) / REAL(x, KIND)
                if kind_arg:
                    kind_val = const_eval_basic_type(kind_arg[0], alias_map)
                    if kind_val is not None:
                        kind = int(kind_val)
                if fname.string in {"REAL"}:
                    return types.TYPE_SPEC(f"REAL{kind}")
                if fname.string in {"INT"}:
                    return types.TYPE_SPEC(f"INTEGER{kind}")
                return MATCH_ALL
            if isinstance(x, (f03.Level_2_Unary_Expr, f03.And_Operand)):
                op, dref = x.children
                if op in {"+", "-", ".NOT."}:
                    return _deduct_type(dref)
                return MATCH_ALL
            if isinstance(x, f03.Parenthesis):
                _, exp, _ = x.children
                return _deduct_type(exp)
            if isinstance(x, (f03.Level_2_Expr, f03.Level_3_Expr)):
                lval, op, rval = x.children
                if op == "+":
                    tl, tr = _deduct_type(lval), _deduct_type(rval)
                    return tr if len(tl.shape) < len(tr.shape) else tl
                if op == "//":
                    return types.TYPE_SPEC("CHARACTER", "DIMENSION(:)")
                return MATCH_ALL
            if isinstance(x, f03.Array_Constructor):
                _, items, _ = x.children
                t = (_deduct_type(items.children[0]) if items.children else MATCH_ALL).copy()
                t.shape += (":",)
                return t
            return MATCH_ALL

        c_type = _deduct_type(c)
        assert c_type, f"got: {c} / {type(c)}"
        args_sig.append(c_type)
    return tuple(args_sig)


def compute_candidate_argument_signature(
    args: Iterable[f03.Name], cand_spec: types.SPEC, alias_map: types.SPEC_TABLE
) -> tuple[types.TYPE_SPEC, ...]:
    cand_args_sig: list[types.TYPE_SPEC] = []
    for ca in args:
        ca_decl = alias_map[(*cand_spec, ca.string)]
        ca_type = find_type_of_entity(ca_decl, alias_map)
        assert ca_type, f"got: {ca} / {type(ca)}"
        ca_type.keyword = ca.string
        cand_args_sig.append(ca_type)
    return tuple(cand_args_sig)


def _find_real_ident_spec(node: f03.Name, alias_map: types.SPEC_TABLE) -> types.SPEC:
    loc = search_real_local_alias_spec(node, alias_map)
    assert loc
    return ident_spec(alias_map[loc])


def lookup_dataref(
    dr: Union[f03.Data_Ref, f03.Data_Pointer_Object], alias_map: types.SPEC_TABLE
) -> tuple[f03.Name, tuple[Base, ...]]:
    scope_spec = find_scope_spec(dr)
    root, _root_tspec, rest = dataref_root(dr, scope_spec, alias_map)
    while not isinstance(root, f03.Name):
        root, _root_tspec, nurest = dataref_root(root, scope_spec, alias_map)
        rest = nurest + rest
    return root, tuple(rest)


MATCH_ALL = types.TYPE_SPEC(("*",), "")  # TODO: Hacky; `does_type_signature_match()` will match anything with this.


class NumType(NamedTuple):
    """An intrinsic numeric type family and its kind (``REAL``, 8)."""

    family: str
    kind: int


def _does_part_matches(g: types.TYPE_SPEC, c: types.TYPE_SPEC) -> bool:
    if c.spec == ("*",) or (OPTIONS.tolerate_external_uses and g.spec == ("*",)):
        # A match-anything candidate parameter matches any argument; under
        # tolerance an unresolved external argument matches any parameter.  Use
        # a value check on the spec (TYPE_SPEC has no value ``__eq__``, so an
        # identity check against the MATCH_ALL singleton would miss copies).
        return True
    if len(g.shape) != len(c.shape):
        # Both's ranks must match
        return False

    def _real_num_type(t: str) -> NumType:
        if t == "DOUBLE PRECISION":
            return NumType("REAL", 8)
        if t == "REAL":
            return NumType("REAL", 4)
        if t.startswith("REAL"):
            w = int(t.removeprefix("REAL"))
            return NumType("REAL", w)
        if t == "INTEGER":
            return NumType("INTEGER", 4)
        if t.startswith("INTEGER"):
            w = int(t.removeprefix("INTEGER"))
            return NumType("INTEGER", w)
        if t == "COMPLEX":
            return NumType("COMPLEX", 4)
        if t.startswith("COMPLEX"):
            # Suffix is the component kind (COMPLEX8 -> 2xFP64), mirroring REAL.
            w = int(t.removeprefix("COMPLEX"))
            return NumType("COMPLEX", w)
        return NumType(t, 1)

    def _subsumes(b: types.SPEC, s: types.SPEC) -> bool:
        """If `b` subsumes `s` -- for generic resolution this is type-kind-rank
        equality (Fortran requires an EXACT kind match to select a specific from a
        generic interface).  ``DOUBLE PRECISION`` and ``REAL(8)`` are the same kind,
        so the spelling is normalised before comparing widths; the widths must be
        EQUAL, not merely ``>=`` -- otherwise a ``REAL(8)`` dummy would also match a
        ``REAL(4)`` actual and, with first-match resolution over a generic's
        specifics, an sp argument would wrongly bind the dp specific."""
        if b == s:
            return True
        if len(b) != 1 or len(s) != 1:
            # TODO: We don't know how to evaluate this?
            return False
        b_kind, bw = _real_num_type(b[0])
        s_kind, sw = _real_num_type(s[0])
        return b_kind == s_kind and bw == sw

    return _subsumes(c.spec, g.spec)


def does_type_signature_match(got_sig: tuple[types.TYPE_SPEC, ...], cand_sig: tuple[types.TYPE_SPEC, ...]) -> bool:
    # Assumptions (Fortran rules):
    # 1. `got_sig` will not have any positional argument after keyworded arguments start.
    # 2. `got_sig` may have keyworded arguments that are actually required arguments, and in different orders.
    # 3. `got_sig` will not have any repeated keywords.

    got_pos = tuple(x for x in got_sig if not x.keyword)
    got_kwd: dict[str | None, types.TYPE_SPEC] = {x.keyword: x for x in got_sig if x.keyword}
    if len(got_sig) > len(cand_sig):
        # Cannot have more arguments than needed.
        return False

    cand_pos = cand_sig[: len(got_pos)]
    cand_kwd: dict[str | None, types.TYPE_SPEC] = {x.keyword: x for x in cand_sig[len(got_pos) :]}
    # Positional arguments are must all match in order.
    for c, g in zip(cand_pos, got_pos, strict=False):
        if not _does_part_matches(g, c):
            return False
    # Now, we just need to check if `cand_kwd` matches `got_kwd`.

    # All the provided keywords must show up and match in the candidate list.
    for k, g in got_kwd.items():
        if k not in cand_kwd or not _does_part_matches(g, cand_kwd[k]):
            return False
    # All the required candidates must have been provided as keywords.
    for k, cand in cand_kwd.items():
        if cand.optional:
            continue
        if k not in got_kwd or not _does_part_matches(got_kwd[k], cand):
            return False
    return True


def _const_eval_int(expr: Base, alias_map: types.SPEC_TABLE) -> int | None:
    if isinstance(expr, f03.Name):
        scope_spec = find_scope_spec(expr)
        spec = find_real_ident_spec(expr.string, scope_spec, alias_map)
        decl = alias_map[spec]
        assert isinstance(decl, f03.Entity_Decl)
        # TODO: Verify that it is a constant expression.
        init = ast_utils.atmost_one(ast_utils.children_of_type(decl, f03.Initialization))
        # TODO: Add ref.
        if init is None:
            return None
        _, iexpr = init.children
        return _const_eval_int(iexpr, alias_map)
    if isinstance(expr, f03.Intrinsic_Function_Reference):
        intr, args = expr.children
        if args:
            args = args.children
        if intr.string == "SELECTED_REAL_KIND":
            p, r = args
            p, r = _const_eval_int(p, alias_map), _const_eval_int(r, alias_map)
            assert p is not None and r is not None
            return _eval_selected_real_kind(p, r)
        if intr.string == "SELECTED_INT_KIND":
            assert len(args) == 1
            (p,) = args
            p = _const_eval_int(p, alias_map)
            assert p is not None
            return _eval_selected_int_kind(p)
    elif isinstance(expr, f03.Int_Literal_Constant):
        return int(expr.tofortran())

    # TODO: Add other evaluations.
    return None


class RootComponent(NamedTuple):
    """A whole component of a local structure, named by the access path that reaches it.

    ``quux % baz % scalar`` is ``RootComponent(quux_spec, ('baz', 'scalar'))``.

    ``path`` holds component *names*, not the specs they resolve to. Two
    components of the same declared type -- ``type(bar) :: baz, qux`` -- have
    distinct paths (``('baz', 'scalar')`` vs ``('qux', 'scalar')``) but a single
    shared member spec, so keying on the spec would make them one variable and
    fold a write to one into a read of the other. The name path is also what
    makes a prefix test possible: writing ``quux % baz`` covers every path
    starting with ``'baz'``.
    """

    root: types.SPEC
    path: tuple[str, ...]


class _AnyStep:
    """A subscript that is not a constant, so it may name any element.

    Only an LHS write produces one: ``arr(i) = 0`` and ``arr(2:3) = 0`` may
    overwrite any tracked ``arr(...)`` element. It matches every other step in
    the same position, so it also covers everything below it."""

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _AnyStep)

    def __hash__(self) -> int:
        return hash(_AnyStep)


#: The single wildcard subscript step.
_ANY_STEP = _AnyStep()

#: One step of an :class:`IndexedKey`'s path: a component name (``'baz'``), or
#: the subscripts of an array element (``(2, 3)``), or a non-constant subscript.
PathStep = Union[str, tuple[int, ...], _AnyStep]


@dataclass(frozen=True)
class IndexedKey:
    """An element of a local array, or of an array component of a local struct.

    ``arr(2)`` is ``IndexedKey(arr_spec, ('arr', (2,)))`` and
    ``quux % baz(2) % iarr(4)`` is ``IndexedKey(quux_spec, ('baz', (2,), 'iarr', (4,)))``.
    A bare ``Part_Ref`` repeats its own name in the path, a ``Data_Ref`` starts
    at its first component; only the former ever meets a whole-root write,
    which the invalidation in ``_integrate_subresults`` handles by root rather
    than by path.

    ``path`` is kept flat rather than nested per component, so that one key's
    path being a prefix of another's means exactly "writes to the first reach
    the second": writing ``quux % baz(2)`` invalidates ``quux % baz(2) % iarr(4)``.

    ``root`` plays the role it does in :class:`RootComponent`, so a write to the
    whole root invalidates every element key rooted in it.

    This is a dataclass rather than a ``NamedTuple`` on purpose: a tuple would
    compare equal to a :class:`RootComponent` (and to any other 2-tuple) with
    matching fields, but the two keys mean different things.

    A tracked key always has constant subscripts; only the write-side keys built
    for invalidation carry :data:`_ANY_STEP`."""

    root: types.SPEC
    path: tuple[PathStep, ...]


#: Key of a tracked local constant: a variable's spec, a :class:`RootComponent`
#: for ``root % comp``, or an :class:`IndexedKey` for an element or subscripted
#: component.
ConstKey = Union[types.SPEC, RootComponent, IndexedKey]


def _is_subscript_step(step: PathStep) -> bool:
    """Whether ``step`` is a subscript (constant or wildcard) rather than a name."""
    return not isinstance(step, str)


def _step_covers(written: PathStep, tracked: PathStep) -> bool:
    """Whether a written step may reach a tracked step in the same position."""
    return isinstance(written, _AnyStep) or isinstance(tracked, _AnyStep) or written == tracked


def _written_step_covers(written: ConstKey, tracked: ConstKey) -> bool:
    """Whether the write ``written`` may reach what ``tracked`` holds.

    Both key kinds carry a rooted path, and writing a path replaces everything
    below it, so the write covers the tracked key exactly when its path is a
    prefix of the tracked path -- ``quux % baz`` covers ``quux % baz % scalar``
    and ``quux % baz % iarr(2)``, but ``quux % qux`` covers neither. A
    subscript step covers only the same element, except for :data:`_ANY_STEP`,
    which stands for a section or a non-constant subscript and may name any."""
    if not isinstance(written, (RootComponent, IndexedKey)) or not isinstance(tracked, (RootComponent, IndexedKey)):
        return False
    if written.root != tracked.root or len(written.path) > len(tracked.path):
        return False
    return all(_step_covers(ws, ts) for ws, ts in zip(written.path, tracked.path, strict=False))


def _write_path(
    dref: Union[f03.Part_Ref, f03.Data_Ref], scope_spec: types.SPEC, alias_map: types.SPEC_TABLE
) -> tuple[types.SPEC, tuple[PathStep, ...]] | None:
    """The rooted path the LHS ``dref`` names, as a write key, with a wildcard
    subscript for every array component it does not subscript.

    The wildcard is what makes a broadcast reachable: ``quux % bazs % scalar``
    writes the ``scalar`` of every element of ``bazs``, so it must cover the
    element key ``quux % bazs(2) % scalar`` -- and, being a whole-array write,
    ``quux % bazs(2) % iarr = 0`` must cover ``quux % bazs(2) % iarr(4)``.
    ``None`` when the root is not a local or a component type cannot be
    resolved -- the caller then invalidates nothing, as before."""
    try:
        if isinstance(dref, f03.Part_Ref):
            # ``arr(2)``: the root is a bare name carrying its own subscripts.
            root, subs = dref.children
            loc = search_real_local_alias_spec(root, alias_map) if isinstance(root, f03.Name) else None
            if not loc:
                return None
            root_spec = ident_spec(alias_map[loc])
            cur_type = find_type_of_entity(alias_map[root_spec], alias_map)
            if cur_type is None:
                return None
            # ``a(2)`` names element 2 of the root array itself; the root's own
            # name is the first path step, as in ``IndexedKey``.
            path: list[PathStep] = [root.string.lower()]
            subscripts = list(subs.children) if subs is not None else []
            path.extend(
                _ANY_STEP
                if isinstance(sub, f03.Subscript_Triplet)
                or (val := const_eval_basic_type(sub, alias_map)) is None
                or not types.is_numpy_int(val)
                else (int(val),)
                for sub in subscripts
            )
            path.extend([_ANY_STEP] * (len(cur_type.shape) - len(subscripts)))
            return root_spec, tuple(path)

        root, cur_type, comps = dataref_root(dref, scope_spec, alias_map)
        loc = search_real_local_alias_spec(root, alias_map)
        if not loc:
            return None
        root_spec = ident_spec(alias_map[loc])
        path = []
        for comp in comps:
            if isinstance(comp, f03.Part_Ref):
                name, subs = comp.children
                subscripts = list(subs.children) if subs is not None else []
            elif isinstance(comp, f03.Name):
                name, subscripts = comp, []
            else:
                return None
            if not isinstance(name, f03.Name) or cur_type.spec == MATCH_ALL.spec:
                return None
            comp_spec = find_real_ident_spec(name.string, cur_type.spec, alias_map)
            comp_type = find_type_of_entity(alias_map[comp_spec], alias_map)
            if comp_type is None:
                return None
            path.append(name.string.lower())
            for sub in subscripts:
                if isinstance(sub, f03.Subscript_Triplet):
                    path.append(_ANY_STEP)
                else:
                    val = const_eval_basic_type(sub, alias_map)
                    path.append(_ANY_STEP if val is None or not types.is_numpy_int(val) else (int(val),))
            # Any dimension this component leaves unsubscripted names arrays of
            # values, so the write reaches every element of them.
            path.extend([_ANY_STEP] * (len(comp_type.shape) - len(subscripts)))
            cur_type = comp_type
    except (AssertionError, KeyError):
        return None
    return root_spec, tuple(path)


class LocalConsts(NamedTuple):
    plus: dict[ConstKey, types.LITERAL_TYPES]
    minus: set[ConstKey]


#: Nodes that run a procedure.
_CALLS = (f03.Call_Stmt, f03.Function_Reference)


def has_attr(decl: f03.Entity_Decl, attr: str) -> bool:
    """Whether the declaration statement of ``decl`` lists the attribute ``attr``."""
    attrs = decl.parent.parent.children[1]
    return attrs is not None and attr in attrs.tofortran().upper()


def _shared_variables(expart: f03.Execution_Part, alias_map: types.SPEC_TABLE) -> frozenset[types.SPEC]:
    """Variables set in ``expart`` that a procedure called from it can write without getting them as
    arguments: module and host variables, ``TARGET``s, and those an internal procedure writes."""
    unit = expart.parent
    if not walk(unit, _CALLS):
        return frozenset()
    scope = search_scope_spec(expart)

    def _specs(nodes: Iterable[Base]) -> Iterator[types.SPEC]:
        for node in nodes:
            for name in walk(node, f03.Name)[:1]:
                loc = search_real_local_alias_spec(name, alias_map)
                if loc and isinstance(alias_map[loc], f03.Entity_Decl):
                    yield ident_spec(alias_map[loc])

    written = [a.children[0] for a in walk(expart, (f03.Assignment_Stmt, f03.Pointer_Assignment_Stmt))]
    # A pointer's subscripts are read at its use, so a write to one of them matters too.
    for bound in walk(expart, f03.Pointer_Assignment_Stmt):
        written.extend(walk(walk(bound.children[2], f03.Section_Subscript_List), f03.Name))
    shared = {spec for spec in _specs(written) if spec[:-1] != scope or has_attr(alias_map[spec], "TARGET")}
    for internal in walk(unit, f03.Internal_Subprogram_Part):
        inside = [a.children[0] for a in walk(internal, (f03.Assignment_Stmt, f03.Pointer_Assignment_Stmt))]
        for call in walk(internal, _CALLS):
            inside.extend(walk(call.children[1], f03.Name) if call.children[1] else [])
        shared.update(spec for spec in _specs(inside) if spec[:-1] == scope)
    return frozenset(shared)


def track_local_consts(
    node: Union[Base, list[Base]],
    alias_map: types.SPEC_TABLE,
    plus_init: dict[ConstKey, types.LITERAL_TYPES] | None = None,
    minus_init: set[ConstKey] | None = None,
    shared: frozenset[types.SPEC] = frozenset(),
) -> LocalConsts:
    recurse = functools.partial(track_local_consts, shared=shared)
    plus: dict[ConstKey, types.LITERAL_TYPES] = copy(plus_init) if plus_init else {}
    minus: set[ConstKey] = copy(minus_init) if minus_init else set()

    def _root_comp(dref: Union[f03.Data_Ref, f03.Data_Pointer_Object]) -> RootComponent | None:
        scope_spec = search_scope_spec(dref)
        assert scope_spec
        if walk(dref, f03.Part_Ref):
            # If we are dealing with any array subscript, we cannot get a "component spec", and should take the
            # pessimistic path.
            # TODO: Handle the `cfg % a(1:5) % b(1:5) % c` type cases better.
            return None
        root, _, rest = dataref_root(dref, scope_spec, alias_map)
        loc = search_real_local_alias_spec(root, alias_map)
        if not loc:
            # A data-ref rooted in a module global or an externalized/stubbed
            # scope (large tolerate-externals closure) has no local alias to
            # anchor a component spec -- take the pessimistic path, same as the
            # array-subscript case above. Every caller treats a None return as
            # "not a tracked local constant".
            return None
        # The component *names*, not the specs they resolve to: sibling components
        # of one declared type share a spec, so a spec-keyed component would make
        # them indistinguishable (see ``RootComponent``).
        names = []
        for c in rest:
            name = c.children[0] if isinstance(c, f03.Part_Ref) else c
            if not isinstance(name, f03.Name):
                return None
            names.append(name.string.lower())
        if not names:
            return None
        return RootComponent(ident_spec(alias_map[loc]), tuple(names))

    def _indexed_key(ref: Union[f03.Part_Ref, f03.Data_Ref]) -> IndexedKey | None:
        """Key for an element or subscripted component of the local ``ref`` names.

        ``None`` unless every subscript is a constant: an element chosen by a
        variable holds whatever that variable selects, so it has no single
        value. ``None`` too when no subscript appears at all -- a plain
        ``root % comp`` is a :class:`RootComponent`, which carries the component
        spec that this key trades for the element path."""
        key = _written_path(ref)
        if key is None or not any(_is_subscript_step(step) for step in key.path):
            return None
        if any(isinstance(step, _AnyStep) for step in key.path):
            return None
        return key

    def _written_path(ref: Union[f03.Part_Ref, f03.Data_Ref]) -> IndexedKey | None:
        """The rooted path an LHS reference writes, with a wildcard subscript for
        any that is a section or not a constant.

        Returns ``None`` only when the root is not a tracked local."""
        scope_spec = search_scope_spec(ref)
        if not scope_spec:
            return None

        path: list[PathStep] = []

        def _part_step(pr: f03.Part_Ref) -> bool:
            """Append ``name(subscripts)`` to ``path``: its name, then one step
            per subscript dimension.

            One step per dimension -- ``('marr', (3,), (4,))`` for
            ``marr(3, 4)`` -- not one tuple holding them all: this path is
            matched step-wise against the one ``_write_path`` builds for a
            broadcast, which fans the dimensions out the same way. Keeping the
            two in one form is what lets a whole-array write cover the element
            keys below it in any rank."""
            name, subs = pr.children
            if not isinstance(name, f03.Name) or subs is None:
                return False
            path.append(name.string.lower())
            for s in subs.children:
                if isinstance(s, f03.Subscript_Triplet):
                    path.append(_ANY_STEP)  # A section: may reach any element.
                    continue
                sv = const_eval_basic_type(s, alias_map)
                path.append(_ANY_STEP if sv is None or not types.is_numpy_int(sv) else (int(sv),))
            return True

        if isinstance(ref, f03.Part_Ref):
            # ``arr(2)``: the root is a bare name carrying its own subscripts.
            root, rest = ref.children[0], [ref]
        else:
            root, _, rest = dataref_root(ref, scope_spec, alias_map)
        if not isinstance(root, f03.Name):
            return None
        loc = search_real_local_alias_spec(root, alias_map)
        if not loc:
            return None
        for comp in rest:
            if isinstance(comp, f03.Part_Ref):
                if not _part_step(comp):
                    return None
            elif isinstance(comp, f03.Name):
                path.append(comp.string.lower())
            else:
                return None
        return IndexedKey(ident_spec(alias_map[loc]), tuple(path)) if path else None

    def _subscript_locals(value: Union[Base, types.LITERAL_TYPES]) -> set[types.SPEC]:
        if not isinstance(value, Base):
            return set()
        locs = [
            search_real_local_alias_spec(n, alias_map) for n in walk(walk(value, f03.Section_Subscript_List), f03.Name)
        ]
        return {ident_spec(alias_map[loc]) for loc in locs if loc}

    def _written_statuses(stmt: Base) -> set[ConstKey]:
        """Variables that ``stmt`` writes through ``STAT=`` or ``IOSTAT=``. The other specifiers that write
        (``ERRMSG=``, ``IOMSG=``, an internal file) are CHARACTER, which is never tracked."""
        written: set[ConstKey] = set()
        for spec in walk(stmt, (f03.Alloc_Opt, f03.Dealloc_Opt, f03.Io_Control_Spec, f03.Close_Spec)):
            keyword, target = spec.children
            if str(keyword).upper() in {"STAT", "IOSTAT"}:
                loc = search_real_local_alias_spec(walk(target, f03.Name)[0], alias_map)
                if loc:
                    written.add(ident_spec(alias_map[loc]))
        return written

    def _integrate_subresults(tp: dict[ConstKey, types.LITERAL_TYPES], tm: set[ConstKey]) -> None:
        assert not (tm & tp.keys())

        def _covers(written: ConstKey, tracked: ConstKey) -> bool:
            """Whether writing ``written`` may change the constant held under ``tracked``.

            A write to a whole root covers every component and element rooted
            there. A write to one element or component also covers the keys
            below it -- writing ``quux % baz(2)`` replaces the whole component,
            and with it ``quux % baz(2) % iarr(4)``."""
            if isinstance(tracked, (RootComponent, IndexedKey)) and tracked.root in tm:
                return True
            return _written_step_covers(written, tracked)

        covered = {k for k in plus if any(_covers(w, k) for w in tm)}
        # A pointer bound its subscripts at ``=>``, so a write to one ends the pointer's alias
        rebound = {k for k, v in plus.items() if (tm | tp.keys()) & _subscript_locals(v)}
        for k in tm | covered | rebound:
            if k in plus:
                del plus[k]
            minus.add(k)
        for k, v in tp.items():
            if k in minus:
                minus.remove(k)
            plus[k] = v

    def _subst_and_renorm(target: Base, value: Base) -> None:
        """Replace ``target`` with a copy of ``value`` and renormalize the
        enclosing data/part-ref by reparsing its text.

        When the substitution yields a form fparser cannot represent -- e.g. an
        array-section value indexed by the use site (a pointer ``p =>
        a(:,:,k)`` used as ``p(i,j)`` substitutes to ``a(:,:,k)(i,j)``, which
        is not valid Fortran) -- revert and leave the reference symbolic. The
        locally-constant-variable substitution is a best-effort optimization,
        so skipping a non-representable case only forfeits a folding
        opportunity; it never changes semantics."""
        par = target.parent
        injected = utils.copy_fparser_node(value)
        saved = utils.copy_fparser_node(target)
        utils.replace_node(target, injected)
        if isinstance(par, (f03.Data_Ref, f03.Part_Ref)):
            try:
                normalized = f03.Data_Ref(par.tofortran())
            except NoMatchError:
                utils.replace_node(injected, saved)
                return
            utils.replace_node(par, normalized)

    def _inject_knowns(x: Base, value: bool = True, pointer: bool = True) -> None:
        if isinstance(
            x,
            (
                *types.LITERAL_CLASSES,
                f03.Char_Literal_Constant,
                f03.Write_Stmt,
                f03.Close_Stmt,
                f03.Goto_Stmt,
                f03.Cycle_Stmt,
            ),
        ):
            pass
        elif isinstance(x, f03.Assignment_Stmt):
            lv, _op, rv = x.children
            _inject_knowns(lv, value=False, pointer=True)
            _inject_knowns(rv)
        elif isinstance(x, f03.Name):
            loc = search_real_local_alias_spec(x, alias_map)
            if not loc:
                return
            spec = ident_spec(alias_map[loc])
            if spec not in plus:
                return
            assert spec not in minus
            xdecl = alias_map[loc]
            xtyp = find_type_of_entity(xdecl, alias_map) if isinstance(xdecl, f03.Entity_Decl) else None
            if (pointer and xtyp and xtyp.pointer) or value:
                _subst_and_renorm(x, plus[spec])
        elif isinstance(x, f03.Data_Ref):
            idx_key = _indexed_key(x)
            if idx_key is not None and idx_key in plus:
                assert idx_key not in minus
                scope_spec = find_scope_spec(x)
                xtyp = find_type_dataref(x, scope_spec, alias_map)
                if (pointer and xtyp.pointer) or value:
                    _subst_and_renorm(x, plus[idx_key])
                return
            comp_key = _root_comp(x)
            if comp_key is None or comp_key not in plus:
                for pr in x.children[1:]:
                    if isinstance(pr, f03.Part_Ref):
                        _, subsc = pr.children
                        if subsc:
                            subsc = subsc.children
                        for sc in subsc:
                            _inject_knowns(sc, value, pointer)
                return
            assert comp_key not in minus
            scope_spec = find_scope_spec(x)
            xtyp = find_type_dataref(x, scope_spec, alias_map)
            if (pointer and xtyp.pointer) or value:
                _subst_and_renorm(x, plus[comp_key])
        elif isinstance(x, f03.Part_Ref):
            idx_key = _indexed_key(x)
            if idx_key is not None and idx_key in plus:
                assert idx_key not in minus
                if value:
                    _subst_and_renorm(x, plus[idx_key])
                return
            par, subsc = x.children
            _inject_knowns(par, value=False, pointer=True)
            assert isinstance(subsc, f03.Section_Subscript_List)
            for c in subsc.children:
                _inject_knowns(c)
        elif isinstance(x, f03.Subscript_Triplet):
            for c in x.children:
                if c:
                    _inject_knowns(c)
        elif isinstance(x, f03.Parenthesis):
            _, y, _ = x.children
            _inject_knowns(y)
        elif isinstance(x, UnaryOpBase):
            _op, val = x.children
            _inject_knowns(val)
        elif isinstance(x, BinaryOpBase):
            assert not isinstance(x, f03.Assignment_Stmt)
            lv, _op, rv = x.children
            _inject_knowns(lv)
            _inject_knowns(rv)
        elif isinstance(x, (f03.Function_Reference, f03.Call_Stmt, f03.Intrinsic_Function_Reference)):
            _, args = x.children
            args = args.children if args else tuple()
            for a in args:
                # TODO: For now, we assume that all arguments are writable.
                if not isinstance(a, f03.Name):
                    _inject_knowns(a)
        elif isinstance(x, f03.Actual_Arg_Spec):
            _, val = x.children
            _inject_knowns(val)
        else:
            raise NotImplementedError(f"cannot handle {x} | {type(x)}")

    if isinstance(node, list):
        for c in node:
            tp, tm = recurse(c, alias_map, plus, minus)
            _integrate_subresults(tp, tm)
    elif isinstance(node, f03.Execution_Part):
        shared = _shared_variables(node, alias_map)
        recurse = functools.partial(track_local_consts, shared=shared)
        for op in node.children:
            # TODO: We wouldn't need the exception handling once we implement for all node types.
            try:
                tp, tm = recurse(op, alias_map, plus, minus)
                _integrate_subresults(tp, tm)
            except NotImplementedError:
                plus, minus = {}, set()
    elif isinstance(node, f03.Assignment_Stmt):
        lv, op, rv = node.children
        _inject_knowns(lv, value=False, pointer=True)
        _inject_knowns(rv)
        lv, op, rv = node.children
        lspec: ConstKey | None = None
        ltyp: types.TYPE_SPEC | None = None
        if isinstance(lv, f03.Name):
            # An LHS name that does not resolve to a local declaration (a module
            # global, or a name from an externalized/stubbed scope in a large
            # closure) is simply not a tracked local constant -- leave
            # lspec/ltyp None so the `if lspec and ltyp` guard below skips it.
            loc = search_real_local_alias_spec(lv, alias_map)
            if loc:
                lspec = ident_spec(alias_map[loc])
                if isinstance(alias_map[lspec], f03.Entity_Decl):
                    ltyp = find_type_of_entity(alias_map[lspec], alias_map)
        elif isinstance(lv, f03.Part_Ref):
            # ``arr(2) = 7``: the element's type is the array's type, so a scalar
            # element is tracked like a scalar variable.
            lspec = _indexed_key(lv)
            if lspec is not None:
                name, _ = lv.children
                loc = search_real_local_alias_spec(name, alias_map)
                assert loc
                ltyp = find_type_of_entity(alias_map[loc], alias_map)
        elif isinstance(lv, f03.Data_Ref):
            lspec = _indexed_key(lv) or _root_comp(lv)
            scope_spec = find_scope_spec(lv)
            ltyp = find_type_dataref(lv, scope_spec, alias_map)
        if lspec and ltyp:
            rval = const_eval_basic_type(rv, alias_map)
            value = None
            if rval is not None:
                # Assignment converts to the type of the variable: ``x = 7`` stores a real in a real ``x``.
                spec = ("LOGICAL",) if ltyp.spec[0].startswith("LOGICAL") else ltyp.spec
                if spec[0].startswith("INTEGER") and types.is_numpy_real(rval):
                    rval = np.int64(int(rval))  # The conversion truncates toward zero.
                try:
                    value = types.numpy_type_to_literal(optimizations.val_2_np_lit(rval, spec))
                except (NotImplementedError, ValueError):
                    value = None
            # A tracked key must name one scalar: ``quux % baz % scalar`` does
            # and so does ``quux % baz(2) % iarr(4)``, but ``quux % bazs % scalar``
            # broadcasts over every element of ``bazs`` and ``quux % baz % iarr``
            # names a whole array. Those write several values, so they are
            # recorded as a write (with a wildcard for each unsubscripted array
            # dimension, which reaches element keys) and never folded.
            write = (
                _write_path(lv, find_scope_spec(lv), alias_map)
                if isinstance(lv, (f03.Part_Ref, f03.Data_Ref))
                else None
            )
            names_one_value = not ltyp.shape if write is None else not any(isinstance(st, _AnyStep) for st in write[1])
            if value is not None and names_one_value:
                _integrate_subresults({lspec: value}, set())
            else:
                # The wildcard path is the write key that reaches the elements
                # a broadcast overwrites; ``lspec`` alone would stop at the
                # component names.
                write_key = IndexedKey(write[0], write[1]) if write is not None else None
                _integrate_subresults({}, {write_key or lspec})
        elif isinstance(lv, (f03.Part_Ref, f03.Data_Ref)):
            # Not a trackable element (a section, a variable subscript, a
            # non-local root) -- it still overwrites whatever it may touch, so
            # drop the constants under the rooted path it names.
            written = _written_path(lv)
            if written is not None:
                _integrate_subresults({}, {written})
        tp, tm = recurse(rv, alias_map)
        _integrate_subresults(tp, tm)
    elif isinstance(node, f03.Pointer_Assignment_Stmt):
        lv, _, rv = node.children
        _inject_knowns(rv, value=False, pointer=True)
        lv, _, rv = node.children
        lspec = None
        ltyp = None
        if isinstance(lv, f03.Name):
            # Same as the assignment case above: an unresolvable LHS pointer name
            # is not a tracked local -- leave lspec/ltyp None and skip below.
            loc = search_real_local_alias_spec(lv, alias_map)
            if loc:
                lspec = ident_spec(alias_map[loc])
                if isinstance(alias_map[lspec], f03.Entity_Decl):
                    ltyp = find_type_of_entity(alias_map[lspec], alias_map)
        elif isinstance(lv, (f03.Data_Ref, f03.Data_Pointer_Object)):
            lspec = _root_comp(lv)
            scope_spec = find_scope_spec(lv)
            ltyp = find_type_dataref(lv, scope_spec, alias_map)
        if lspec and ltyp and ltyp.pointer:
            plus[lspec] = rv
            if lspec in minus:
                minus.remove(lspec)
        tp, tm = recurse(rv, alias_map)
        _integrate_subresults(tp, tm)
    elif isinstance(node, f03.If_Stmt):
        cond, body = node.children
        _inject_knowns(cond)
        _inject_knowns(body)
        cond, body = node.children
        tp, tm = recurse(cond, alias_map)
        _integrate_subresults(tp, tm)
        tp, tm = recurse(body, alias_map)
        _integrate_subresults({}, tm | tp.keys())
    elif isinstance(node, f03.If_Construct):
        for c in ast_utils.children_of_type(node, (f03.If_Then_Stmt, f03.Else_If_Stmt)):
            if isinstance(c, f03.If_Then_Stmt):
                (cond,) = c.children
            else:  # Else_If_Stmt
                cond, _ = c.children
            _inject_knowns(cond)
        assert isinstance(node.children[-1], f03.End_If_Stmt)
        # Split the construct into blocks.
        blocks: list[list[Base]] = []
        for c in node.children[:-1]:
            if isinstance(c, (f03.If_Then_Stmt, f03.Else_If_Stmt, f03.Else_Stmt)):
                # Start a new block.
                blocks.append([])
            else:
                # Add to the running block.
                blocks[-1].append(c)
        if not ast_utils.atmost_one(ast_utils.children_of_type(node, f03.Else_Stmt)):
            # If we don't have an else branch, then assume an empty block, as it negates any knowns from other branches.
            blocks.append([])
        # We add to `tp_net` only if it was fixed to the same value after every block.
        # Otherwise, we add it to `tm_net`.
        tp_net: dict[ConstKey, types.LITERAL_TYPES] | None = None
        tm_net: set[ConstKey] = set()
        for b in blocks:
            tp, tm = recurse(b, alias_map, plus, minus)
            if tp_net is None:
                tp_net = tp
            else:
                # The retained subset of known local consts.
                tp_net_nu = {k: tp_net[k] for k in tp_net.keys() & tp.keys() if tp_net[k] == tp[k]}
                # Chuck everything else into unknown bin.
                tm_net.update((tp_net.keys() | tp.keys()) - tp_net_nu.keys())
                tp_net = tp_net_nu
            tm_net.update(tm)
        _integrate_subresults(tp_net if tp_net is not None else {}, tm_net)
    elif isinstance(node, (f03.Block_Nonlabel_Do_Construct, f03.Block_Label_Do_Construct)):
        do_stmt = node.children[0]
        assert isinstance(do_stmt, (f03.Label_Do_Stmt, f03.Nonlabel_Do_Stmt))
        assert isinstance(node.children[-1], f03.End_Do_Stmt)
        do_ops = node.children[1:-1]
        has_pointer_asgns = bool(walk(node, f03.Pointer_Assignment_Stmt))

        # Everything updated anywhere in the body is not constant outside the loop.
        net_tpm: set[ConstKey] = set()
        tp, tm = recurse(do_ops, alias_map, {}, set())
        net_tpm.update(tp.keys())
        net_tpm.update(tm)
        loop_control = ast_utils.singular(ast_utils.children_of_type(do_stmt, f03.Loop_Control))
        cntexpr = loop_control.children[1]
        if cntexpr:
            loopvar, _ = cntexpr
            loopvar_spec = _find_real_ident_spec(loopvar, alias_map)
            net_tpm.add(loopvar_spec)
        for op in do_ops:
            # Inside the do-block don't assume anything is known (a pessimistic, but safe view).
            # TODO: One exception that we make is to resolve the pointers if there is no assignment inside the block.
            #  But this is not entirely a correct operation, since the pointers can get reassigned in a function call.
            if not has_pointer_asgns:
                # We're assuming that all the non-literals in the dictionary are pointers.
                pointers = {k: v for k, v in plus.items() if not isinstance(v, types.LITERAL_CLASSES)}
                tp, tm = recurse(op, alias_map, pointers, set())
                _integrate_subresults(tp, tm)
            tp, tm = recurse(op, alias_map, {k: v for k, v in plus.items() if k not in net_tpm}, net_tpm | minus)
            _integrate_subresults(tp, tm)
        # A zero-trip loop keeps the old values, so the body's writes and the iterator are unknown here.
        _integrate_subresults({}, net_tpm)
    elif isinstance(
        node,
        (
            f03.Name,
            *types.LITERAL_CLASSES,
            f03.Char_Literal_Constant,
            f03.Data_Ref,
            f03.Part_Ref,
            f03.Return_Stmt,
            f08.Error_Stop_Stmt,
            f03.Exit_Stmt,
            f03.Actual_Arg_Spec,
            f03.Goto_Stmt,
            f03.Continue_Stmt,
            f03.Format_Stmt,
            f03.Cycle_Stmt,
        ),
    ):
        # These don't modify variables or give any new information.
        pass
    elif isinstance(node, (f03.Write_Stmt, f03.Close_Stmt)):
        _integrate_subresults({}, _written_statuses(node))
    elif isinstance(node, f03.Allocate_Stmt):
        _, allocs, _ = node.children
        allocs = allocs.children if allocs else tuple()
        shape_bounds: list[Base] = []
        for al in allocs:
            # ``ALLOCATE(a(n))`` parses to an ``Allocation`` node (object,
            # shape-spec list); a scalar ``ALLOCATE(b)`` parses to a bare
            # ``Name`` with no shape to unpack.  Only the former carries shape
            # bounds to inject (cf. monomorphize_rewrite's Name/Allocation split).
            if not isinstance(al, f03.Allocation):
                continue
            _, shape = al.children
            if shape:
                shape_bounds.extend(sb for sb in shape.children)
        for sb in shape_bounds:
            _inject_knowns(sb)
        _integrate_subresults({}, _written_statuses(node))
    elif isinstance(node, f03.Deallocate_Stmt):
        _integrate_subresults({}, _written_statuses(node))
    elif isinstance(node, UnaryOpBase):
        _inject_knowns(node)
        op, val = node.children
        tp, tm = recurse(val, alias_map)
        _integrate_subresults(tp, tm)
    elif isinstance(node, BinaryOpBase):
        assert not isinstance(node, f03.Assignment_Stmt)
        lv, op, rv = node.children
        _inject_knowns(lv)
        _inject_knowns(rv)
        lv, op, rv = node.children
        tp, tm = recurse(lv, alias_map)
        _integrate_subresults(tp, tm)
        tp, tm = recurse(rv, alias_map)
        _integrate_subresults(tp, tm)
    elif isinstance(node, f03.Parenthesis):
        _, val, _ = node.children
        tp, tm = recurse(val, alias_map)
        _integrate_subresults(tp, tm)
    elif isinstance(node, (f03.Function_Reference, f03.Call_Stmt, f03.Intrinsic_Function_Reference)):
        _, args = node.children
        args = args.children if args else tuple()
        for a in args:
            # TODO: For now, we assume that all arguments are writable -- they may
            # be INTENT OUT/INOUT and the callee may store into them.
            if not isinstance(a, f03.Name):
                # ``value=False`` is what makes this safe for an actual the callee
                # may write (INTENT OUT/INOUT): a Name actual is left entirely
                # symbolic, and inside a Part_Ref/Data_Ref actual only the
                # subscripts fold -- ``call f(v(1))`` must not become ``call
                # f(1.0)``, which writes a literal instead of storage. Pointer
                # substitution stays on: ``p(:,:,k)`` as an actual is resolved to
                # its target, as the committed ICON TU expects.
                _inject_knowns(a, value=False, pointer=True)
        _, args = node.children
        args = args.children if args else tuple()
        for a in args:
            tp, tm = recurse(a, alias_map)
            loc = search_real_local_alias_spec(a, alias_map) if isinstance(a, f03.Name) else None
            if loc and not isinstance(node, f03.Intrinsic_Function_Reference):
                tm.add(ident_spec(alias_map[loc]))  # The callee may write its actual
            elif isinstance(a, (f03.Part_Ref, f03.Data_Ref)) and not isinstance(node, f03.Intrinsic_Function_Reference):
                # A subscripted actual (``CALL f(in_stride(1))``) hands the callee
                # that element, so the callee reaches it through the element
                # key -- not the whole root. Dropping the root spec instead would
                # leave a constant folded for ``in_stride(1)`` alive across the
                # call, and an INTENT(OUT) dummy (``util_stride_1d``) overwrites
                # it unconditionally.
                # ``_write_path``, not ``_written_path``: the dummy may be declared
                # without the actual's subscripts (``a(:)`` for ``marrs(2)``) and
                # write any element of a dimension the actual left open, so the
                # key needs a wildcard per such dimension to cover them all.
                actual_scope = search_scope_spec(a)
                write = _write_path(a, actual_scope, alias_map) if actual_scope else None
                if write is not None:
                    tm.add(IndexedKey(*write))
            _integrate_subresults({}, tm | tp.keys())
    else:
        raise NotImplementedError(f"cannot handle {node} | {type(node)}")

    if shared and isinstance(node, Base) and not isinstance(node, f03.Execution_Part) and walk(node, _CALLS):
        # The called procedure may write these. A component reached through a pointer may be one of them.
        through_pointer = {
            k for k in plus if isinstance(k, (RootComponent, IndexedKey)) and has_attr(alias_map[k.root], "POINTER")
        }
        _integrate_subresults({}, set(shared) | through_pointer)

    return LocalConsts(plus, minus)
