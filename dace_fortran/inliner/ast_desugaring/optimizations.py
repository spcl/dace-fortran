# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

import re
import sys
from collections.abc import Generator, Iterable
from typing import Union

import fparser.two.Fortran2003 as f03
import numpy as np
from fparser.two.Fortran2008 import Type_Declaration_Stmt
from fparser.two.utils import Base, walk

from dace_fortran.inliner import ast_utils

from . import analysis, types, utils

#: A ``CASE (low:high)`` value range has at most its two bounds.
_CASE_RANGE_BOUNDS = 2


def make_practically_constant_arguments_constants(ast: f03.Program, keepers: list[types.SPEC]) -> f03.Program:
    """Replace arguments every caller passes the same constant (and the ``PRESENT`` of constantly present
    optionals) inside the callee.

    :param ast: program.
    :param keepers: procedures whose arguments stay.
    :return: the program."""
    alias_map = analysis.alias_specs(ast)

    # First, build a table to see what possible values a function argument may see.
    # Stores possible constant values seen for each function argument.
    fnargs_possible_values: dict[types.SPEC, set[types.NUMPY_TYPES | None]] = {}
    # Stores arguments for which a constant value could not be determined (e.g., passed a variable).
    fnargs_undecidables: set[types.SPEC] = set()
    # Tracks the presence (True for passed, False for omitted) of optional arguments across all calls.
    fnargs_optional_presence: dict[types.SPEC, set[bool]] = {}
    for fcall in walk(ast, (f03.Function_Reference, f03.Call_Stmt)):
        fn, args = fcall.children
        if isinstance(fn, f03.Intrinsic_Name):
            # Cannot do anything with intrinsic functions.
            continue
        if not isinstance(fn, f03.Name):
            # A type-bound function call (``a % b % f(...)``): the optimizer
            # cannot statically resolve which concrete procedure it dispatches
            # to, so its arguments stay undecidable (skip -- conservative).
            continue
        args = args.children if args else tuple()
        kwarg_pairs = tuple(a.children for a in args if isinstance(a, f03.Actual_Arg_Spec))
        kwargs = {k.string: v for k, v in kwarg_pairs}
        fnspec = analysis.search_real_local_alias_spec(fn, alias_map)
        if not fnspec:
            # A call without source (``mpi_abort`` in a stubbed path): skip under tolerated externals.
            if analysis.OPTIONS.tolerate_external_uses:
                continue
            assert fnspec, fn
        fnstmt = alias_map[fnspec]
        if isinstance(fnstmt, f03.Interface_Stmt):
            # An unresolved generic has no dummy list of its own.
            continue
        anc = fnstmt.parent
        while anc is not None and not isinstance(anc, f03.Interface_Block):
            anc = anc.parent
        if anc is not None:
            # A body-less EXTERNAL ``BIND(C)`` interface (ICON's ``util_exit``): nothing to fold.
            continue
        fnspec = analysis.ident_spec(fnstmt)
        if fnspec in keepers:
            # The "entry-point" functions arguments are fair game for external usage.
            continue
        fnargs = ast_utils.atmost_one(ast_utils.children_of_type(fnstmt, (f03.Dummy_Arg_List, f03.Dummy_Arg_Name_List)))
        fnargs = fnargs.children if fnargs else tuple()
        assert len(args) <= len(fnargs), f"Cannot pass more arguments({len(args)}) than defined ({len(fnargs)})"

        # Matching is POSITIONAL, so one unresolvable dummy would misalign the call: mark all resolvable
        # dummies of this callee undecidable and skip.
        maybe_dummy_specs = [analysis.search_real_local_alias_spec(a, alias_map) for a in fnargs]
        dummy_specs = [s for s in maybe_dummy_specs if s is not None]
        if len(dummy_specs) != len(maybe_dummy_specs):
            fnargs_undecidables.update(dummy_specs)
            continue
        for a, aspec in zip(fnargs, dummy_specs, strict=False):
            adecl = alias_map[aspec]
            atype = analysis.find_type_of_entity(adecl, alias_map)
            assert atype
            if not args:
                # If no more supplied arguments, remaining dummy arguments must be optional.
                assert atype.optional
                # Record absence for optional arguments.
                fnargs_optional_presence.setdefault(aspec, set()).add(False)
                continue
            kwargs_zone = isinstance(args[0], f03.Actual_Arg_Spec)  # Check if we are in keyword arguments territory.
            if kwargs_zone:
                # If in keyword argument zone, retrieve value by keyword or confirm optional.
                assert a.string in kwargs or atype.optional
                v = kwargs.get(a.string)
            else:
                # Otherwise, pop the next positional argument.
                v, args = args[0], args[1:]
            if atype.optional:
                # A bare reference to one of the CALLER's OPTIONAL dummies propagates absence (F2018
                # 15.5.2.12): record both outcomes so the guard stays. Folding it deleted ICON's
                # ``ELSE start_level = 1`` default and read out of bounds.
                presences = fnargs_optional_presence.setdefault(aspec, set())
                forwarded_optional = False
                if isinstance(v, f03.Name):
                    vspec = analysis.search_real_local_alias_spec(v, alias_map)
                    if vspec is not None:
                        vtype = analysis.find_type_of_entity(alias_map[vspec], alias_map)
                        forwarded_optional = bool(vtype and vtype.optional)
                if forwarded_optional:
                    presences.update((True, False))
                else:
                    presences.add(v is not None)
            if atype.out:
                # Writable (OUT) arguments cannot be treated as practically constant.
                continue
            assert atype.inp
            if atype.shape:
                # Cannot handle non-scalar literals (e.g., array literals) yet, so skip.
                # TODO: Cannot handle non-scalar literals yet. So we just skip for it.
                continue

            # If the passed value is a literal, record it. Otherwise, mark as undecidable.
            if isinstance(v, types.LITERAL_CLASSES):
                v = analysis.const_eval_basic_type(v, alias_map)
                assert v is not None
                fnargs_possible_values.setdefault(aspec, set()).add(v)
            elif v is None:
                assert atype.optional
                fnargs_possible_values.setdefault(aspec, set()).add(v)
            else:
                fnargs_undecidables.add(aspec)

    # --- Pass 2: Replace PRESENT calls if an optional argument's presence is constant --- #
    for aspec, presences in fnargs_optional_presence.items():
        if len(presences) > 1:
            # If presence varies across calls, cannot optimize.
            continue
        assert len(presences) == 1
        (presence,) = presences

        arg = alias_map[aspec]
        atype = analysis.find_type_of_entity(arg, alias_map)
        assert atype is not None and atype.optional
        arg_scope = utils.find_named_ancestor(arg)
        assert arg_scope is not None, f"dummy argument {aspec} has no enclosing named scope"
        fn = arg_scope.parent
        assert isinstance(fn, (f03.Subroutine_Subprogram, f03.Function_Subprogram))
        fexec = ast_utils.atmost_one(ast_utils.children_of_type(fn, f03.Execution_Part))
        if not fexec:
            continue

        # Replace calls to PRESENT(arg) with the determined boolean literal.
        for pcall in walk(fexec, f03.Intrinsic_Function_Reference):
            fn, cargs = pcall.children
            cargs = cargs.children if cargs else tuple()
            if fn.string != "PRESENT":
                continue
            assert len(cargs) == 1
            optvar = cargs[0]
            if utils.find_name_of_node(arg) != optvar.string:
                continue
            utils.replace_node(pcall, types.numpy_type_to_literal(np.bool_(presence)))

    # --- Pass 3: Replace argument usages if they are always passed the same constant value --- #
    for aspec, vals in fnargs_possible_values.items():
        if (
            aspec in fnargs_undecidables
            or len(vals) > 1
            or (aspec in fnargs_optional_presence and False in fnargs_optional_presence[aspec])
        ):
            # If there are multiple possibilities (undecidable, multiple literals, or optional and sometimes absent),
            # cannot optimize to a single constant.
            continue
        (fixed_val,) = vals
        arg = alias_map[aspec]
        arg_scope = utils.find_named_ancestor(arg)
        assert arg_scope is not None, f"dummy argument {aspec} has no enclosing named scope"
        fn = arg_scope.parent
        assert isinstance(fn, (f03.Subroutine_Subprogram, f03.Function_Subprogram))
        fexec = ast_utils.atmost_one(ast_utils.children_of_type(fn, f03.Execution_Part))
        if not fexec:
            continue

        if fixed_val is not None:
            # Replace all occurrences of the argument name within the function body with its fixed constant value.
            for nm in walk(fexec, f03.Name):
                nmspec = analysis.search_real_local_alias_spec(nm, alias_map)
                if nmspec != aspec:
                    continue
                utils.replace_node(nm, types.numpy_type_to_literal(fixed_val))
        # TODO: We could also try removing the argument entirely from the function definition, but that's more work with
        #  little benefit, so maybe another time.

    return ast


def exploit_locally_constant_variables(ast: f03.Program) -> f03.Program:
    """Propagate constants assigned to locals into their later uses, per execution part."""
    alias_map = analysis.alias_specs(ast)

    for expart in walk(ast, f03.Execution_Part):
        # Tracks variables that are assigned a constant value within this execution part
        # and replaces their uses with that constant value.
        analysis.track_local_consts(expart, alias_map)

    return ast


def const_eval_nodes(ast: f03.Program) -> f03.Program:
    """Fold constant expressions, kind selectors and names in bounds and other statements into literals."""
    EXPRESSION_CLASSES = (
        types.LITERAL_CLASSES,
        f03.Expr,
        f03.Equiv_Operand,
        f03.Add_Operand,
        f03.Or_Operand,
        f03.Mult_Operand,
        f03.Level_2_Expr,
        f03.Level_3_Expr,
        f03.Level_4_Expr,
        f03.Level_5_Expr,
        f03.Intrinsic_Function_Reference,
    )  # Classes representing expressions that can be constant-evaluated.

    alias_map = analysis.alias_specs(ast)

    def _const_eval_node(n: Base) -> bool:
        """
        Helper function to attempt constant evaluation of a single AST node.
        If successful, the node is replaced with its literal constant value.
        :param n: The AST node to evaluate.
        :return: True if the node was successfully constant-evaluated and replaced, False otherwise.
        """
        val = analysis.const_eval_basic_type(n, alias_map)
        if val is None:
            return False
        assert not np.isnan(val)
        val = types.numpy_type_to_literal(val)
        # If the resulting literal is negative, wrap it in parenthesis to avoid parsing issues.
        if val.tostr().startswith("-"):
            val = f03.Parenthesis(f"({val})")
        utils.replace_node(n, val)
        return True

    # Walk the AST in reverse (bottom-up) to evaluate expressions.
    # This allows sub-expressions to be evaluated before the larger expressions they are part of.

    # First, specifically target the right-hand side of assignments.
    for asgn in reversed(walk(ast, f03.Assignment_Stmt)):
        _lv, op, rv = asgn.children
        assert op == "="
        # Attempt to constant-evaluate the right-hand side of assignments.
        _const_eval_node(rv)

    # Second, target values in CASE statements.
    for rngl in reversed(walk(ast, f03.Case_Value_Range_List)):
        rng = len(rngl.children)
        assert rng <= _CASE_RANGE_BOUNDS
        # We currently do not yet support two children in Case_Value_Range,
        # but this implementation should be future-proof.
        # Attempt to constant-evaluate values in CASE statements.
        for v in rngl.children:
            if _const_eval_node(v):
                continue
            for nm in reversed(walk(rngl, f03.Name)):
                _const_eval_node(nm)

    # Third, perform a general pass on all expression types.
    for expr in reversed(walk(ast, EXPRESSION_CLASSES)):
        # Try to const-eval the expression.
        if _const_eval_node(expr):
            # If the node is successfully replaced, then nothing else to do.
            continue
        # Otherwise, try to at least replace the names within the expression with their literal values.
        for nm in reversed(walk(expr, f03.Name)):
            _const_eval_node(nm)

    # Fourth, handle kind selectors in type declarations.
    for knode in reversed(walk(ast, f03.Kind_Selector)):
        _, kind, _ = knode.children
        _const_eval_node(kind)

    NON_EXPRESSION_CLASSES = (
        f03.Explicit_Shape_Spec,
        f03.Loop_Control,
        f03.Call_Stmt,
        f03.Function_Reference,
        f03.Initialization,
        f03.Component_Initialization,
        f03.Section_Subscript_List,
        f03.Write_Stmt,
        f03.Allocate_Stmt,
    )
    # Finally, handle other non-expression nodes that might contain constant-evaluable names (e.g., array bounds).
    for node in reversed(walk(ast, NON_EXPRESSION_CLASSES)):
        for nm in reversed(walk(node, f03.Name)):
            _const_eval_node(nm)

    return ast


def val_2_np_lit(val: Union[str, bool, float, np.generic], type_spec: types.SPEC) -> types.NUMPY_TYPES:
    """
    Converts a string value to a NumPy scalar of a specific Fortran type.
    :param val: The string representation of the value (e.g., "123", "true").
    :param type_spec: The target Fortran type specification (e.g., ('INTEGER4',)).
    :return: A NumPy scalar (e.g., np.int32, np.float64) representing the value.
    """
    # A numpy scalar prints its shortest decimal at its own width, which is not its value at a wider one
    text = str(val.item() if isinstance(val, np.generic) else val).lower()
    # Convert the string value to the appropriate NumPy type based on the Fortran type specification.
    if type_spec == ("INTEGER1",):
        return np.int8(text)
    if type_spec == ("INTEGER2",):
        return np.int16(text)
    if type_spec == ("INTEGER4",):
        return np.int32(text)
    if type_spec == ("INTEGER8",):
        return np.int64(text)
    if type_spec == ("REAL4",):
        return np.float32(text)
    if type_spec == ("REAL8",):
        return np.float64(text)
    if type_spec in (("LOGICAL",), ("LOGICAL4",)):
        assert text in {"true", "false", "0", "1"}
        return np.bool_(text in {"true", "1"})
    raise NotImplementedError(f"{text} cannot be parsed as the target literal type: {type_spec}")


def _val_2_lit(val: Union[str, bool, float], type_spec: types.SPEC) -> types.LITERAL_TYPES:
    """
    Converts a string value to a Fortran literal node of a specific type.
    :param val: The string representation of the value (e.g., "123", "true").
    :param type_spec: The target Fortran type specification (e.g., ('INTEGER4',)).
    :return: An fparser literal node representing the value.
    """
    return types.numpy_type_to_literal(val_2_np_lit(val, type_spec))


def _item_comp_matches_actual_comp(item_comp: str, actual_comp: str) -> bool:
    """Whether a rule's component name matches, including the f2dace ``_a`` (allocated) and
    ``__f2dace_SO?A_..._d_..._s`` (size/offset) names."""
    if actual_comp == item_comp:
        # Exactly matched the leaf.
        return True
    if f"{actual_comp}_a" == item_comp:
        # Matched the allocatable array's special variable.
        return True
    dims = re.match(r"^__f2dace_SO?A_([a-zA-Z0-9_]+)_d_[0-9]+_s$", item_comp)
    # Matched the general array's special variable.
    return dims is not None and dims.group(1) == actual_comp


def _type_injection_applies_to_instance(
    item: types.ConstTypeInjection, defn_spec: types.SPEC, comp_spec: types.SPEC, alias_map: types.SPEC_TABLE
) -> bool:
    """Whether a type injection applies to an instance: same scope, a valid derived type, the instance's
    type along ``comp_spec``, and the final component."""
    # ASSUMPTION: `item.scope_spec` must have been taken care of already.

    if not comp_spec:
        # Type injection rules always target a component, so if no component is specified, it doesn't apply.
        return False
    if item.type_spec not in alias_map or not isinstance(alias_map[item.type_spec], f03.Derived_Type_Stmt):
        # `item` does not really describe a type injection; potentially a bug.
        return False

    inst_typ = analysis.find_type_of_entity(alias_map[defn_spec], alias_map)
    if inst_typ is None:
        return False
    # Traverse the components of the instance reference to match the injection's component path.
    # We need to traverse the components until the remaining components have the exact same length as the `item`'s
    # (i.e., exactly 1 for now).
    while len(comp_spec) > 1:
        if inst_typ.spec not in alias_map:
            return False
        tdef = alias_map[inst_typ.spec].parent
        if not isinstance(tdef, f03.Derived_Type_Def):
            return False
        comp_decl: f03.Component_Decl | None = ast_utils.atmost_one(
            c for c in walk(tdef, f03.Component_Decl) if utils.find_name_of_node(c) == comp_spec[0]
        )
        if not comp_decl:
            # Either not a valid component (possibly a bug), or could not proceed with the traversal.
            return False
        comp_type = analysis.find_type_of_entity(comp_decl, alias_map)
        if comp_type is None:
            return False
        inst_typ = comp_type
        comp_spec = comp_spec[1:]

    if inst_typ.spec != item.type_spec:
        # `item` does not apply to this type.
        return False
    if comp_spec[:-1] != item.component_spec[:-1]:
        # For what's left, everything until the leaf must exactly match.
        return False
    leaf = comp_spec[len(comp_spec) - 1]
    return _item_comp_matches_actual_comp(item.component_spec[-1], leaf)


def _instance_injection_applies_to_instance(
    item: types.ConstInstanceInjection, defn_spec: types.SPEC, comp_spec: types.SPEC
) -> bool:
    """Whether an instance injection targets this variable and component path."""
    # ASSUMPTION: `item.scope_spec` must have been taken care of already.

    if len(defn_spec) != len(item.root_spec):
        # `local_spec` surely does not match the instance described by `item`: different length.
        return False
    if defn_spec[:-1] != item.root_spec[:-1]:
        # The last part may encode some extra information (to be checked later), but the remaining parts must match.
        return False
    if len(comp_spec) != len(item.component_spec):
        # `comp_spec` surely does not match the instance described by `item`: different length.
        return False
    if comp_spec[:-1] != item.component_spec[:-1]:
        # The last part may encode some extra information (to be checked later), but the remaining parts must match.
        return False

    if not comp_spec:
        comp, item_comp = defn_spec[-1], item.root_spec[-1]
    else:
        if defn_spec[-1] != item.root_spec[-1]:
            # Since we have components to look at, the last parts must match too in this case.
            return False
        comp, item_comp = comp_spec[-1], item.component_spec[-1]

    return _item_comp_matches_actual_comp(item_comp, comp)


def _find_items_applicable_to_instance(
    items: Iterable[types.ConstInjection],
    inst_ref: Union[f03.Name, f03.Part_Ref, f03.Data_Ref, f03.Entity_Decl],
    alias_map: types.SPEC_TABLE,
) -> Generator[types.ConstInjection, None, None]:
    """Yield the injection rules applicable to an instance reference."""
    # Find out if `inst_ref` can match any item at all.
    local_spec: types.SPEC | None
    comp_spec: types.SPEC
    if isinstance(inst_ref, f03.Entity_Decl):
        defn_spec, comp_spec, local_spec = analysis.ident_spec(inst_ref), tuple(), None
    else:
        root, rest = analysis.lookup_dataref(inst_ref, alias_map)
        if not root:
            return None

        # Find out if `inst_ref`'s root refers to a valid variable.
        local_spec = analysis.search_real_local_alias_spec(root, alias_map)
        if local_spec is None or local_spec not in alias_map or not isinstance(alias_map[local_spec], f03.Entity_Decl):
            # `local_spec` does not really describe a target instance.
            return None

        # Now get the spec of the root variable as it is defined.
        defn_spec = analysis.ident_spec(alias_map[local_spec])
        comp_spec = tuple(f"{p}" for p in rest)
        local_spec = analysis.search_local_alias_spec(root)

    for it in items:
        if it.scope_spec and (local_spec is None or it.scope_spec != local_spec[: len(it.scope_spec)]):
            # If `item` is restricted to a scope, then local spec of the instance must start with that.
            continue
        if (
            isinstance(it, types.ConstTypeInjection)
            and _type_injection_applies_to_instance(it, defn_spec, comp_spec, alias_map)
        ) or (
            isinstance(it, types.ConstInstanceInjection)
            and _instance_injection_applies_to_instance(it, defn_spec, comp_spec)
        ):
            yield it


def _type_injection_applies_to_component(item: types.ConstTypeInjection, defn_spec: types.SPEC, comp: str) -> bool:
    """Whether a type injection applies to a component declaration."""
    assert len(item.component_spec) == 1, (
        f"Unimplemented: type injection must have just one-level of component for now; "
        f"got {item.component_spec} to match against {comp}"
    )
    item_comp = item.component_spec[-1]

    if item.type_spec != defn_spec:
        # `item` is not applicable on this type.
        return False

    return _item_comp_matches_actual_comp(item_comp, comp)


def _find_items_applicable_to_component(
    items: Iterable[types.ConstInjection], comp_ref: f03.Component_Decl
) -> Generator[types.ConstTypeInjection, None, None]:
    """Yield the type injections applicable to a component declaration."""
    # Find out if `inst_ref` can match any item at all.
    tstmt = utils.find_named_ancestor(comp_ref)
    assert isinstance(tstmt, f03.Derived_Type_Stmt)
    defn_spec = analysis.ident_spec(tstmt)
    comp = utils.find_name_of_node(comp_ref)
    assert comp

    for it in items:
        # Find out if `item` is even allowed to apply in this scope.
        if it.scope_spec and it.scope_spec != defn_spec[: len(it.scope_spec)]:
            # If `item` is restricted to a scope, then local spec of the instance must start with that.
            continue
        if isinstance(it, types.ConstTypeInjection) and _type_injection_applies_to_component(it, defn_spec, comp):
            yield it


def inject_const_evals(ast: f03.Program, inject_consts: list[types.ConstInjection] | None = None) -> f03.Program:
    """Apply constant injections: replace variables and components with literals, fold ``ALLOCATED``, and
    make allocatables with injected sizes static.

    :param ast: program, modified in place.
    :param inject_consts: the rules.
    :return: the program."""
    inject_consts = inject_consts or []
    alias_map = analysis.alias_specs(ast)

    TOPLEVEL_SPEC = ("*",)

    # Group injection items by the scope they apply to for efficient processing.
    items_by_scopes: dict[types.SPEC, list[types.ConstInjection]] = {}
    for item in inject_consts:
        scope_spec = item.scope_spec or TOPLEVEL_SPEC
        if scope_spec not in items_by_scopes:
            items_by_scopes[scope_spec] = []
        items_by_scopes[scope_spec].append(item)

        # --- Validate injection items to ensure they refer to real entities --- #
        if item.scope_spec and item.scope_spec not in alias_map:
            print(f"{item}/{item.scope_spec} does not refer to a valid object; moving on...", file=sys.stderr)
            continue
        if isinstance(item, types.ConstTypeInjection):
            # For TypeInjections, the type itself must be a valid derived type.
            if item.type_spec not in alias_map or not isinstance(
                alias_map[item.type_spec].parent, f03.Derived_Type_Def
            ):
                print(f"{item}/{item.type_spec} does not refer to a valid type; moving on...", file=sys.stderr)
                continue
        elif isinstance(item, types.ConstInstanceInjection):
            # For InstanceInjections, the root variable must be a valid entity declaration.
            root_spec = item.root_spec
            if not item.component_spec and root_spec[-1].endswith("_a"):
                root_spec = root_spec[:-1] + tuple(root_spec[-1].rsplit("_", maxsplit=2)[:1])
            elif not item.component_spec and root_spec[-1].endswith("_s"):
                root_spec = root_spec[:-1] + tuple(root_spec[-1].rsplit("_", maxsplit=3)[:1])
            if root_spec not in alias_map or not isinstance(alias_map[root_spec], f03.Entity_Decl):
                print(f"{item}/{root_spec} does not refer to a valid object; moving on...", file=sys.stderr)
                continue

    # Process injections for each scope.
    for scope_spec, items in items_by_scopes.items():
        scope = ast if scope_spec == TOPLEVEL_SPEC else alias_map[scope_spec].parent

        drefs: list[f03.Data_Ref] = [
            dr
            for dr in walk(scope, f03.Data_Ref)
            if analysis.find_type_dataref(dr, analysis.find_scope_spec(dr), alias_map).spec != ("CHARACTER",)
        ]
        names: list[f03.Name] = walk(scope, f03.Name)
        allocateds: list[f03.Intrinsic_Function_Reference] = [
            c for c in walk(scope, f03.Intrinsic_Function_Reference) if c.children[0].string == "ALLOCATED"
        ]
        allocatables: list[Union[f03.Entity_Decl, f03.Component_Decl]] = [
            c
            for c in walk(scope, (f03.Entity_Decl, f03.Component_Decl))
            if (c_type := analysis.find_type_of_entity(c, alias_map)) is not None and c_type.alloc
        ]

        # Separate items for allocation status (`_a`), array sizes (`_s`), and regular values.
        def _leaf(it: types.ConstInjection) -> str:
            if it.component_spec:
                return it.component_spec[-1]
            assert isinstance(it, types.ConstInstanceInjection)
            return it.root_spec[-1]

        alloc_items = [it for it in items if _leaf(it).endswith("_a")]
        size_items = [it for it in items if _leaf(it).endswith("_s")]
        items = [it for it in items if it not in alloc_items and it not in size_items]

        # --- Handle `ALLOCATED(arr)` intrinsics --- #
        for al in allocateds:
            _, args = al.children
            assert args and len(args.children) == 1
            (arr,) = args.children
            # Find an injection rule for the allocation status of this array.
            alloc_item = ast_utils.atmost_one(_find_items_applicable_to_instance(alloc_items, arr, alias_map))
            if not alloc_item:
                continue
            # Replace the `ALLOCATED(arr)` call with a boolean literal.
            utils.replace_node(al, _val_2_lit(alloc_item.value, ("LOGICAL",)))

        # --- Handle allocatable arrays where dimensions can be fixed --- #
        for al in allocatables:
            name = utils.find_name_of_node(al)
            assert name is not None, f"allocatable declaration without a name: {al}"
            typ = analysis.find_type_of_entity(al, alias_map)
            assert typ is not None and typ.alloc
            shape = list(typ.shape)
            siz_or_off: list[types.ConstInjection]
            if isinstance(al, f03.Component_Decl):
                siz_or_off = list(_find_items_applicable_to_component(size_items, al))
            else:
                siz_or_off = list(_find_items_applicable_to_instance(size_items, al, alias_map))
            if not siz_or_off:
                continue

            def _key_(z: types.ConstInjection) -> str | None:
                """
                Helper function to extract a key from a ConstInjection object for comparison.
                This key represents the component or root specification.
                :param z: The ConstInjection object.
                :return: The extracted key as a string, or None if not applicable.
                """
                if z.component_spec:
                    return z.component_spec[-1]
                if isinstance(z, types.ConstInstanceInjection):
                    return z.root_spec[-1]
                return None

            # Try to find injected size and offset for each dimension.
            for idx in range(len(shape)):
                if shape[idx] != ":":
                    # It's already fixed anyway.
                    continue
                siz_item = ast_utils.atmost_one(z for z in siz_or_off if _key_(z) == f"__f2dace_SA_{name}_d_{idx}_s")
                off_item = ast_utils.atmost_one(z for z in siz_or_off if _key_(z) == f"__f2dace_SOA_{name}_d_{idx}_s")
                if not siz_item or not off_item:
                    # We cannot inject and fix the size for this dimension.
                    continue
                siz, off = int(siz_item.value), int(off_item.value)
                # Reconstruct the dimension with fixed bounds, e.g., '1:10'.
                shape[idx] = f"{off}:{siz + off - 1}"
            if typ.shape == tuple(shape):
                # Nothing changed, therefore, nothing to do.
                continue
            if ":" in shape:
                # The shape is not fully determined, so don't replace it
                continue

            # The array is now fully sized, so we can replace its declaration to make it static.
            typ.shape = tuple(shape)
            if not any(s == ":" for s in typ.shape):
                typ.alloc = False
            nudecl = typ.to_decl(name)
            alist = al.parent
            decl = alist.parent
            part = decl.parent
            stmt_class = f03.Data_Component_Def_Stmt if isinstance(al, f03.Component_Decl) else Type_Declaration_Stmt
            nudecl = stmt_class(nudecl)
            if len(alist.children) == 1:
                utils.replace_node(decl, nudecl)
            else:
                utils.remove_self(al)
                utils.append_children(part, nudecl)

        # --- Handle direct value injections for data references (e.g., a%b%c) --- #
        for dr in drefs:
            if isinstance(dr.parent, f03.Assignment_Stmt):
                # We cannot replace on the LHS of an assignment.
                lv, _, _ = dr.parent.children
                if lv == dr:
                    continue
            dr_item = ast_utils.atmost_one(_find_items_applicable_to_instance(items, dr, alias_map))
            if not dr_item:
                continue
            utils.replace_node(
                dr,
                _val_2_lit(dr_item.value, analysis.find_type_dataref(dr, analysis.find_scope_spec(dr), alias_map).spec),
            )

        # --- Handle direct value injections for simple names --- #
        for nm in names:
            # We can also directly inject variables' values with `ConstInstanceInjection`.
            if isinstance(nm.parent, (f03.Entity_Decl, f03.Only_List, f03.Dummy_Arg_List, f03.Dummy_Arg_Name_List)):
                # We don't want to replace the values in their declarations or imports, but only where their
                # values are being used.
                continue
            loc = analysis.search_real_local_alias_spec(nm, alias_map)
            if not loc or not isinstance(alias_map[loc], f03.Entity_Decl):
                continue
            nm_item = ast_utils.atmost_one(_find_items_applicable_to_instance(items, nm, alias_map))
            if not nm_item:
                # Found no direct-value item that applies to `nm`.
                continue
            tspec = analysis.find_type_of_entity(alias_map[loc], alias_map)
            assert tspec is not None
            # NOTE: We should replace only when it is not an output of the function. However, here we pass the
            # responsibilty to the user to provide valid injections.
            if isinstance(nm.parent, f03.Assignment_Stmt) and nm is nm.parent.children[0]:
                # We're violating the rule of valid injection already: If we are assigning anything to this variable, we
                # can just ignore it, since it has to be treated as a constant anyway.
                print(
                    f"`{nm} = {nm_item.value}` is supposed to be a constant injection, yet found `{nm.parent}` ; "
                    f"dropping the assignment and moving on...",
                    file=sys.stderr,
                )
                utils.remove_self(nm.parent)
                continue
            utils.replace_node(nm, _val_2_lit(nm_item.value, tspec.spec))
    return ast
