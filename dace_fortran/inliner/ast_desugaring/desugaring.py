# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Desugaring passes for the Fortran AST: rewrite high-level/syntactic-sugar
constructs into simpler, equivalent ones an SDFG can be built from --
`ENUM`->constants, `INTERFACE`/type-bound calls->direct calls, `ASSOCIATE`
substitution, statement functions->internal functions,
`GOTO`->structured control flow.
"""

from __future__ import annotations

import re
import sys
import warnings
from collections.abc import Collection, Iterator, Sequence
from io import StringIO
from typing import NamedTuple, Union

import fparser.two.Fortran2003 as f03
import fparser.two.Fortran2008 as f08
from fparser.api import get_reader
from fparser.common.readfortran import FortranReaderBase
from fparser.common.sourceinfo import FortranFormat
from fparser.two.utils import Base, BinaryOpBase, BlockBase, UnaryOpBase, walk

from dace_fortran.inliner import ast_utils

from . import analysis, pruning, types, utils


def deconstruct_enums(ast: f03.Program) -> f03.Program:
    """Replaces `ENUM` definitions with `INTEGER, PARAMETER` declarations, assigning
    consecutive values (from 0, unless explicit) to each enumerator."""
    for en in walk(ast, f03.Enum_Def):
        en_dict: dict[str, f03.Expr] = {}
        # Tracks the running value for automatic counting.
        next_val = "0"
        next_offset = 0
        for el in walk(en, f03.Enumerator_List):
            for c in el.children:
                if isinstance(c, f03.Name):
                    c_name = c.string
                else:  # f03.Enumerator
                    # TODO: Add ref.
                    name, _, val = c.children
                    c_name = name.string
                    next_val = val.string
                    next_offset = 0
                en_dict[c_name] = f03.Expr(f"{next_val} + {next_offset}")
                next_offset = next_offset + 1
        type_decls = [f03.Type_Declaration_Stmt(f"integer, parameter :: {k} = {v}") for k, v in en_dict.items()]
        utils.replace_node(en, type_decls)
    return ast


def deconstruct_interface_calls(ast: f03.Program) -> f03.Program:
    """Resolves calls to generic interfaces into direct calls to the matching
    concrete subprogram, by comparing argument type signatures; adds `USE`
    statements as needed and prunes now-unused interfaces."""
    SUFFIX, COUNTER = "deconiface", 0

    # Temporarily rename interface imports to avoid shadowing the implementation.
    alias_map = analysis.alias_specs(ast)
    for olist in walk(ast, f03.Only_List):
        use = olist.parent
        assert isinstance(use, f03.Use_Stmt)
        scope_spec = analysis.find_scope_spec(use)
        mod = ast_utils.singular(ast_utils.children_of_type(use, f03.Name))
        assert isinstance(mod, f03.Name)
        for c in ast_utils.children_of_type(olist, f03.Name):
            tgt_spec = analysis.find_real_ident_spec(c.string, scope_spec, alias_map)
            if not analysis.is_interface_member(tgt_spec):
                continue
            utils.replace_node(c, f03.Rename(f"{c.string}_{SUFFIX}_tmp => {c.string}"))

            for nm in walk(use.parent.parent, f03.Name):
                if nm.string != c.string or isinstance(nm.parent, (f03.Only_List, f03.Rename)):
                    continue
                local_spec = analysis.search_real_local_alias_spec(nm, alias_map)
                if not local_spec:
                    continue
                real_spec = analysis.ident_spec(alias_map[local_spec])
                if real_spec == tgt_spec:
                    utils.replace_node(nm, f03.Name(f"{c.string}_{SUFFIX}_tmp"))

    alias_map = analysis.alias_specs(ast)
    iface_map = analysis.interface_specs(ast, alias_map)
    unused_ifaces = set(iface_map.keys())
    for k, v in alias_map.items():
        if k == analysis.ident_spec(v):
            # The definition itself doesn't count as usage.
            continue
        if isinstance(v, f03.Interface_Stmt) or isinstance(v.parent.parent, f03.Interface_Block):
            unused_ifaces.difference_update({analysis.ident_spec(v)})

    for fref in walk(ast, (f03.Function_Reference, f03.Call_Stmt)):
        scope_spec = analysis.find_scope_spec(fref)
        name, args = fref.children
        if isinstance(name, f03.Intrinsic_Name):
            continue
        fref_spec = analysis.search_real_ident_spec(name.string, scope_spec, alias_map)
        if not fref_spec:
            print(
                f"Could not resolve the function `{fref}` in scope `{scope_spec}`; "
                f"parts of AST is missing, but moving on",
                file=sys.stderr,
            )
            continue
        assert fref_spec in alias_map, f"cannot find: {fref_spec}"
        if fref_spec not in iface_map:
            # Only interested in calls to interfaces.
            continue
        if not iface_map[fref_spec]:
            print(f"{fref_spec} does not have any candidate to resolve to; moving on", file=sys.stderr)
            continue

        # Find the enclosing execution + specification parts.
        execution_part = fref.parent
        while not isinstance(execution_part, f03.Execution_Part):
            execution_part = execution_part.parent
        subprog = execution_part.parent
        specification_part = ast_utils.atmost_one(ast_utils.children_of_type(subprog, f03.Specification_Part))

        ifc_spec = analysis.ident_spec(alias_map[fref_spec])
        args_sig: tuple[types.TYPE_SPEC, ...] = analysis.compute_argument_signature(args, scope_spec, alias_map)
        all_cand_sigs: list[tuple[types.SPEC, tuple[types.TYPE_SPEC, ...]]] = []

        conc_spec = None
        for cand in iface_map[ifc_spec]:
            assert cand in alias_map
            cand_stmt = alias_map[cand]
            assert isinstance(cand_stmt, (f03.Function_Stmt, f03.Subroutine_Stmt))

            # Candidate may itself be inside an interface block -- one more level of indirection to resolve.
            cand_spec = cand
            if isinstance(cand_stmt.parent.parent, f03.Interface_Block):
                cand_spec = analysis.find_real_ident_spec(cand_spec[-1], cand_spec[:-2], alias_map)
                assert cand_spec in alias_map
                cand_stmt = alias_map[cand_spec]
                assert isinstance(cand_stmt, (f03.Function_Stmt, f03.Subroutine_Stmt))

            # TODO: Add ref.
            _, _, cand_args, _ = cand_stmt.children
            if cand_args:
                cand_args_sig = analysis.compute_candidate_argument_signature(cand_args.children, cand_spec, alias_map)
            else:
                cand_args_sig = tuple()
            all_cand_sigs.append((cand_spec, cand_args_sig))

            if analysis.does_type_signature_match(args_sig, cand_args_sig):
                conc_spec = cand_spec
                break
        if conc_spec not in alias_map:
            print(f"[in: {fref_spec}] {ifc_spec}/{conc_spec} not found; moving on", file=sys.stderr)
            for c in all_cand_sigs:
                print(f"...> {c}", file=sys.stderr)
            continue

        # Assumes a toplevel subprogram or one defined directly inside a module.
        *outer, pname = conc_spec
        assert len(outer) <= 1, f"expected a toplevel subprogram or one directly in a module, got {conc_spec}"
        mod = outer[0] if outer else None

        if mod is None or mod == scope_spec[0]:
            # Already visible at top level or in the current module -- no alias needed.
            pname_alias = pname
        else:
            # Importing from a different module -- alias to avoid a name collision.
            pname_alias, COUNTER = f"{pname}_{SUFFIX}_{COUNTER}", COUNTER + 1
            if not specification_part:
                utils.append_children(
                    subprog, f03.Specification_Part(get_reader(f"use {mod}, only: {pname_alias} => {pname}"))
                )
            else:
                utils.prepend_children(specification_part, f03.Use_Stmt(f"use {mod}, only: {pname_alias} => {pname}"))

        # Replace the generic name at the call site with the resolved concrete name.
        utils.replace_node(name, f03.Name(pname_alias))

    for ui in unused_ifaces:
        assert ui in alias_map
        assert isinstance(alias_map[ui], f03.Interface_Stmt) or isinstance(
            alias_map[ui].parent.parent, f03.Interface_Block
        )
        utils.remove_self(alias_map[ui].parent)

    # Revert any temporary `<name>_deconiface_tmp` rename whose generic could NOT be resolved
    # (unresolvable external generic, e.g. iso_c_binding's empty c_loc; or a failed signature
    # match, e.g. a keyword-arg call to ICON's smooth_oncells) -- else an undefined _tmp symbol remains.
    tmp_suffix = f"_{SUFFIX}_tmp"
    for nm in list(walk(ast, f03.Name)):
        if not nm.string.endswith(tmp_suffix):
            continue
        orig = nm.string[: -len(tmp_suffix)]
        if isinstance(nm.parent, f03.Rename):
            # The ``<name>_deconiface_tmp => <name>`` USE import: restore plain ``<name>``.
            utils.replace_node(nm.parent, f03.Name(orig))
        else:
            utils.replace_node(nm, f03.Name(orig))

    return pruning.consolidate_uses(ast)


def _passed_object_position(binding: f03.Specific_Binding, proc_stmt: Base | None) -> int | None:
    """Position among the dummies of ``proc_stmt`` that takes the object of a call through ``binding``,
    None for ``NOPASS``."""
    attrs = binding.children[1]
    for attr in attrs.children if attrs else ():
        if isinstance(attr, f03.Binding_PASS_Arg_Name):
            assert proc_stmt is not None, f"`{binding}` names a passed-object dummy of a procedure without source"
            return [d.string.lower() for d in proc_stmt.children[2].children].index(attr.children[1].string.lower())
        if attr.tostr().upper() == "NOPASS":
            return None
    return 0


def _is_polymorphic(obj: Base, scope_spec: types.SPEC, alias_map: types.SPEC_TABLE) -> bool:
    """Whether the object that a type-bound call goes through is declared ``CLASS``."""
    if isinstance(obj, f03.Data_Ref):
        decl = alias_map[analysis.find_dataref_component_spec(obj, scope_spec, alias_map)]
    else:
        name = obj.children[0] if isinstance(obj, f03.Part_Ref) else obj
        spec = analysis.search_real_local_alias_spec(name, alias_map)
        assert spec, f"`{obj}`: the type of the object resolved, so its name is declared"
        decl = alias_map[spec]
    if not isinstance(decl, (f03.Entity_Decl, f03.Component_Decl)):
        return False
    return decl.parent.parent.children[0].tofortran().upper().startswith("CLASS")


def _type_parents(ast: f03.Program, alias_map: types.SPEC_TABLE) -> dict[types.SPEC, types.SPEC]:
    """``{extended type: the type it extends}``."""
    parents: dict[types.SPEC, types.SPEC] = {}
    for stmt in walk(ast, f03.Derived_Type_Stmt):
        for attr in walk(stmt, f03.Type_Attr_Spec):
            if attr.children[0] == "EXTENDS":
                spec = analysis.ident_spec(stmt)
                parents[spec] = analysis.find_real_ident_spec(attr.children[1].string, spec[:-1], alias_map)
    return parents


def _extends(typ: types.SPEC, base: types.SPEC, parents: dict[types.SPEC, types.SPEC]) -> bool:
    """Whether ``typ`` is a strict extension of ``base``."""
    while typ in parents:
        typ = parents[typ]
        if typ == base:
            return True
    return False


def deconstruct_procedure_calls(ast: f03.Program) -> f03.Program:
    """Resolves type-bound procedure calls (`my_obj%method(args)`) into direct
    subprogram calls, passing the object as the new first argument; adds `USE`
    statements as needed and drops the now-unused `Type_Bound_Procedure_Part`."""
    SUFFIX, COUNTER = "deconproc", 0

    alias_map = analysis.alias_specs(ast)
    proc_map = analysis.procedure_specs(ast)
    genc_map = analysis.generic_specs(ast)
    parents = _type_parents(ast, alias_map)
    # We should have removed all the `association`s by now.
    assert not walk(ast, f03.Association), f"{walk(ast, f03.Association)}"

    for pd in walk(ast, f03.Procedure_Designator):
        # Ref: https://github.com/stfc/fparser/blob/master/src/fparser/two/Fortran2003.py#L12530
        dref, _op, bname = pd.children

        callsite = pd.parent
        assert isinstance(callsite, (f03.Function_Reference, f03.Call_Stmt))

        # Find out the module name.
        cmod = callsite.parent
        while cmod and not isinstance(cmod, (f03.Module, f03.Main_Program)):
            cmod = cmod.parent
        if cmod:
            stmt, _, _, _ = utils.get_module_or_program_parts(cmod)
            cmod = ast_utils.singular(ast_utils.children_of_type(stmt, f03.Name)).string.lower()
        else:
            subp = list(ast_utils.children_of_type(ast, f03.Subroutine_Subprogram))
            assert subp
            stmt = ast_utils.singular(ast_utils.children_of_type(subp[0], f03.Subroutine_Stmt))
            cmod = ast_utils.singular(ast_utils.children_of_type(stmt, f03.Name)).string.lower()

        # Find the enclosing execution + specification parts.
        execution_part = callsite.parent
        while not isinstance(execution_part, f03.Execution_Part):
            execution_part = execution_part.parent
        subprog = execution_part.parent
        specification_part = ast_utils.atmost_one(ast_utils.children_of_type(subprog, f03.Specification_Part))

        scope_spec = analysis.find_scope_spec(callsite)
        dref_type = analysis.find_type_dataref(dref, scope_spec, alias_map)
        fnref = pd.parent
        assert isinstance(fnref, (f03.Function_Reference, f03.Call_Stmt))
        _, args = fnref.children
        args_sig: tuple[types.TYPE_SPEC, ...] = analysis.compute_argument_signature(args, scope_spec, alias_map)
        all_cand_sigs: list[tuple[types.SPEC, tuple[types.TYPE_SPEC, ...]]] = []

        bspec = (*dref_type.spec, bname.string)
        # A binding inherited via EXTENDS is keyed under the child type in alias_map, but
        # proc_map/genc_map key by the type that declares it -- remap to the base binding's
        # spec so lookup resolves (an override keeps its own key, already in proc_map/genc_map).
        if bspec not in proc_map and bspec not in genc_map and bspec in alias_map:
            inherited = alias_map[bspec]
            if isinstance(inherited, (f03.Specific_Binding, f03.Generic_Binding)):
                bspec = analysis.ident_spec(inherited)
        if genc_map.get(bspec):
            for cand in genc_map[bspec]:
                # A generic's candidate is registered on the DECLARING type (an abstract base,
                # where it may be DEFERRED/absent from proc_map) -- resolve on the CONCRETE
                # receiver instead (e.g. after a monomorphize ladder,
                # `this%trans__t_trivial_transfer%into`), remapping (base,spec)->(receiver,spec).
                rcand = (*dref_type.spec, cand[-1])
                if rcand not in proc_map and rcand in alias_map:
                    inherited_spec = alias_map[rcand]
                    if isinstance(inherited_spec, (f03.Specific_Binding, f03.Generic_Binding)):
                        rcand = analysis.ident_spec(inherited_spec)
                if rcand in proc_map:
                    cand = rcand
                # External TBP candidate with no Fortran source (e.g. ICON's MPI halo
                # `%exchange_data` -> `exchange_data_4de1_dp`) -- skip under tolerance; leave for pruning.
                if analysis.OPTIONS.tolerate_external_uses and proc_map.get(cand) not in alias_map:
                    continue
                cand_stmt = alias_map[proc_map[cand]]
                cand_spec = analysis.ident_spec(cand_stmt)
                # TODO: Add ref.
                _, _, cand_args, _ = cand_stmt.children
                if cand_args:
                    dummies = list(cand_args.children)
                    position = _passed_object_position(alias_map[cand], cand_stmt)
                    if position is not None:
                        del dummies[position]
                    cand_args_sig = analysis.compute_candidate_argument_signature(dummies, cand_spec, alias_map)
                else:
                    cand_args_sig = tuple()
                all_cand_sigs.append((cand_spec, cand_args_sig))

                if analysis.does_type_signature_match(args_sig, cand_args_sig):
                    bspec = cand
                    break
        if bspec not in proc_map:
            # No concrete procedure with source -- under tolerance leave for pruning
            # (a stubbed/unreachable wrapper, e.g. the halo-exchange path).
            if analysis.OPTIONS.tolerate_external_uses:
                continue
            cand_dump = "".join(f"\n...> {c}" for c in all_cand_sigs)
            raise AssertionError(f"[in mod: {cmod}/{callsite}] {bspec} not found for {args_sig}{cand_dump}")
        pname = proc_map[bspec]
        # Mirrors the generic-candidate guard above: a specific binding may name a sourceless
        # external (e.g. the MPI halo primitive) -- drop it rather than emit a use of a missing symbol.
        if analysis.OPTIONS.tolerate_external_uses and pname not in alias_map:
            continue

        overriding = sorted(
            key[-2]
            for key, impl in proc_map.items()
            if key[-1] == bspec[-1] and impl != pname and _extends(key[:-1], dref_type.spec, parents)
        )
        if overriding and _is_polymorphic(dref, scope_spec, alias_map):
            attrs = alias_map[bspec].children[1]
            if any(attr.tostr().upper() == "DEFERRED" for attr in (attrs.children if attrs else ())):
                # The declared type has no procedure to bind to. The dispatch stays as written: pruning drops an
                # unreachable one, and the compiler rejects a reachable one.
                continue
            raise NotImplementedError(
                f"type-bound call `{dref}%{bname}`: `{dref}` is CLASS({dref_type.spec[-1]}) and `{bspec[-1]}` is "
                f"overridden by {', '.join(overriding)}, so the procedure depends on the dynamic type of `{dref}`. "
                "Name the type in `monomorphize=`, or declare the object with TYPE."
            )
        position = _passed_object_position(alias_map[bspec], alias_map.get(pname))

        # Assumes a subprogram defined directly inside a module.
        mod, proc_name = pname

        if mod == cmod:
            # Already visible at the module level -- no alias needed.
            pname_alias = proc_name
        else:
            # Importing from a different module -- alias to avoid a name collision.
            pname_alias, COUNTER = f"{proc_name}_{SUFFIX}_{COUNTER}", COUNTER + 1
            if not specification_part:
                utils.append_children(
                    subprog, f03.Specification_Part(get_reader(f"use {mod}, only: {pname_alias} => {proc_name}"))
                )
            else:
                utils.prepend_children(
                    specification_part, f03.Use_Stmt(f"use {mod}, only: {pname_alias} => {proc_name}")
                )

        # Replace bname with pname_alias and pass dref at the position of the passed-object dummy.
        _, args = callsite.children
        actuals = [a.tofortran() for a in args.children] if args else []
        if position is not None:
            keywords = [i for i, a in enumerate(args.children if args else ()) if isinstance(a, f03.Actual_Arg_Spec)]
            if position <= (keywords[0] if keywords else len(actuals)):
                actuals.insert(position, f"{dref}")
            else:
                dummy = alias_map[pname].children[2].children[position]
                actuals.append(f"{dummy} = {dref}")
        args = f03.Actual_Arg_Spec_List(", ".join(actuals)) if actuals else None
        utils.set_children(callsite, (f03.Name(pname_alias), args))

    for tbp in walk(ast, f03.Type_Bound_Procedure_Part):
        utils.remove_self(tbp)
    return ast


#: Selectors that name a variable. Any other selector is an expression, which keeps its parentheses.
_DESIGNATORS = (f03.Name, f03.Data_Ref, f03.Part_Ref, f03.Array_Element, f03.Array_Section)


def _designator_path(node: Base) -> tuple[str, ...]:
    """Names along a designator without its subscripts, ``a(i)%b`` gives ``("a", "b")``."""
    parts = node.children if isinstance(node, f03.Data_Ref) else (node,)
    return tuple((p.children[0] if isinstance(p, f03.Part_Ref) else p).tofortran().lower() for p in parts)


def _read_nodes(node: Base) -> Iterator[Base]:
    """Designators that ``node`` reads, an outer one before those in its subscripts."""
    for found in walk(node, (f03.Data_Ref, f03.Part_Ref, f03.Name)):
        par = found.parent
        if not (isinstance(par, f03.Data_Ref) or (isinstance(par, f03.Part_Ref) and found is par.children[0])):
            yield found


#: Intrinsics that read a property of their argument, which a callee cannot change without reallocating it.
_INQUIRIES = frozenset({"allocated", "associated", "kind", "lbound", "len", "present", "shape", "size", "ubound"})


def _resolved_path(node: Base, selectors: dict[str, Base]) -> tuple[str, ...]:
    """Path of a designator, an ``ASSOCIATE`` name replaced by the designator it stands for."""
    path = _designator_path(node)
    selector = selectors.get(path[0])
    return (*_designator_path(selector), *path[1:]) if isinstance(selector, _DESIGNATORS) else path


def _intent_in_dummies(callee: Base, alias_map: types.SPEC_TABLE) -> tuple[list[str], set[str]] | None:
    """Dummy names of a procedure called by its own name, and those that are INTENT(IN). ``None`` for any other
    callee: a generic, a type-bound or an external one."""
    if not isinstance(callee, f03.Name):
        return None
    loc = analysis.search_real_local_alias_spec(callee, alias_map)
    if not loc:
        return None
    stmt = alias_map[loc]
    if not isinstance(stmt, (f03.Function_Stmt, f03.Subroutine_Stmt)):
        return None
    dummies = [d.string for d in (stmt.children[2].children if stmt.children[2] else ())]
    intent_in = set()
    for dummy in dummies:
        decl = alias_map.get((*loc, dummy))
        if isinstance(decl, f03.Entity_Decl):
            typ = analysis.find_type_of_entity(decl, alias_map)
            if typ is not None and typ.inp and not typ.out:
                intent_in.add(dummy.lower())
    return [d.lower() for d in dummies], intent_in


#: Intrinsic subroutines, which write their arguments only.
_INTRINSIC_SUBROUTINES = (
    "cpu_time",
    "date_and_time",
    "execute_command_line",
    "get_command",
    "get_command_argument",
    "get_environment_variable",
    "move_alloc",
    "mvbits",
    "random_number",
    "random_seed",
    "system_clock",
)


def _is_external(decl: f03.Entity_Decl) -> bool:
    """Whether the declared name is a procedure, by the ``EXTERNAL`` attribute or statement."""
    name = decl.children[0].string.lower()
    statements = walk(decl.parent.parent.parent, f03.External_Stmt)
    return analysis.has_attr(decl, "EXTERNAL") or any(n.string.lower() == name for n in walk(statements, f03.Name))


def _calls(node: Base, associates: Collection[str], alias_map: types.SPEC_TABLE) -> Iterator[tuple[Base, Base | None]]:
    """``(callee, arguments)`` of every procedure call in ``node``, ``associates`` being the ``ASSOCIATE`` names in
    scope there. A procedure passed as an argument counts as called, with no arguments."""
    for call in walk(node, (f03.Call_Stmt, f03.Function_Reference, f03.Part_Ref, f03.Structure_Constructor)):
        callee, args = call.children
        loc = analysis.search_real_local_alias_spec(callee, alias_map) if isinstance(callee, f03.Name) else None
        decl = alias_map[loc] if loc else None
        if isinstance(decl, f03.Derived_Type_Stmt):
            continue  # a structure constructor
        if isinstance(call, f03.Part_Ref):
            # fparser cannot tell ``f(n)`` from an array element here.
            if isinstance(call.parent, f03.Data_Ref) or callee.string.lower() in associates:
                continue
            if isinstance(decl, f03.Component_Decl):
                continue
            if isinstance(decl, f03.Entity_Decl) and not _is_external(decl):
                continue
        yield callee, args
        for actual in walk(args, f03.Name) if args else ():
            spec = analysis.search_real_local_alias_spec(actual, alias_map)
            if spec and isinstance(alias_map[spec], (f03.Function_Stmt, f03.Subroutine_Stmt)):
                yield actual, None


def _call_actuals(node: Base, associates: Collection[str], alias_map: types.SPEC_TABLE) -> Iterator[Base]:
    """Actual arguments, and type-bound objects, that a procedure called in ``node`` may write."""
    for callee, args in _calls(node, associates, alias_map):
        if isinstance(callee, f03.Procedure_Designator):
            yield callee.children[0]
        known = _intent_in_dummies(callee, alias_map)
        actuals: Sequence[Base] = args.children if args else ()
        for i, actual in enumerate(actuals):
            keyword = None
            if isinstance(actual, (f03.Actual_Arg_Spec, f03.Component_Spec)):
                keyword, actual = actual.children
            if known:
                dummies, intent_in = known
                dummy = keyword.string.lower() if keyword else dummies[i] if i < len(dummies) else None
                if dummy in intent_in:
                    continue
            if isinstance(actual, _DESIGNATORS):
                yield actual


def _assigned_designators(node: Base) -> Iterator[Base]:
    """What ``node`` assigns, ``DO`` variables included."""
    for stmt in walk(node, (f03.Assignment_Stmt, f03.Pointer_Assignment_Stmt)):
        if isinstance(stmt.children[0], _DESIGNATORS):
            yield stmt.children[0]
    for control in walk(node, f03.Loop_Control):
        if control.children[1] is not None:
            yield control.children[1][0]


def _written_designators(node: Base, associates: Collection[str], alias_map: types.SPEC_TABLE) -> Iterator[Base]:
    """Designators that ``node`` may change other than by assigning them."""
    yield from _call_actuals(node, associates, alias_map)
    for items in walk(node, f03.Input_Item_List):
        yield from (c for c in items.children if isinstance(c, _DESIGNATORS))
    for spec in walk(node, (f03.Alloc_Opt, f03.Dealloc_Opt, f03.Io_Control_Spec, f03.Close_Spec)):
        keyword, target = spec.children
        if str(keyword).upper() in {"STAT", "IOSTAT"} and isinstance(target, _DESIGNATORS):
            yield target
    yield from (allocation.children[0] for allocation in walk(node, f03.Allocation))


def _behind_names(designator: Base) -> tuple[tuple[str, ...], f03.Name]:
    """:func:`_designator_path` of ``designator`` with the names of the ``ASSOCIATE`` constructs around it replaced
    by their selectors, and the name node of its root."""
    path = _designator_path(designator)
    root = walk(designator, f03.Name)[0]
    inside = designator
    for anc in _ancestors(designator):
        # The selectors of a construct are written in the names around it, so only its body sees its own.
        if isinstance(anc, f03.Associate_Construct) and inside is not anc.children[0]:
            for association in walk(anc.children[0], f03.Association):
                name, _, selector = association.children
                if name.string.lower() == path[0] and isinstance(selector, _DESIGNATORS):
                    path = (*_designator_path(selector), *path[1:])
                    root = walk(selector, f03.Name)[0]
                    break
        inside = anc
    return path, root


def _variable_path(designator: Base, alias_map: types.SPEC_TABLE) -> tuple | None:
    """``(declaring spec, component, ...)`` of ``designator``, seen through ``ASSOCIATE`` names. ``None`` if its
    root is no declared variable."""
    path, root = _behind_names(designator)
    loc = analysis.search_real_local_alias_spec(root, alias_map)
    if not loc or not isinstance(alias_map[loc], f03.Entity_Decl):
        return None
    return (analysis.ident_spec(alias_map[loc]), *path[1:])


def _procedure_stmts(callee: Base, alias_map: types.SPEC_TABLE) -> list[Base] | None:
    """Statements of the procedures that a call by ``callee`` may run, ``None`` when the source does not name them
    all: a type-bound, dummy or external procedure."""
    if not isinstance(callee, f03.Name):
        return None
    loc = analysis.search_real_local_alias_spec(callee, alias_map)
    stmt = alias_map[loc] if loc else None
    if isinstance(stmt, (f03.Function_Stmt, f03.Subroutine_Stmt)):
        return [stmt]
    if not isinstance(stmt, f03.Interface_Stmt):
        return None
    block = stmt.parent
    found = list(walk(block, (f03.Function_Stmt, f03.Subroutine_Stmt)))
    scope = analysis.find_scope_spec(block)
    for listed in walk(block, f03.Procedure_Stmt):
        for name in walk(listed, f03.Name):
            spec = analysis.search_real_local_alias_spec_from_spec((*scope, name.string), alias_map)
            if spec is None or not isinstance(alias_map[spec], (f03.Function_Stmt, f03.Subroutine_Stmt)):
                return None
            found.append(alias_map[spec])
    return found


def _is_pure(stmt: Base) -> bool:
    prefix = stmt.children[0]
    words = prefix.tofortran().upper().split() if prefix else []
    return "PURE" in words or ("ELEMENTAL" in words and "IMPURE" not in words)


class CalleeWrites(NamedTuple):
    """What procedures may write without getting it as an argument."""

    #: One of them is not known to be PURE.
    impure: bool
    #: The source of one of them is missing, so it may write any module or host variable.
    unknown: bool
    #: :func:`_variable_path` of everything the bodies in the source write.
    paths: list[tuple]


def _callee_writes(
    body: list[Base], associates: Collection[str], alias_map: types.SPEC_TABLE, elsewhere: Collection[types.SPEC]
) -> CalleeWrites:
    """:class:`CalleeWrites` of the procedures called in ``body`` and of those they call. ``elsewhere`` are the
    procedures whose body in the source is a stub."""
    pending = [callee for node in body for callee, _ in _calls(node, associates, alias_map)]
    seen: set[int] = set()
    impure = unknown = False
    paths: list[tuple] = []
    while pending:
        callee = pending.pop()
        stmts = _procedure_stmts(callee, alias_map)
        if stmts is None:
            if (
                isinstance(callee, f03.Name)
                and callee.string.lower() in _INTRINSIC_SUBROUTINES
                and analysis.search_real_local_alias_spec(callee, alias_map) is None
            ):
                continue
            impure = unknown = True
            continue
        for stmt in stmts:
            if _is_pure(stmt) or id(stmt) in seen:
                continue
            seen.add(id(stmt))
            impure = True
            unit = stmt.parent
            if not isinstance(unit, (f03.Function_Subprogram, f03.Subroutine_Subprogram)):
                unknown = True  # an interface body
                continue
            if analysis.ident_spec(stmt) in elsewhere:
                unknown = True
                continue
            execution = ast_utils.atmost_one(ast_utils.children_of_type(unit, f03.Execution_Part))
            if execution is None:
                continue
            local = {a.children[0].string.lower() for a in walk(execution, f03.Association)}
            written = [*_assigned_designators(execution), *_written_designators(execution, local, alias_map)]
            paths.extend(p for p in (_variable_path(d, alias_map) for d in written) if p is not None)
            # ``READ`` of a namelist writes the variables the group lists.
            unknown |= any(str(s.children[0]).upper() == "NML" for s in walk(execution, f03.Io_Control_Spec))
            pending.extend(c for c, _ in _calls(execution, local, alias_map))
    return CalleeWrites(impure, unknown, paths)


def _callee_may_write(node: Base, writes: CalleeWrites, scope: types.SPEC, alias_map: types.SPEC_TABLE) -> bool:
    """Whether a callee may change the variable that ``node`` reads in ``scope`` without getting it."""
    path = _variable_path(node, alias_map) if writes.impure else None
    if path is None:
        return False
    decl = alias_map[path[0]]
    # A callee can reach these through a pointer.
    if analysis.has_attr(decl, "TARGET") or analysis.has_attr(decl, "POINTER"):
        return True
    if writes.unknown and path[0][:-1] != scope:
        return True
    return any(path[: len(w)] == w[: len(path)] for w in writes.paths)


def _cannot_change(designator: Base, construct: Base, alias_map: types.SPEC_TABLE) -> bool:
    """Whether ``designator`` is rooted at a ``PARAMETER``, an ``INTENT(IN)`` dummy, or the variable of a ``DO``
    around ``construct``."""
    root = walk(designator, f03.Name)[0]
    for anc in _ancestors(construct):
        if isinstance(anc, BlockBase) and isinstance(anc.children[0], (f03.Nonlabel_Do_Stmt, f03.Label_Do_Stmt)):
            for control in walk(anc.children[0], f03.Loop_Control):
                if control.children[1] is not None and control.children[1][0].string.lower() == root.string.lower():
                    return True
    loc = analysis.search_real_local_alias_spec(root, alias_map)
    if not loc or not isinstance(alias_map[loc], f03.Entity_Decl):
        return False
    typ = analysis.find_type_of_entity(alias_map[loc], alias_map)
    return typ is not None and (typ.const or (typ.inp and not typ.out and not typ.pointer))


def _ancestors(node: Base) -> Iterator[Base]:
    while node.parent is not None:
        node = node.parent
        yield node


def _is_inquired(node: Base) -> bool:
    """Whether ``node`` is only the argument of an intrinsic in :data:`_INQUIRIES`."""
    return any(
        isinstance(a, f03.Intrinsic_Function_Reference) and a.children[0].string.lower() in _INQUIRIES
        for a in _ancestors(node)
    )


def _copy_changing_values(
    selectors: dict[str, Base],
    construct: Base,
    body: list[Base],
    alias_map: types.SPEC_TABLE,
    elsewhere: Collection[types.SPEC],
) -> list[f03.Assignment_Stmt]:
    """A selector's expression and subscripts are evaluated once, on entry to the construct. For each value they read
    that a call, ``READ``, ``ALLOCATE`` or ``STAT=`` in the body may change, declare a copy, make the selector read
    it, and return the assignments that fill the copies. A call of a procedure that is not PURE may change a module
    or host variable it does not get, unless the source shows that it does not.

    shortcut: defined operators, defined assignment, COMMON variables and the variables of a module without source
    are not looked at; add them when a program needs it.

    :raises NotImplementedError: the value is not a scalar of intrinsic type.
    """
    associates = {*selectors, *(a.children[0].string.lower() for node in body for a in walk(node, f03.Association))}
    changed = [n for node in body for n in _written_designators(node, associates, alias_map)]
    # An assignment through the name of a nested construct hides the variable from :func:`_check_selector_values`.
    changed += [
        d for node in body for d in _assigned_designators(node) if _behind_names(d)[0] != _resolved_path(d, selectors)
    ]
    written = [_behind_names(n)[0] for n in changed]
    writes = _callee_writes(body, associates, alias_map, elsewhere)
    if not written and not writes.impure:
        return []
    unit = utils.find_ancestor(construct, (f03.Function_Subprogram, f03.Subroutine_Subprogram, f03.Main_Program))
    assert unit is not None, f"ASSOCIATE outside a program unit: {construct.tofortran()}"
    scope = analysis.find_scope_spec(construct)
    taken = {n.string.lower() for n in walk(unit, f03.Name)}
    temps: dict[str, str] = {}
    declarations: list[str] = []
    copies: list[f03.Assignment_Stmt] = []
    for name, selector in selectors.items():
        tops = walk(selector, f03.Section_Subscript_List) if isinstance(selector, _DESIGNATORS) else [selector]
        for top in tops:
            replaced: set[int] = set()
            # An outer designator comes first, so ``idx(i)`` is copied whole when ``idx`` itself may change.
            for node in _read_nodes(top):
                if any(id(a) in replaced for a in _ancestors(node)) or _is_inquired(node):
                    continue
                read = _resolved_path(node, selectors)
                if not (
                    any(read[: len(w)] == w[: len(read)] for w in written)
                    or _callee_may_write(node, writes, scope, alias_map)
                ):
                    continue
                if _cannot_change(node, construct, alias_map):
                    continue
                text = node.tofortran()
                if text not in temps:
                    typ = analysis.find_type_dataref(node, scope, alias_map)
                    intrinsic = re.fullmatch(r"(INTEGER|REAL|COMPLEX|LOGICAL)(\d*)", typ.spec[-1])
                    if typ.shape or len(typ.spec) != 1 or not intrinsic:
                        raise NotImplementedError(
                            f"ASSOCIATE ({name} => {selector.tofortran()}): the construct may change `{text}`, which "
                            "the selector reads and which is no scalar of intrinsic type: copy it to a variable first"
                        )
                    stem = f"assoc_{read[-1]}"
                    temp, number = stem, 1
                    while temp in taken:
                        number += 1
                        temp = f"{stem}_{number}"
                    taken.add(temp)
                    temps[text] = temp
                    kind = f"({intrinsic[2]})" if intrinsic[2] else ""
                    declarations.append(f"{intrinsic[1]}{kind} :: {temp}")
                    copies.append(f03.Assignment_Stmt(f"{temp} = {text}"))
                copy = f03.Name(temps[text])
                utils.replace_node(node, copy)
                replaced.add(id(node))
    if declarations:
        spec_part = ast_utils.atmost_one(ast_utils.children_of_type(unit, f03.Specification_Part))
        if spec_part is None:
            spec_part = f03.Specification_Part(get_reader("\n".join(declarations)))
            utils.set_children(unit, (unit.children[0], spec_part, *unit.children[1:]))
        else:
            utils.append_children(spec_part, [f03.Type_Declaration_Stmt(d) for d in declarations])
    return copies


def _check_selector_values(selectors: dict[str, Base], body: list[Base]) -> None:
    """Substituting a selector evaluates its expression and subscripts at every use, so a body that assigns one of
    their variables is refused. Values that may change in other ways were copied by :func:`_copy_changing_values`."""
    written = [_designator_path(d) for node in body for d in _assigned_designators(node)]
    for name, selector in selectors.items():
        if isinstance(selector, _DESIGNATORS):
            read = [
                p
                for subs in walk(selector, f03.Section_Subscript_List)
                for p in map(_designator_path, _read_nodes(subs))
            ]
        else:
            read = [_designator_path(n) for n in _read_nodes(selector)]
        for r in read:
            for w in written:
                n = min(len(r), len(w))
                if r[:n] == w[:n]:
                    raise NotImplementedError(
                        f"ASSOCIATE ({name} => {selector.tofortran()}): the construct assigns `{'%'.join(w)}`, "
                        "which the selector reads"
                    )


def _section_lower_bound(
    selector: Base, subscripts: f03.Section_Subscript_List, dim: int, scope: types.SPEC, alias_map: types.SPEC_TABLE
) -> str:
    """Lower bound of dimension ``dim`` of the array that ``selector`` takes the section ``subscripts`` of."""
    array = selector.tofortran().removesuffix(f"({subscripts.tofortran()})")
    typ = analysis.find_type_dataref((f03.Data_Ref if "%" in array else f03.Name)(array), scope, alias_map)
    if dim < len(typ.shape) and not (typ.alloc or typ.pointer):
        bounds = typ.shape[dim]
        # ``n``, ``*`` and an assumed-shape ``:`` all start at 1.
        if bounds == ":" or ":" not in bounds:
            return "1"
    return f"lbound({array}, {dim + 1})"


def _compose_section(
    selector: Base,
    subscripts: f03.Section_Subscript_List,
    use: f03.Section_Subscript_List,
    scope: types.SPEC,
    alias_map: types.SPEC_TABLE,
) -> None:
    """Turn ``subscripts`` (the sectioned dimensions of ``selector``) into the elements that ``use`` picks from
    that section. The section is numbered from 1, in steps of the selector's stride."""
    # Fixed-index dims (the ``1`` in ``s%sides(:, 1)``) stay. Each use subscript maps onto the next triplet.
    triplets = [i for i, a in enumerate(subscripts.children) if isinstance(a, f03.Subscript_Triplet)]
    assert len(triplets) == len(use.children), (
        f"ASSOCIATE selector sections {len(triplets)} dimension(s) but the use indexes {len(use.children)}"
    )
    # Read the selector's text before any of its subscripts is replaced.
    bounds = {
        i: subscripts.children[i].children[0].tostr()
        if subscripts.children[i].children[0]
        else _section_lower_bound(selector, subscripts, i, scope, alias_map)
        for i in triplets
    }
    for i, index in zip(triplets, use.children, strict=True):
        low, high, stride = (x.tostr() if x else "" for x in subscripts.children[i].children)
        first = bounds[i]

        def _element(n: str, first: str = first, stride: str = stride) -> str:
            if stride:
                return f"{first} + (({n}) - 1) * ({stride})"
            return n if first == "1" else f"{first} + ({n}) - 1"

        if not isinstance(index, f03.Subscript_Triplet):
            utils.replace_node(subscripts.children[i], f03.Expr(_element(index.tostr())))
            continue
        if index.children[2] is not None:
            raise NotImplementedError("Combining strides of f03.Subscript_Triplet not yet supported.")
        if index.children[0] is not None:
            low = _element(index.children[0].tostr())
        if index.children[1] is not None:
            high = _element(index.children[1].tostr())
        utils.replace_node(subscripts.children[i], f03.Subscript_Triplet(f"{low}:{high}:{stride}"))


def _substitute_subscripted(
    pr: f03.Part_Ref, selector: Base, written: Base, scope: types.SPEC, alias_map: types.SPEC_TABLE
) -> Base:
    """The reference that ``pr``, an ``ASSOCIATE`` name with subscripts, stands for. ``written`` is its selector as
    the source wrote it, ``selector`` the node that stands for it."""
    root, subsc = pr.children
    if not isinstance(selector, _DESIGNATORS):
        raise NotImplementedError(
            f"ASSOCIATE: `{root.string}` names an expression and is subscripted, "
            f"assign `{written.tofortran()}` to a variable instead"
        )
    repl = type(selector)(selector.tofortran())
    if isinstance(subsc, f03.Section_Subscript_List) and isinstance(repl, (f03.Data_Ref, f03.Part_Ref)):
        access = repl
        while isinstance(access, (f03.Data_Ref, f03.Part_Ref)):
            access = access.children[-1]
        if isinstance(access, f03.Section_Subscript_List):
            _compose_section(repl, access, subsc, scope, alias_map)
            return repl
    if isinstance(repl, f03.Data_Ref) and isinstance(repl.children[-1], f03.Name):
        # ``v => s%arr``: the subscripts belong to the last part of the selector.
        *head, last = repl.children
        part = f03.Part_Ref(f"{last.tofortran()}(1)")
        utils.set_children(part, (last, subsc))
        utils.set_children(repl, (*head, part))
        return repl
    utils.set_children(pr, (repl, subsc))
    return pr


def deconstruct_associations(ast: f03.Program, elsewhere: Collection[types.SPEC] = ()) -> f03.Program:
    """Eliminates `ASSOCIATE` constructs (`ASSOCIATE (x => a%b(i)%c)`) by substituting
    the alias with a copy of its target expression everywhere in the block.

    :param ast: program, modified in place.
    :param elsewhere: procedures whose body was removed and is linked from elsewhere.
    :return: ``ast``.
    """
    alias_map = analysis.alias_specs(ast)
    for assoc in walk(ast, f03.Associate_Construct):
        # TODO: Add ref.
        stmt, rest, _ = assoc.children[0], assoc.children[1:-1], assoc.children[-1]
        # TODO: Add ref.
        _kw, assoc_list = stmt.children[0], stmt.children[1:]
        if not assoc_list:
            continue
        scope = analysis.find_scope_spec(assoc)

        # Keep track of what to replace in the local scope.
        selectors: dict[str, Base] = {}
        for al in assoc_list:
            for a in al.children:
                # TODO: Add ref.
                src, _, tgt = a.children
                selectors[src.string] = tgt
        copies = _copy_changing_values(
            {name.lower(): tgt for name, tgt in selectors.items()}, assoc, rest, alias_map, elsewhere
        )
        local_map = {
            name: tgt if isinstance(tgt, _DESIGNATORS) else f03.Parenthesis(f"({tgt.tofortran()})")
            for name, tgt in selectors.items()
        }

        for node in rest:
            # Replace the data-ref roots as appropriate, ``v%x`` and ``v(i)%x``.
            for dr in walk(node, f03.Data_Ref):
                # TODO: Add ref.
                root, dr_rest = dr.children[0], dr.children[1:]
                name = root.children[0] if isinstance(root, f03.Part_Ref) else root
                if name.string not in local_map:
                    continue
                selector = local_map[name.string]
                if isinstance(root, f03.Part_Ref):
                    repl = _substitute_subscripted(root, selector, selectors[name.string], scope, alias_map)
                elif isinstance(selector, _DESIGNATORS):
                    repl = type(selector)(selector.tofortran())
                else:
                    raise NotImplementedError(
                        f"ASSOCIATE: `{name.string}` names an expression and has a component taken, "
                        f"assign `{selectors[name.string].tofortran()}` to a variable instead"
                    )
                parts = repl.children if isinstance(repl, f03.Data_Ref) else (repl,)
                utils.set_children(dr, (*parts, *dr_rest))
            # Replace the part-ref roots as appropriate.
            for pr in walk(node, f03.Part_Ref):
                if isinstance(pr.parent, (f03.Data_Ref, f03.Part_Ref)):
                    continue
                # TODO: Add ref.
                root = pr.children[0]
                if root.string in local_map:
                    repl = _substitute_subscripted(pr, local_map[root.string], selectors[root.string], scope, alias_map)
                    if repl is not pr:
                        utils.replace_node(pr, repl)
            # Replace all the other names.
            for nm in walk(node, f03.Name):
                # TODO: This is hacky and can backfire if `nm` is not a standalone identifier.
                par = nm.parent
                # Avoid data refs as we have just processed them.
                if isinstance(par, (f03.Data_Ref, f03.Part_Ref)):
                    continue
                if nm.string not in local_map:
                    continue
                utils.replace_node(nm, utils.copy_fparser_node(local_map[nm.string]))
        _check_selector_values(selectors, rest)
        utils.replace_node(assoc, [*copies, *rest])

    return ast


def deconstruct_statement_functions(ast: f03.Program) -> f03.Program:
    """Transforms single-line statement functions (`f(x) = x * x`) into full
    internal/module functions. Outer-scope variables used in the body are
    "carried over" as extra arguments, threaded through at all call sites."""
    alias_map = analysis.alias_specs(ast)
    all_stmt_fns: set[types.SPEC] = {
        (*analysis.find_scope_spec(sf), sf.children[0].string) for sf in walk(ast, f03.Stmt_Function_Stmt)
    }

    for sf in walk(ast, f03.Stmt_Function_Stmt):
        scope_spec = analysis.find_scope_spec(sf)
        fn, args, expr = sf.children
        if args:
            args = args.children

        def _get_typ(var: f03.Name) -> Base:
            _spec = (*scope_spec, var.string)
            _decl = alias_map[_spec]
            assert isinstance(_decl, f03.Entity_Decl)
            _tdecl = _decl.parent.parent
            _typ, _, _ = _tdecl.children
            return _typ

        ret_typ = _get_typ(fn)
        arg_typs = tuple(_get_typ(a) for a in args)
        dummy_args = [a.string for a in args]

        arg_decls = [f"{t}, intent(in) :: {a}" for t, a in zip(arg_typs, args, strict=False)]
        carryovers = []
        for nm in walk(expr, f03.Name):
            if nm.string in dummy_args:
                continue
            spec = (*scope_spec, nm.string)
            if spec not in alias_map:
                continue
            decl = alias_map[spec]
            if not isinstance(decl, f03.Entity_Decl):
                continue
            entity_type = analysis.find_type_of_entity(decl, alias_map)
            assert entity_type is not None, f"cannot determine the type of `{decl}`"
            # A PARAMETER (kind param like JPRL, or a physical const) is host-associated into
            # the new function, never a runtime dummy -- a kind specifier MUST be a constant,
            # so carrying it as an INTEGER dummy would produce an invalid REAL(KIND=<dummy>).
            if entity_type.const:
                continue
            tdecl = decl.parent.parent
            typ, _, _ = tdecl.children
            shape_str = f"({','.join(entity_type.shape)})" if entity_type.shape else ""
            if spec not in all_stmt_fns and nm.string not in carryovers:
                carryovers.append(nm.string)
                arg_decls.append(f"{typ}, intent(in) :: {nm}{shape_str}")

        dummy_args_str = ",".join(dummy_args + carryovers)
        arg_decls_str = "\n".join(arg_decls)
        nufn = f"""
{ret_typ} function {fn}({dummy_args_str})
  implicit none
  {arg_decls_str}
  {fn} = {expr}
end function {fn}
"""
        sp = sf.parent
        assert isinstance(sp, f03.Specification_Part)
        box = sp.parent

        # Fix the arguments on the call-sites.
        for fcall in walk(box, (f03.Call_Stmt, f03.Function_Reference, f03.Part_Ref, f03.Structure_Constructor)):
            tfn, targs = fcall.children
            tfnloc = analysis.search_real_local_alias_spec(tfn, alias_map)
            if tfnloc != (*scope_spec, fn.string):
                continue
            nufcall = f03.Function_Reference(fcall.tofortran())
            tfn, targs = nufcall.children
            targs = targs.children if targs else []
            targs = [t.string for t in targs]
            targs.extend(carryovers)
            targs = ",".join(targs)
            nufcall = f03.Function_Reference(f"{tfn}({targs})")
            utils.replace_node(fcall, nufcall)

        intsp = ast_utils.atmost_one(
            ast_utils.children_of_type(box, (f03.Internal_Subprogram_Part, f03.Module_Subprogram_Part))
        )
        if intsp:
            utils.append_children(intsp, f03.Function_Subprogram(get_reader(nufn)))
        else:
            if isinstance(box, f03.Module):
                intsp = f03.Module_Subprogram_Part(get_reader(f"contains\n{nufn}".strip()))
            else:
                intsp = f03.Internal_Subprogram_Part(get_reader(f"contains\n{nufn}".strip()))
            endbox = box.children[-1]
            utils.replace_node(endbox, (intsp, endbox))

        ret_decl = alias_map[(*scope_spec, fn.string)]
        ret_declist = ret_decl.parent
        utils.remove_children(ret_declist, ret_decl)
        if not ret_declist.children:
            utils.remove_self(ret_declist.parent)
        utils.remove_self(sf)

    return ast


_DO_CONSTRUCTS = (f03.Block_Label_Do_Construct, f03.Block_Nonlabel_Do_Construct)


def _move_labels_onto_continues(scope: Base) -> None:
    """Give every ``GOTO`` target of ``scope`` a ``CONTINUE`` to carry its label, and end every labelled
    ``DO`` with one, so that guarding the loop body cannot move the loop's last statement."""
    targets = {g.children[0].string for g in walk(scope, f03.Goto_Stmt)}
    if not targets:
        return
    do_ends = {str(d.children[1]) for d in walk(scope, f03.Label_Do_Stmt)}
    for node in walk(scope, Base):
        if isinstance(node, (f03.Continue_Stmt, f03.Format_Stmt)) or isinstance(node.parent, f03.If_Stmt):
            continue
        if not node.item or node.item.label is None:
            continue
        label = str(node.item.label)
        ends_do = label in do_ends and not isinstance(node, f03.EndStmtBase)
        if not ends_do and label not in targets:
            continue
        if ends_do and label in targets:
            raise NotImplementedError(
                f"GOTO {label}: the target ends a labelled DO and is not a CONTINUE, end the loop with `{label} CONTINUE`"
            )
        cont = f03.Continue_Stmt("CONTINUE")
        cont.item = node.item
        node.item = None
        if ends_do:
            utils.replace_node(node, (node, cont))
        elif isinstance(node, (f03.If_Then_Stmt, f03.Nonlabel_Do_Stmt, f03.Label_Do_Stmt)):
            node_pos = ast_utils.singular(iter([i for i, x in enumerate(node.parent.children) if x is node]))
            assert node_pos == 0
            utils.replace_node(node.parent, (cont, node.parent))
        else:
            utils.replace_node(node, (cont, node))


def deconstruct_goto_statements(ast: f03.Program) -> f03.Program:
    """Converts `GOTO`s into structured `IF`/`DO WHILE` constructs, classifying each
    as forward/backward and deconstructing with the matching helper.

    Ordering matters: all backward `GOTO`s must be deconstructed before forward ones,
    and in descending line-number order (each adds a `DO WHILE` that must nest correctly).
    Only `GOTO`s in the subtree from the target's parent are supported.
    TODO: complex nesting."""
    for scope_ast in walk(ast, (f03.Function_Subprogram, f03.Subroutine_Subprogram)):
        _move_labels_onto_continues(scope_ast)

    # Process one subprogram at a time; all its GOTOs are deconstructed before moving to the next.
    for scope_ast in walk(ast, Union[f03.Function_Subprogram, f03.Subroutine_Subprogram]):
        # Each entry: (ancestor_subroutine, goto_node, target_node).
        forward_gotos = []
        backward_gotos = []

        # Resolve each GOTO's target, then classify forward vs backward.
        for goto in walk(scope_ast, f03.Goto_Stmt):
            (label,) = goto.children
            label = label.string

            # Walk up to the enclosing subprogram (subroutines can nest) then search its scope for the target.
            ancestor = goto.parent
            while ancestor and not isinstance(ancestor, (f03.Function_Subprogram, f03.Subroutine_Subprogram)):
                ancestor = ancestor.parent
            assert ancestor, f"Ancestor not found for GOTO {goto.item}."
            ancestor_subroutine = ancestor

            target = None
            for cont_node in walk(ancestor_subroutine, f03.Continue_Stmt):
                if str(cont_node.item.label) == label:
                    assert target is None, (
                        f"Multiple instances of label {label} found in subroutine/function {ancestor_subroutine.content[0].items[1]}. Expected each label to be unique."
                    )
                    target = cont_node
            assert target, f"Target of GOTO {goto.item} not found in scope of its parent Subroutine/Function."

            # Check that `GOTO` is in subtree from parent of `CONTINUE`.
            goto_in_parent_ast = utils.lineage(target.parent, goto) is not None
            if not goto_in_parent_ast:
                raise NotImplementedError("Only GOTOs in the subtree from parent of target are supported.")

            # NOTE: if CONTINUE came from a non-continue label, it's prepended into the original
            # node -- GOTO would then need to be in the subtree from CONTINUE's *grandparent*.

            # Forward vs backward: whichever of goto/target is hit first in a DFS walk.
            for node in walk(ancestor_subroutine, Base):
                if node is target:
                    backward_gotos.append((ancestor_subroutine, goto, target))
                    break
                if node is goto:
                    forward_gotos.append((ancestor_subroutine, goto, target))
                    break

        # Reverse (not sort by line number: `goto.item.span[0]` is missing on some Goto_Stmt
        # nodes) -- DFS append order already matches descending GOTO line number.
        backward_gotos.reverse()

        for ancestor_subroutine, goto, target in backward_gotos:
            ancestor_subroutine = deconstruct_backward_goto_statements(ancestor_subroutine, goto, target)

        for ancestor_subroutine, goto, target in forward_gotos:
            ancestor_subroutine = deconstruct_forward_goto_statements(ancestor_subroutine, goto, target)

    return ast


def deconstruct_forward_goto_statements(
    ancestor_subroutine: Union[f03.Function_Subprogram, f03.Subroutine_Subprogram],
    goto: f03.Goto_Stmt,
    target: f03.Continue_Stmt,
) -> Union[f03.Function_Subprogram, f03.Subroutine_Subprogram]:
    """
    Replaces forward-facing `GOTO` statements (i.e. forward jumps) with structured control flow by
    introducing boolean flag variables.

    Current implementation:
    - A boolean variable (e.g., `goto_10`) is created for each `GOTO`, and initialized to `.false.` .
    - The `GOTO` is replaced by an assignment setting the flag to `.true.`.
    - The AST is traversed upwards from the replaced `GOTO` to the parent containing the target `CONTINUE`,
      adding conditional execution/exits to code between `GOTO` and `CONTINUE` for the following cases:
      + If parent is a loop construct and does not contain target `CONTINUE`, add a conditional `EXIT` that
        executes if flag is `.true.`.
      + Otherwise, conditional execution is added to succeeding code until `CONTINUE` statement, to execute
        only if flag is `.false.`.

    NOTE: Only `GOTO`s in the subtree from parent of `CONTINUE` are currently implemented.

    :param ancestor_subroutine: The subroutine or function AST containing `GOTO` and target.
    :param goto: `GOTO` statement node.
    :param target: 'CONTINUE` statement node that is target of `GOTO`.
    :return: The modified subroutine/function containing deconstructed `GOTO`-target.
    """
    exec_part = ast_utils.singular(ast_utils.children_of_type(ancestor_subroutine, f03.Execution_Part))
    spec_part = ast_utils.singular(ast_utils.children_of_type(ancestor_subroutine, f03.Specification_Part))
    label = target.item.label
    goto_var = f"goto_{label}"  # Only label used for readability. TODO: Can include COUNTER

    # Check whether target has been deconstructed before. If not, perform deconstruction.
    if not _declares(spec_part, goto_var):
        # Add boolean flag `goto_{label}` to scope.
        utils.append_children(spec_part, f03.Type_Declaration_Stmt(f"LOGICAL :: {goto_var}"))
        utils.prepend_children(exec_part, f03.Assignment_Stmt(f"{goto_var} = .false."))  # initialize flag

        # Unset flag after `CONTINUE`
        utils.replace_node(target, (target, f03.Assignment_Stmt(f"{goto_var} = .false.")))

    # Replace `GOTO` with assignement of flag to .true.
    goto_replacement = f03.Assignment_Stmt(f"{goto_var} = .true.")
    utils.replace_node(goto, goto_replacement)
    goto = goto_replacement

    # Transform ancestors of `GOTO`. We traverse up the AST, from `goto.parent` to `target.parent`.
    child_w_goto = goto
    par = child_w_goto.parent

    goto_lineage = utils.lineage(target.parent, goto)
    assert goto_lineage is not None, f"`{goto}` is not inside `{target.parent}`"
    for _n in range(len(goto_lineage) - 1):
        # determine position of `GOTO`/ancestor of `GOTO`, and `CONTINUE` (if applicable)
        child_pos = ast_utils.singular(iter([i for i, x in enumerate(par.children) if x is child_w_goto]))
        target_pos = (
            ast_utils.singular(iter([i for i, x in enumerate(par.children) if x is target]))
            if par is target.parent
            else None
        )

        if isinstance(par, (f03.Block_Label_Do_Construct, f03.Block_Nonlabel_Do_Construct)) and (
            par is not target.parent
        ):
            # if EXIT has been previously added, break loop
            if (
                (len(par.children) > (child_pos + 1))
                and isinstance(par.children[child_pos + 1], f03.If_Stmt)
                and (f"IF ({goto_var}) EXIT" in par.children[child_pos + 1].tostr())
            ):
                break

            # otherwise, insert conditional EXIT after child with goto
            utils.replace_node(child_w_goto, (child_w_goto, f03.If_Stmt(f"IF ( {goto_var} ) EXIT")))

        else:
            # For operations between (1) `GOTO` and end of parent block, (2) an ancestor of `GOTO` and `CONTINUE`, or (3) `GOTO` and `CONTINUE`,
            # Wrap these operations in a new `IF` condition that executes if flag is not set (`.not. goto_{label}`).
            cond_str = f".not. {goto_var}"
            add_condition_to_node_execution(cond_str, par.children[child_pos + 1 : target_pos])

        child_w_goto = par
        par = child_w_goto.parent

    return ancestor_subroutine


def deconstruct_backward_goto_statements(
    ancestor_subroutine: Union[f03.Function_Subprogram, f03.Subroutine_Subprogram],
    goto: f03.Goto_Stmt,
    target: f03.Continue_Stmt,
) -> Union[f03.Function_Subprogram, f03.Subroutine_Subprogram]:
    """
    Replaces backward-facing `GOTO` statements (i.e. forward jumps) with `DO WHILE` loop and structured
    control flow with an introduced boolean flag variables.

    If backward `GOTO` is already in a `DO WHILE` block implemented for the same target `CONTINUE`, the
    existing `DO WHILE` and boolean flag is reused.

    Current implementation:
    - If not existing, a boolean flag (e.g., `goto_10`) is created for each `CONTINUE`.
    - If not existing, the `CONTINUE` is replaced with a statement setting boolean flag to `.true.`.
    - If not existing, the code between `CONTINUE` and the last `GOTO` targeting it (highest line number)
      is wrapped in a `DO WHILE` block, which executes when the flag is `.true.`. Upon entry to the loop
      block, the flag is set to `.false.`.
    - The `GOTO` is replaced by an assignment setting the flag to `.true.`.
    - The AST is traversed upwards from the replaced `GOTO` to the added `DO WHILE`, adding conditional
      execution/exits to the succeeding code after the `GOTO` (similar to foward `GOTO`s):
      + If parent is a loop construct that is NOT the added `DO WHILE`, add a conditional `EXIT` that
        executes if flag is `.true.`.
      + Otherwise, conditional execution is added to succeeding code to execute if flag is `.false.`.

    NOTE: Only `GOTO`s in the subtree from parent of `CONTINUE` are currently implemented.

    :param ancestor_subroutine: The subroutine or function AST containing `GOTO` and target.
    :param goto: `GOTO` statement node.
    :param target: 'CONTINUE` statement node that is target of `GOTO`.
    :return: The modified subroutine/function containing deconstructed `GOTO`-target.
    """
    spec_part = ast_utils.singular(ast_utils.children_of_type(ancestor_subroutine, f03.Specification_Part))
    label = target.item.label
    goto_var = f"goto_{label}"  # Only label used for readability. TODO: Can include COUNTER

    # Check whether target has already been deconstructed into DO WHILE loop. If not, perform deconstruction.
    if not _declares(spec_part, goto_var):
        # Add boolean flag `goto_{label}` to scope.
        utils.append_children(spec_part, f03.Type_Declaration_Stmt(f"LOGICAL :: {goto_var}"))

        # Find ancestor of GOTO at the same tree depth as `CONTINUE`
        anc = goto
        while anc.parent and (anc.parent is not target.parent):
            anc = anc.parent
        assert anc.parent is target.parent

        target_pos = ast_utils.singular(iter([i for i, x in enumerate(target.parent.children) if x is target]))
        anc_pos = ast_utils.singular(iter([i for i, x in enumerate(anc.parent.children) if x is anc]))
        children_to_wrap = target.parent.children[target_pos + 1 : anc_pos + 1]
        jumps = _carry_jumps_past_the_wrapper(spec_part, children_to_wrap, goto_var)

        # Wrap blocks between `CONTINUE` and `GOTO` in loop
        do_while_constr_buffer = StringIO(f"DO WHILE ({goto_var})\n {goto_var} = .false.\n CALL x\nEND DO")
        do_while_constr_reader = FortranReaderBase(
            do_while_constr_buffer, mode=FortranFormat(True, False), ignore_comments=True
        )
        do_while_constr = f03.Block_Nonlabel_Do_Construct(do_while_constr_reader)
        utils.remove_children(target.parent, children_to_wrap)
        utils.replace_node(ast_utils.singular(nm for nm in walk(do_while_constr, f03.Call_Stmt)), children_to_wrap)
        utils.replace_node(target, (target, do_while_constr))
        if jumps:
            after = [f03.If_Stmt(f"IF ({flag}) {keyword}") for flag, keyword in jumps]
            utils.replace_node(do_while_constr, (do_while_constr, *after))

        # Set flag to .true. before loop.
        resets = [f03.Assignment_Stmt(f"{flag} = .false.") for flag, _ in jumps]
        utils.replace_node(target, (target, *resets, f03.Assignment_Stmt(f"{goto_var} = .true.")))

    # Replace `GOTO` with assignement of flag to .true.
    goto_replacement = f03.Assignment_Stmt(f"{goto_var} = .true.")
    utils.replace_node(goto, goto_replacement)
    goto = goto_replacement

    # Transform ancestors of `GOTO`. We traverse up the AST, from `goto.parent` to `DO WHILE` wrapper.
    child_w_goto = goto
    par = child_w_goto.parent

    goto_lineage = utils.lineage(target.parent, goto)
    assert goto_lineage is not None, f"`{goto}` is not inside `{target.parent}`"
    for _n in range(len(goto_lineage) - 2):
        # determine position of `GOTO`/ancestor of `GOTO`
        child_pos = ast_utils.singular(iter([i for i, x in enumerate(par.children) if x is child_w_goto]))

        if isinstance(par, f03.Block_Nonlabel_Do_Construct) and (f"DO WHILE ({goto_var})" in par.content[0].tostr()):
            # If parent is the `DO WHILE` wrapper we created, no action needed and deconstruction is complete.
            break

        if isinstance(par, (f03.Block_Label_Do_Construct, f03.Block_Nonlabel_Do_Construct)):
            # if EXIT has been previously added, break loop
            if (
                (len(par.children) > (child_pos + 1))
                and isinstance(par.children[child_pos + 1], f03.If_Stmt)
                and (f"IF ({goto_var}) EXIT" in par.children[child_pos + 1].tostr())
            ):
                break

            # otherwise, insert conditional EXIT after child with goto
            utils.replace_node(child_w_goto, (child_w_goto, f03.If_Stmt(f"IF ( {goto_var} ) EXIT")))

        else:
            # For operations between (1) `GOTO` and end of parent block, (2) an ancestor of `GOTO` and `CONTINUE`, or (3) `GOTO` and `CONTINUE`,
            # Wrap these operations in a new `IF` condition that executes if flag is not set (`.not. goto_{label}`).
            cond_str = f".not. {goto_var}"
            add_condition_to_node_execution(cond_str, par.children[child_pos + 1 :])

        child_w_goto = par
        par = child_w_goto.parent

    return ancestor_subroutine


def _declares(spec_part: f03.Specification_Part, name: str) -> bool:
    """Whether ``spec_part`` already declares the flag ``name``."""
    return any(n.string == name for n in walk(spec_part, f03.Name))


def _carry_jumps_past_the_wrapper(
    spec_part: f03.Specification_Part, wrapped: list[Base], goto_var: str
) -> list[tuple[str, str]]:
    """An ``EXIT`` or ``CYCLE`` without a construct name means the loop around it, which a new ``DO WHILE``
    around ``wrapped`` would capture. Each such statement sets a flag and leaves the ``DO WHILE`` instead.

    :return: ``(flag, statement)`` pairs for the caller to act on after the ``DO WHILE``.
    """
    inner = {id(loop) for node in wrapped for loop in walk(node, _DO_CONSTRUCTS)}
    found: dict[str, str] = {}
    for node in wrapped:
        for jump in walk(node, (f03.Exit_Stmt, f03.Cycle_Stmt)):
            if jump.children[1] is not None or id(utils.find_ancestor(jump, _DO_CONSTRUCTS)) in inner:
                continue
            keyword = "EXIT" if isinstance(jump, f03.Exit_Stmt) else "CYCLE"
            flag = f"{goto_var}_{keyword.lower()}"
            if flag not in found:
                found[flag] = keyword
                utils.append_children(spec_part, f03.Type_Declaration_Stmt(f"LOGICAL :: {flag}"))
            leave = (f03.Assignment_Stmt(f"{flag} = .true."), f03.Exit_Stmt("EXIT"))
            if not isinstance(jump.parent, f03.If_Stmt):
                utils.replace_node(jump, leave)
                continue
            cond = jump.parent.children[0].tofortran()
            construct = f03.If_Construct(
                FortranReaderBase(
                    StringIO(f"IF ({cond}) THEN\n CALL x\nEND IF"),
                    mode=FortranFormat(True, False),
                    ignore_comments=True,
                )
            )
            utils.replace_node(jump.parent, construct)
            utils.replace_node(ast_utils.singular(iter(walk(construct, f03.Call_Stmt))), leave)
    return list(found.items())


def add_condition_to_node_execution(
    cond: Union[str, UnaryOpBase, BinaryOpBase], nodes: Union[Base, list[Base]]
) -> None:
    """
    Adds a condition to the execution of given nodes. Nodes are executed only if condition is evaluated
    as `.true.`.

    :param cond: The condition (logical expression) to add.
    :param nodes: Node or list of nodes to add conditional execution.
    """
    if isinstance(cond, (UnaryOpBase, BinaryOpBase)):
        cond = cond.tostr()

    if isinstance(nodes, Base):
        nodes = [nodes]

    for node in nodes:
        if isinstance(node, (f03.Continue_Stmt, f03.Case_Stmt, f03.EndStmtBase)):
            # Continue statements are no-op, but they may have label attached, so we leave them be.
            # A CASE line is no statement to guard, the statements under it are.
            continue
        if isinstance(node, (f03.If_Stmt, f03.Else_If_Stmt)):
            # We merge the condition with existing if.
            own_cond = node.children[0]
            own = own_cond.tostr()
            if re.search(rf"{re.escape(cond)}(?!\w)", own):
                continue
            # ``.or.``, ``.eqv.``, ``.neqv.`` and defined operators bind weaker than the ``.and.`` that joins the guard.
            if isinstance(own_cond, (f03.Equiv_Operand, f03.Level_5_Expr, f03.Expr)):
                own = f"({own})"
            new_cond = f03.Expr(f"{cond} .and. {own}")
            utils.replace_node(own_cond, new_cond)
        elif isinstance(node, f03.Else_Stmt):
            new_else = f03.Else_If_Stmt(f"else if ({cond}) then")
            utils.replace_node(node, new_else)
        elif isinstance(
            node, (f03.If_Construct, f03.Block_Label_Do_Construct, f03.Block_Nonlabel_Do_Construct, f03.Case_Construct)
        ):
            # Wrap block in `If_Construct`
            if_constr_buffer = StringIO(f"IF ({cond}) THEN\n CALL x\nEND IF")
            if_constr_reader = FortranReaderBase(
                if_constr_buffer, mode=FortranFormat(True, False), ignore_comments=True
            )
            if_constr = f03.If_Construct(if_constr_reader)
            utils.replace_node(node, if_constr)
            utils.replace_node(ast_utils.singular(nm for nm in walk(if_constr, f03.Call_Stmt)), node)
        else:
            assert not isinstance(node, BlockBase), "Encountered an unexpected BlockBase instance."
            new_if = f03.If_Stmt(f"if ({cond}) call x")
            utils.replace_node(node, new_if)
            utils.replace_node(ast_utils.singular(nm for nm in walk(new_if, f03.Call_Stmt)), node)


def coalesce_split_specification_parts(ast: f03.Program) -> f03.Program:
    """Merge a scope's specification / execution parts when fparser split them.

    fparser starts a fresh ``Specification_Part`` whenever a declaration
    follows an executable statement -- the ECMWF ``fcttre.func.h`` /
    ``fccld.func.h`` idiom that interleaves statement functions with type
    declarations (``REAL :: FOEEW`` then ``FOEEW(PTARE) = ...`` then another
    ``REAL :: ...``).  The result is a ``Spec, Exec, Spec, Exec`` sequence, but
    the rest of the desugaring pipeline assumes at most one of each
    (``atmost_one`` / ``singular`` over ``Specification_Part`` /
    ``Execution_Part``; the first such site,
    ``deconstruct_external_statements``, otherwise raises an
    "at most 1 item" assertion).

    Fold every scope back to a single specification part (declarations carry no
    runtime order, so concatenating them is safe) and a single execution part
    (statement order preserved by concatenating in document order).  A
    declaration hoisted ahead of executable statements it textually followed
    still precedes every use of the declared name, so semantics are unchanged.
    Runs before any pass that queries these parts.
    """
    for scope in walk(ast, (f03.Subroutine_Subprogram, f03.Function_Subprogram, f03.Main_Program)):
        for part_type in (f03.Specification_Part, f03.Execution_Part):
            parts = list(ast_utils.children_of_type(scope, part_type))
            if len(parts) <= 1:
                continue
            head = parts[0]
            for extra in parts[1:]:
                utils.append_children(head, list(extra.children))
                utils.remove_self(extra)
    return ast


def deconstruct_external_statements(ast: f03.Program) -> f03.Program:
    """
    Attemps to convert `EXTERNAL` statements to `USE` statements.
    Raises warning if target module/subroutine/function is not found in program. In this case, the target
    likely requires a library node that should be created separately.

    If target subroutine/function is in the program but not contained in a module, the subroutine/function
    is wrapped in a new module with similar name (e.g. `foo_module`).

    :param ast: The Fortran AST to modify.
    :return: The modified Fortran AST.
    """
    # Build a dictionary of subprogram name to subprogram node
    subprograms_wo_modules: dict[str, Union[f03.Function_Subprogram, f03.Subroutine_Subprogram]] = {}
    # Build a dictionary of subprogram name to module
    new_modules_name_map: dict[str, str] = {}
    # Keep track of functions/subroutines with unsupported features. Raise error only if `EXTERNAL` references them.
    not_supported: list[str] = []

    # (1) Populate subprograms_wo_modules
    for node in walk(ast, (f03.Function_Stmt, f03.Subroutine_Stmt)):
        subprog_name = node.items[1].tostr()
        subprogram = node.parent

        # Check whether already in Module. If yes, do nothing and continue to next subprogram.
        anc = subprogram
        while anc and not isinstance(anc, f03.Module):
            anc = anc.parent
        if isinstance(anc, f03.Module):
            continue

        # TODO: Check Fortran standard on referencing subroutines/functions contained inside other subroutine/function.
        # Only Function_Subprogram and Subroutine_Subprogram supported for now (not yet: Subroutine_Body, Function_Body). Raise exception later if referenced by `EXTERNAL`.
        if not isinstance(subprogram, (f03.Function_Subprogram, f03.Subroutine_Subprogram)):
            not_supported.append(subprog_name)

        # NOT supported: multiple subprograms with same name.
        # TODO: Support same names according to scope.
        if subprog_name in subprograms_wo_modules:
            not_supported.append(subprog_name)

        subprograms_wo_modules[subprog_name] = subprogram

    # (2) Create new modules for subprograms referenced by `EXTERNAL` statements.
    for node in walk(ast, (f03.External_Stmt, f03.Type_Declaration_Stmt)):
        # Get external subprogram names ( EXTERNAL :: [ ext_subprogram_names:list ] )
        if isinstance(node, f03.External_Stmt):
            ext_subprogram_names = node.children[1].children
        else:  # f03.Type_Declaration_Stmt
            attr_spec_list = ast_utils.atmost_one(ast_utils.children_of_type(node, f08.Attr_Spec_List))
            if attr_spec_list and ("EXTERNAL" in attr_spec_list.tostr()):
                entity_decl_list = ast_utils.singular(ast_utils.children_of_type(node, f03.Entity_Decl_List))
                ext_subprogram_names = entity_decl_list.children
            else:
                continue

        # Process each external reference
        for name_node in ext_subprogram_names:
            name_str = name_node.tostr()

            if name_str in new_modules_name_map:
                continue

            if name_str in not_supported:
                raise NotImplementedError(
                    f"Function/subroutine with name {name_str} referenced in EXTERNAL statement, but not yet supported. Possible causes: (1) name shared by several functions, (2) Subroutine_Body not in Module."
                )

            # If subprogram not in parsed code, a warning is raised for now. These may be calls to library nodes, to be added later.
            if name_str not in subprograms_wo_modules:
                warnings.warn(
                    f"Unresolved `EXTERNAL` reference: {name_str} (subprogram not found in parsed code)", stacklevel=2
                )
                continue

            # Wrap in module (default name: {name_str}_module)
            module_new_buffer = StringIO(f"""
                MODULE {name_str}_module
                IMPLICIT NONE
                CONTAINS
                {subprograms_wo_modules[name_str].tostr()}
                END MODULE {name_str}_module
            """)
            module_new_reader = FortranReaderBase(
                module_new_buffer, mode=FortranFormat(True, False), ignore_comments=True
            )
            module_new = f03.Module(module_new_reader)

            # add module to AST at root
            utils.append_children(ast, module_new)
            new_modules_name_map[name_str] = f"{name_str}_module"

            utils.replace_node(
                subprograms_wo_modules[name_str], None
            )  # remove original subprogram from AST if newly wrapped in module.
            subprograms_wo_modules.pop(name_str)

    # (3) For each function/subroutine - convert `EXTERNAL` statements to `USE`, if present.
    for subprogram_node in walk(ast, (f03.Function_Subprogram, f03.Subroutine_Subprogram, f03.Module)):
        spec_part = ast_utils.atmost_one(ast_utils.children_of_type(subprogram_node, f03.Specification_Part))
        if spec_part is None:
            continue

        nodes_to_remove = []
        for ext_node in walk(spec_part, (f03.External_Stmt, f03.Type_Declaration_Stmt)):
            # Get external subprogram names ( EXTERNAL :: [ ext_subprogram_names:list ] )
            # This part is repetitive, but object management is cleaner by separating passes (2) and (3)
            if isinstance(ext_node, f03.External_Stmt):
                ext_subprogram_names = ext_node.children[1].children
            else:  # f03.Type_Declaration_Stmt
                attr_spec_list = ast_utils.atmost_one(ast_utils.children_of_type(ext_node, f08.Attr_Spec_List))
                if attr_spec_list and ("EXTERNAL" in attr_spec_list.tostr()):
                    entity_decl_list = ast_utils.singular(ast_utils.children_of_type(ext_node, f03.Entity_Decl_List))
                    ext_subprogram_names = entity_decl_list.children
                else:
                    continue

            for name_node in ext_subprogram_names:
                name_str = name_node.tostr()
                if name_str in new_modules_name_map:
                    utils.prepend_children(spec_part, f03.Use_Stmt(f"USE {new_modules_name_map[name_str]}"))

            if all((name_node.tostr() in new_modules_name_map) for name_node in ext_subprogram_names):
                nodes_to_remove.append(ext_node)
            else:
                nodes_to_remove += [n for n in ext_subprogram_names if (n.tostr() in new_modules_name_map)]

        utils.remove_self(nodes_to_remove)

    return ast
