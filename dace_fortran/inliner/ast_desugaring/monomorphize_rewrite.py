# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Static-vtable rewrite consuming :class:`MonomorphizationPlan`: type-bound dispatch becomes a static
``if`` ladder over all concrete arms (every arm emitted), so only direct ``fir.call``s reach the bridge.

A polymorphic ``CLASS(base)`` local or component becomes an integer type tag plus one concrete slot per
arm."""

import hashlib
import logging
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple

import fparser.two.Fortran2003 as f03
from fparser.api import get_reader
from fparser.two.utils import walk

from dace_fortran.inliner import ast_utils
from dace_fortran.inliner.ast_desugaring.monomorphize import (
    MonomorphizationPlan,
    UnsupportedProgram,
    analyze,
    parse_program,
    read_type_info,
)
from dace_fortran.inliner.ast_desugaring.pruning import keep_sorted_used_modules
from dace_fortran.inliner.ast_desugaring.utils import (
    append_children,
    find_ancestor,
    find_name_of_node,
    prepend_children,
    remove_self,
    replace_node,
)

logger = logging.getLogger(__name__)

SCOPES = (f03.Subroutine_Subprogram, f03.Function_Subprogram)


def _tag_var(var: str) -> str:
    return f"{var}__tag"


def _arm_slot(var: str, type_name: str) -> str:
    return f"{var}__{type_name}"


#: Fortran 2008 caps an identifier at 63 characters.
_FORTRAN_MAX_NAME = 63


def _clone_name(proc: str, arm: str) -> str:
    """``proc__arm``, or a readable prefix plus a stable hash when over Fortran's 63 characters (stacked
    axes overrun). Every definition and call reads the name back from the clone dicts. :func:`_arm_slot`
    names stay verbatim: other passes match their ``__<arm>`` tail."""
    full = f"{proc}__{arm}"
    if len(full) <= _FORTRAN_MAX_NAME:
        return full
    digest = hashlib.md5(full.encode()).hexdigest()[:8]
    return f"{full[: _FORTRAN_MAX_NAME - len(digest) - 2]}__{digest}"


class ArmTag(NamedTuple):
    tag: int
    type_name: str


def _find_arm(plan: MonomorphizationPlan, type_name: str) -> ArmTag:
    """1-based tag value + canonical arm name for a concrete type (case-insensitive)."""
    for i, arm in enumerate(plan.arms, start=1):
        if arm.type_name.lower() == type_name.lower():
            return ArmTag(i, arm.type_name)
    raise KeyError(f"type `{type_name}` is not a concrete arm of `{plan.abstract_base}`")


def _parse_decls(text: str) -> list[f03.Type_Declaration_Stmt]:
    prog = parse_program(f"subroutine zz_tmp()\n{text}\nend subroutine\n")
    spec = walk(prog, f03.Specification_Part)[0]
    return [c for c in spec.children if isinstance(c, f03.Type_Declaration_Stmt)]


def _parse_exec(text: str) -> list[f03.Base]:
    prog = parse_program(f"subroutine zz_tmp()\n{text}\nend subroutine\n")
    exe = walk(prog, f03.Execution_Part)
    return list(exe[0].children) if exe else []


def _parse_expr(text: str) -> f03.Base:
    """Parse one Fortran expression (via a throwaway assignment) and return its node."""
    _, _, rhs = _parse_exec(f"zz_x = {text}")[0].children
    return rhs


def _rewrite_allocated_queries(program: f03.Program, slot_names: set[str]) -> None:
    """``ALLOCATED(<prefix>%<slot>)`` -> ``(<prefix>%<slot>__tag /= 0)``: a laddered component has no
    allocation status, the tag is it. These ``If_Stmt`` init guards are not visited by the slot ladder."""
    for fref in walk(program, (f03.Intrinsic_Function_Reference, f03.Function_Reference)):
        name, args = fref.children
        if str(name).upper() != "ALLOCATED" or args is None:
            continue
        arg = next(iter(args.children), None)
        if not isinstance(arg, f03.Data_Ref):
            continue
        prefix, tail = _ref_prefix_and_tail(arg)
        if tail.lower() not in slot_names:
            continue
        replace_node(fref, _parse_expr(f"{prefix}%{_tag_var(tail)} /= 0"))


def _expanded_decls(var: str, plan: MonomorphizationPlan, stack_slots: bool = False) -> list[f03.Type_Declaration_Stmt]:
    """``integer :: v__tag`` + one ``type(arm), allocatable :: v__arm`` per arm.

    With ``stack_slots`` the per-arm slot is a plain (non-allocatable) stack object:
    after monomorphisation the allocatable is no longer needed (the polymorphism is
    gone) and the dace-fortran bridge cannot lower an allocatable derived-type
    scalar, so stack slots are what make the rewritten kernel SDFG-lowerable."""
    attr = "" if stack_slots else ", allocatable"
    lines = [f"integer :: {_tag_var(var)}"]
    for arm in plan.arms:
        lines.append(f"type({arm.type_name}){attr} :: {_arm_slot(var, arm.type_name)}")
    return _parse_decls("\n".join(lines))


def _allocation_rewrite(
    alloc: f03.Allocate_Stmt,
    slot_of: Callable[[f03.Base], tuple[str, str] | None],
    plan: MonomorphizationPlan,
    stack_slots: bool = False,
) -> list[f03.Base] | None:
    """``allocate(concrete :: v, w, stat=s)`` -> ``v__tag = <tag>`` per object, and one ``ALLOCATE`` of the arm slots
    that keeps ``stat=`` and ``errmsg=``. ``slot_of`` gives the ``(prefix, name)`` of an object to rewrite, None for
    one that stays in the ``ALLOCATE``. With ``stack_slots`` a slot is a stack object, so only the other objects are
    allocated, and a ``stat=`` that no ``ALLOCATE`` sets anymore is set to 0. None if no object is rewritten."""
    alloc_type, alloc_list, options = alloc.children
    tags: list[str] = []
    objects: list[str] = []
    stays = False
    for obj in alloc_list.children:
        found = slot_of(obj)
        if found is None:
            objects.append(str(obj))
            stays = True
            continue
        prefix, name = found
        tag, arm = _find_arm(plan, str(alloc_type))
        tags.append(f"{prefix}{_tag_var(name)} = {tag}")
        if not stack_slots:
            objects.append(f"{prefix}{_arm_slot(name, arm)}")
    if not tags:
        return None
    if objects:
        typed = f"{alloc_type} :: " if stays else ""
        tail = f", {options}" if options else ""
        tags.append(f"allocate({typed}{', '.join(objects)}{tail})")
    elif options:
        tags += [f"{o.children[1]} = 0" for o in options.children if str(o.children[0]).upper() == "STAT"]
    return _parse_exec("\n".join(tags))


def _tag_ladder(tag_ref: str, bodies: list[str]) -> list[f03.Base]:
    """``if (tag_ref == 1) then <bodies[0]> else if (tag_ref == 2) then ... end if``."""
    lines = []
    for tag, body in enumerate(bodies, start=1):
        lines.append(f"{'if' if tag == 1 else 'else if'} ({tag_ref} == {tag}) then")
        lines.append(body)
    lines.append("end if")
    return _parse_exec("\n".join(lines))


class DerivedTypes(NamedTuple):
    infos: dict  # name -> read_type_info
    definitions: dict  # name -> Derived_Type_Def


def _derived_types(program: f03.Program) -> DerivedTypes:
    definitions = {read_type_info(d).name: d for d in walk(program, f03.Derived_Type_Def)}
    return DerivedTypes({name: read_type_info(d) for name, d in definitions.items()}, definitions)


def _type_defs_named(program: f03.Program, name: str) -> Iterator[f03.Derived_Type_Def]:
    for dtdef in walk(program, f03.Derived_Type_Def):
        stmt = ast_utils.singular(ast_utils.children_of_type(dtdef, f03.Derived_Type_Stmt))
        if str(stmt.children[1]).lower() == name.lower():
            yield dtdef


def _dispatch_ladder(var: str, binding: str, argstr: str, plan: MonomorphizationPlan) -> list[f03.Base]:
    """``call v%binding(args)`` -> one ``if (v__tag == k) call <arm-proc>(v__arm, args)`` per arm."""
    bodies = []
    for arm in plan.arms:
        callee_args = _arm_slot(var, arm.type_name) + (f", {argstr}" if argstr else "")
        bodies.append(f"  call {arm.bindings[binding]}({callee_args})")
    return _tag_ladder(_tag_var(var), bodies)


class ClassLocals(NamedTuple):
    declaration: f03.Type_Declaration_Stmt
    names: list[str]


def class_decl_pairs(scope: f03.Base, stmt_type: type, decl_type: type, base: str) -> list[tuple]:
    """``[(stmt, [names])]`` for each ``CLASS(base), ... :: ...`` statement under ``scope``."""
    out = []
    for stmt in walk(scope, stmt_type):
        type_spec = stmt.children[0]
        if (
            isinstance(type_spec, f03.Declaration_Type_Spec)
            and type_spec.children[0] == "CLASS"
            and str(type_spec.children[1]).lower() == base.lower()
        ):
            out.append((stmt, [str(e.children[0]) for e in walk(stmt, decl_type)]))
    return out


def _class_locals(spec: f03.Specification_Part, base: str) -> list[ClassLocals]:
    """``(decl, [names])`` for each ``CLASS(base), ... :: ...`` declaration in ``spec``."""
    return [
        ClassLocals(decl, names)
        for decl, names in class_decl_pairs(spec, f03.Type_Declaration_Stmt, f03.Entity_Decl, base)
    ]


def _class_names(scope: f03.Base, base: str) -> set[str]:
    """Lowercased names declared ``CLASS(base)`` in the spec part of ``scope``."""
    spec = ast_utils.atmost_one(ast_utils.children_of_type(scope, f03.Specification_Part))
    if spec is None:
        return set()
    return {n.lower() for _, ns in _class_locals(spec, base) for n in ns}


def _locally_constructed(scope: f03.Base, plan: MonomorphizationPlan) -> set[str]:
    """Names of entities constructed *in this scope* via ``ALLOCATE(arm :: v)`` with a
    plain-name target -- the source construction sites that seed a type tag.  A
    component target (``ALLOCATE(arm :: this%act)``, a ``Data_Ref``) is excluded: that
    is the component primitive's job, not local-variable dispatch."""
    arms = {a.type_name.lower() for a in plan.arms}
    out: set[str] = set()
    for alloc in walk(scope, f03.Allocate_Stmt):
        alloc_type, alloc_list, _ = alloc.children
        if alloc_type is None or str(alloc_type).lower() not in arms:
            continue
        out |= {str(obj).lower() for obj in alloc_list.children if isinstance(obj, f03.Name)}
    return out


def monomorphize_local_dispatch(program: f03.Program, plan: MonomorphizationPlan, stack_slots: bool = False) -> int:
    """Ladder ``CLASS(base)`` local-variable dispatch in place and return the number of locals rewritten.

    Only entities ``ALLOCATE``d in their scope (the tag site): a ``CLASS(base)`` dummy belongs to the
    clone and retype primitives."""
    base = plan.abstract_base
    deferred = {d.lower() for d in plan.deferred}
    rewritten = 0

    for scope in walk(program, SCOPES):
        spec = ast_utils.atmost_one(ast_utils.children_of_type(scope, f03.Specification_Part))
        if spec is None:
            continue

        constructed = _locally_constructed(scope, plan)
        if not constructed:
            continue

        targets = [(decl, [n for n in ns if n.lower() in constructed]) for decl, ns in _class_locals(spec, base)]
        targets = [(decl, ns) for decl, ns in targets if ns]
        names = [n for _, ns in targets for n in ns]
        if not names:
            continue

        for decl, decl_names in targets:
            expanded = [d for v in decl_names for d in _expanded_decls(v, plan, stack_slots)]
            replace_node(decl, expanded)

        lowered = {n.lower() for n in names}

        def _local(obj: f03.Base, lowered: set[str] = lowered) -> tuple[str, str] | None:
            return ("", str(obj)) if isinstance(obj, f03.Name) and str(obj).lower() in lowered else None

        for alloc in walk(scope, f03.Allocate_Stmt):
            if alloc.children[0] is None:
                continue
            rewrite = _allocation_rewrite(alloc, _local, plan, stack_slots)
            if rewrite is not None:
                replace_node(alloc, rewrite)

        for var in names:
            for call in walk(scope, f03.Call_Stmt):
                designator = call.children[0]
                if not isinstance(designator, f03.Procedure_Designator):
                    continue
                obj, _, binding = designator.children
                if str(obj).lower() != var.lower() or str(binding).lower() not in deferred:
                    continue
                args = call.children[1]
                argstr = ", ".join(str(a) for a in args.children) if args is not None else ""
                replace_node(call, _dispatch_ladder(var, str(binding).lower(), argstr, plan))
            rewritten += 1

    return rewritten


def _parse_component_decls(text: str) -> list[f03.Data_Component_Def_Stmt]:
    prog = parse_program(f"module zz_tmp\n  type zz_t\n{text}\n  end type\nend module\n")
    return list(walk(prog, f03.Data_Component_Def_Stmt))


def _expanded_component_decls(
    slot: str, plan: MonomorphizationPlan, stack_slots: bool = False, pointer: bool = False
) -> list[f03.Data_Component_Def_Stmt]:
    """``integer :: act__tag`` + one ``type(arm), allocatable :: act__arm`` component per arm.
    With ``stack_slots`` the per-arm component is a plain (non-allocatable) member -- the
    SDFG-lowerable form (see :func:`_expanded_decls`).  With ``pointer`` (an original
    ``CLASS(base), POINTER`` slot bound by pointer association, ICON's ``t_lhs%trans`` /
    ``%agen``) the per-arm component is itself a ``POINTER`` so the association's aliasing
    is preserved -- and it lowers to a View, not a copy."""
    if pointer:
        attr, init = ", pointer", " => NULL()"
    else:
        attr, init = ("" if stack_slots else ", allocatable"), ""
    # The tag defaults to 0 ("not constructed") so an `ALLOCATED(this%act)` guard
    # rewritten to `this%act__tag /= 0` reads correctly before the construction
    # site sets it (a derived-type component is otherwise undefined until set).
    lines = [f"integer :: {_tag_var(slot)} = 0"]
    for arm in plan.arms:
        lines.append(f"type({arm.type_name}){attr} :: {_arm_slot(slot, arm.type_name)}{init}")
    return _parse_component_decls("\n".join(lines))


def _component_is_pointer(comp: f03.Data_Component_Def_Stmt) -> bool:
    """True if a derived-type component is declared ``POINTER`` (its arm slots must
    then stay pointers so a ``this%slot => target`` association type-checks)."""
    attrs = comp.children[1]
    return attrs is not None and "POINTER" in str(attrs).upper()


class ComponentSlots(NamedTuple):
    component: f03.Data_Component_Def_Stmt
    names: list[str]


def _component_slots(program: f03.Program, base: str) -> list[ComponentSlots]:
    """``(component_stmt, [names])`` for each ``CLASS(base), ... :: ...`` *component*."""
    return [
        ComponentSlots(comp, names)
        for comp, names in class_decl_pairs(program, f03.Data_Component_Def_Stmt, f03.Component_Decl, base)
    ]


class RefPrefixTail(NamedTuple):
    prefix: str
    tail: str


def _ref_prefix_and_tail(ref: f03.Data_Ref) -> RefPrefixTail:
    """Split a ``Data_Ref`` into (``a%b`` prefix, last selector) -- e.g. ``this%act`` -> (``this``, ``act``).
    ``Data_Ref.children`` is the flat tuple of path parts ``(Name('this'), Name('act'))``."""
    parts = ref.children
    return RefPrefixTail("%".join(str(p) for p in parts[:-1]), str(parts[-1]))


def _member_prefix_and_tail(obj: f03.Base) -> RefPrefixTail | None:
    """Split a member reference into (``a%b`` prefix, last component), for either a
    ``Data_Ref`` (an rvalue path ``this%trans``) or a ``Data_Pointer_Object`` (a
    pointer-assign LHS ``this%op``, whose children are ``(base, '%', name)``).
    Returns ``None`` for a bare name (no ``%`` component selector)."""
    if isinstance(obj, f03.Data_Ref):
        return _ref_prefix_and_tail(obj)
    if isinstance(obj, f03.Data_Pointer_Object):
        *prefix, tail = [c for c in obj.children if c != "%"]
        if not prefix:
            return None
        return RefPrefixTail("%".join(str(p) for p in prefix), str(tail))
    return None


def _stmt_refs_slot(node: f03.Base, slot_names: set[str]) -> bool:
    """True if ``node`` references a slot ``...%<slot>`` -- a ``<slot>`` appearing as
    a *component* (a non-first part of a ``Data_Ref`` / ``Data_Pointer_Object``),
    not merely a same-named local.  Used to find slot reads in an IF/else-if
    condition, which the statement ladder (Call/Assign/Ptr-assign only) misses."""
    for ref in walk(node, (f03.Data_Ref, f03.Data_Pointer_Object)):
        parts = [c for c in ref.children if not isinstance(c, str)]
        if any(str(p).lower() in slot_names for p in parts[1:]):
            return True
    return False


def _slot_is_data_carrying(program: f03.Program, slot: str) -> bool:
    """Whether ``...%slot%<member>`` reads stored data (ICON's ``this%trans%nidx``). Whole-slot references and
    dispatch receivers do not count. Such a ``POINTER`` slot stays ``CLASS``, so its data reads (also in
    declaration dimensions and DO bounds, which a ladder cannot reach) lower natively."""
    sl = slot.lower()
    for ref in walk(program, f03.Data_Ref):
        parts = ref.children
        for i, part in enumerate(parts):
            if str(part).lower() == sl and i < len(parts) - 1:
                return True
    return False


def _stmt_has_slot_dispatch(node: f03.Base, slot_names: set[str]) -> bool:
    """True if ``node`` contains a type-bound dispatch through a slot -- a
    ``Procedure_Designator`` ``...%slot%binding`` (a ``CALL`` or function-ref) whose
    receiver ``Data_Ref`` ends in one of ``slot_names``.  This distinguishes a
    dispatch through a kept-``CLASS`` hybrid slot (which must be laddered onto the
    concrete per-arm pointer) from a plain data-member read of it (which stays)."""
    for des in walk(node, f03.Procedure_Designator):
        obj = des.children[0]
        if isinstance(obj, f03.Data_Ref) and str(obj.children[-1]).lower() in slot_names:
            return True
    return False


#: statement kinds that can reference a slot (dispatch, assignment, pointer-assign).
SLOT_STMT_TYPES = (f03.Call_Stmt, f03.Assignment_Stmt, f03.Pointer_Assignment_Stmt)


def _component_slot_owner_types(program: f03.Program, base: str) -> set[str]:
    """Lower-cased names of the derived types that DECLARE a ``CLASS(base)`` component
    -- the types that OWN a laddered slot.  A component of the SAME name on any other
    type (ICON's concrete ``t_p_comm_pattern_orig%p`` vs the abstract 18-arm
    ``t_stack_op`` slot ``p``) is unrelated and must not be retargeted by the ladder."""
    owners: set[str] = set()
    for comp, _ in _component_slots(program, base):
        dtd = find_ancestor(comp, (f03.Derived_Type_Def,))
        if dtd is not None:
            owners.add(read_type_info(dtd).name)
    return owners


def _ref_path_type(scope: f03.Base, parts: list[f03.Base], dtds: dict) -> str | None:
    """Derived-type name a component path (``Data_Ref`` parts, each possibly
    array-subscripted) resolves to, or ``None`` when unresolvable (an intrinsic, a
    function result, or a name with no visible declaration).  Used to decide whether
    a ``%slot`` reference sits on a slot-owning container."""

    def base_name(node: f03.Base) -> str | None:
        if isinstance(node, f03.Name):
            return str(node)
        if isinstance(node, f03.Part_Ref) and isinstance(node.children[0], f03.Name):
            return str(node.children[0])
        return None

    b = base_name(parts[0])
    if b is None:
        return None
    t = _entity_declared_type(scope, b)
    for p in parts[1:]:
        if t is None:
            return None
        nm = base_name(p)
        t = _component_type(dtds, t, nm) if nm else None
    return t


def _slot_statement_ladder(
    stmt: f03.Base,
    slot_names: set[str],
    plan: MonomorphizationPlan,
    owner_types: set[str] | None = None,
    scope: f03.Base | None = None,
    dtds: dict | None = None,
    tinfos: dict | None = None,
) -> list[f03.Base] | None:
    """Tag ladder re-emitting ``stmt`` per arm with ``%slot`` retargeted to ``%slot__arm``, or None if it
    touches no slot.

    With ``owner_types``/``scope``, a container that resolves to a non-owner type is left alone, else
    ``re.sub`` corrupts a same-named component (ICON's ``t_p_comm_pattern_orig%p``). Unresolvable
    containers still ladder."""
    prefix = slot = None
    container_parts: tuple[f03.Base, ...] | None = None
    for ref in walk(stmt, f03.Data_Ref):
        parts = ref.children
        for i, part in enumerate(parts):
            if i > 0 and str(part).lower() in slot_names:
                prefix, slot = "%".join(str(p) for p in parts[:i]), str(part)
                container_parts = parts[:i]
                break
        if slot is not None:
            break
    if slot is None:
        return None
    if owner_types is not None and scope is not None and container_parts:
        ctype = _ref_path_type(scope, list(container_parts), dtds or {})
        if ctype is not None and not (owner_types & set(_arm_ancestor_rank(tinfos or {}, ctype))):
            return None

    text = str(stmt)
    bodies = []
    for arm in plan.arms:
        arm_slot = _arm_slot(slot, arm.type_name)
        retargeted = re.sub(rf"(%\s*){re.escape(str(slot))}\b", rf"\g<1>{arm_slot}", text)
        bodies.append(f"  {retargeted}")
    return _tag_ladder(f"{prefix}%{_tag_var(slot)}", bodies)


def monomorphize_component_dispatch(program: f03.Program, plan: MonomorphizationPlan, stack_slots: bool = False) -> int:
    """Rewrite dispatch on ``CLASS(base)`` components in place and return their number.

    A full-expansion slot (``ALLOCATE``d, or dispatch-only ``POINTER``) is replaced by a tag plus one slot
    per arm, and every statement referencing it is emitted per arm. A hybrid slot (data-carrying
    ``POINTER``) keeps its ``CLASS`` component beside the tag and arm slots and only its dispatch is
    laddered. :func:`devirtualize_pointer_flow` completes its pointer association."""
    base = plan.abstract_base
    slots = _component_slots(program, base)
    if not slots:
        return 0

    # Classify each slot: a data-carrying POINTER slot is hybrid (kept CLASS); every
    # other slot is fully expanded.
    hybrid_names: set[str] = set()
    full_names: set[str] = set()
    for comp, names in slots:
        pointer = _component_is_pointer(comp)
        for n in names:
            (hybrid_names if pointer and _slot_is_data_carrying(program, n) else full_names).add(n.lower())

    # Types owning a laddered slot, captured before step 1 deletes it: the ``%slot`` retarget is limited
    # to them and their extensions.
    owner_types = _component_slot_owner_types(program, base)

    # 1. Expand the container component. ``POINTER`` slots expand to ``POINTER`` arm slots so that
    # ``this%slot => target`` type-checks and aliasing survives.
    for comp, names in slots:
        pointer = _component_is_pointer(comp)
        additions = [d for n in names for d in _expanded_component_decls(n, plan, stack_slots, pointer)]
        if any(n.lower() in hybrid_names for n in names):
            replace_node(comp, _parse_component_decls(str(comp)) + additions)
        else:
            replace_node(comp, additions)

    # 2. factory ALLOCATE(concrete :: prefix%slot) -> set the tag + allocate the
    #    matching concrete slot.  Only a full slot is ALLOCATE-constructed.
    def _component(obj: f03.Base) -> tuple[str, str] | None:
        if not isinstance(obj, f03.Data_Ref):
            return None
        prefix, tail = _ref_prefix_and_tail(obj)
        return (f"{prefix}%", tail) if tail.lower() in full_names else None

    for alloc in walk(program, f03.Allocate_Stmt):
        if alloc.children[0] is None:
            continue
        rewritten = _allocation_rewrite(alloc, _component, plan, stack_slots)
        if rewritten is not None:
            replace_node(alloc, rewritten)

    # 2b. ALLOCATED(prefix%slot) init guards -> the tag check (full slots only; a
    #     kept hybrid slot retains its own association status).
    _rewrite_allocated_queries(program, full_names)

    # Type maps for the ladder's owner-aware ``%slot`` retarget (``owner_types`` was
    # captured before step 1 deleted the CLASS component).
    tinfos, dtds = _derived_types(program)

    # 3. Re-emit per arm the constructs whose CONDITION reads a full slot, which the statement ladder
    # below does not visit. A hybrid slot's condition read stays on the kept CLASS slot.
    cond_units: list[f03.Base] = []
    seen_units: set[int] = set()
    for carrier in walk(program, (f03.If_Then_Stmt, f03.Else_If_Stmt, f03.If_Stmt)):
        if not (_stmt_refs_slot(carrier, full_names) or _stmt_has_slot_dispatch(carrier, hybrid_names)):
            continue
        unit = carrier if isinstance(carrier, f03.If_Stmt) else find_ancestor(carrier, (f03.If_Construct,))
        if unit is not None and id(unit) not in seen_units:
            seen_units.add(id(unit))
            cond_units.append(unit)
    for unit in cond_units:
        ladder = _slot_statement_ladder(
            unit, full_names | hybrid_names, plan, owner_types, find_ancestor(unit, SCOPES), dtds, tinfos
        )
        if ladder is not None:
            replace_node(unit, ladder)

    # 4. Ladder every other statement: any reference to a full slot, only dispatches through a hybrid one.
    for stmt in walk(program, SLOT_STMT_TYPES):
        if not (_stmt_refs_slot(stmt, full_names) or _stmt_has_slot_dispatch(stmt, hybrid_names)):
            continue
        ladder = _slot_statement_ladder(
            stmt, full_names | hybrid_names, plan, owner_types, find_ancestor(stmt, SCOPES), dtds, tinfos
        )
        if ladder is not None:
            replace_node(stmt, ladder)

    return len(slots)


def _base_nondeferred_bindings(program: f03.Program, base: str) -> dict:
    """``{binding_name: target_proc}`` for the base type's non-deferred (shared) TBPs.
    These are the interposers (``solve``/``construct``) every backend inherits and that
    dispatch internally on their ``CLASS(base)`` passed-object."""
    out = {}
    for dtdef in _type_defs_named(program, base):
        for binding in walk(dtdef, f03.Specific_Binding):
            _, _, _, bname, target = binding.children
            if target is not None:
                out[str(bname).lower()] = str(target)
    return out


def _arm_from_slot_tail(tail: str, plan: MonomorphizationPlan) -> str | None:
    """Recover the arm type from an expanded slot reference, e.g. ``act__t_gmres`` -> ``t_gmres``."""
    for arm in plan.arms:
        if tail.lower().endswith("__" + arm.type_name.lower()):
            return arm.type_name
    return None


def _find_subprogram(program: f03.Program, name: str) -> f03.Base | None:
    for sub in walk(program, SCOPES):
        if (find_name_of_node(sub) or "").lower() == name.lower():
            return sub
    return None


def _clone_interposer(sub: f03.Base, proc: str, base: str, arm_type: str, clone_name: str) -> f03.Base:
    """Clone subprogram ``proc`` as ``clone_name`` with its ``CLASS(base)`` passed-object
    dummy retyped to the concrete ``TYPE(arm_type)``.  A concrete passed-object makes every
    ``this%<deferred>`` call inside the body a static bind, so no body edits are needed."""
    text = sub.tofortran()
    text = re.sub(r"\b" + re.escape(proc) + r"\b", clone_name, text)
    text = re.sub(r"CLASS\s*\(\s*" + re.escape(base) + r"\s*\)", f"TYPE({arm_type})", text, flags=re.IGNORECASE)
    prog = parse_program(f"module zz_tmp\ncontains\n{text}\nend module\n")
    return walk(prog, SCOPES)[0]


def _module_name_of(node: f03.Base) -> str | None:
    """Lower-cased name of the module / main program that lexically contains ``node``."""
    mod = find_ancestor(node, (f03.Module, f03.Main_Program))
    if mod is None:
        return None
    stmt = ast_utils.atmost_one(ast_utils.children_of_type(mod, (f03.Module_Stmt, f03.Program_Stmt)))
    return str(stmt.children[1]).lower() if stmt is not None else None


def _ensure_use(sub: f03.Base, module: str, name: str) -> None:
    """Add ``USE <module>, ONLY: <name>`` to ``sub`` unless present: a direct call to a clone in another
    module needs its interface, or flang rejects keyword arguments and the pruner drops the clone."""
    spec = ast_utils.atmost_one(ast_utils.children_of_type(sub, f03.Specification_Part))
    if spec is not None:
        for u in ast_utils.children_of_type(spec, f03.Use_Stmt):
            used = ast_utils.atmost_one(ast_utils.children_of_type(u, f03.Name))
            only = ast_utils.atmost_one(ast_utils.children_of_type(u, f03.Only_List))
            if used is None or only is None or used.string.lower() != module.lower():
                continue
            # A rename ``local => remote`` binds its local name.
            local_names = (str(c.children[1] if isinstance(c, f03.Rename) else c) for c in only.children)
            if name.lower() in (n.lower() for n in local_names):
                return
        prepend_children(spec, f03.Use_Stmt(f"USE {module}, ONLY: {name}"))
    else:
        append_children(sub, f03.Specification_Part(get_reader(f"use {module}, only: {name}\n")))


def clone_shared_interposers(program: f03.Program, plan: MonomorphizationPlan) -> int:
    """Specialise the base's shared interposers per arm so their internal dispatch
    resolves statically.  After :func:`monomorphize_component_dispatch`, a dispatch on a
    shared (non-deferred) binding reads ``obj%slot__arm%binding(args)`` -- a static call
    into the *shared* interposer, whose body still dispatches on its ``CLASS(base)`` dummy.
    For each ``(interposer, arm)`` actually called, emit a clone with the dummy retyped to
    the arm's concrete ``TYPE`` and redirect the call to it.  Returns the clone count."""
    interposers = _base_nondeferred_bindings(program, plan.abstract_base)
    if not interposers:
        return 0

    redirects = []
    for call in walk(program, f03.Call_Stmt):
        designator = call.children[0]
        if not isinstance(designator, f03.Procedure_Designator):
            continue
        obj, _, binding = designator.children
        proc = interposers.get(str(binding).lower())
        if proc is None or not isinstance(obj, f03.Data_Ref):
            continue
        _, tail = _ref_prefix_and_tail(obj)
        arm_type = _arm_from_slot_tail(tail, plan)
        if arm_type is None:
            continue
        redirects.append((call, obj, proc, arm_type))

    clones = {}
    for _, _, proc, arm_type in redirects:
        if (proc, arm_type) in clones:
            continue
        sub = _find_subprogram(program, proc)
        if sub is None:
            continue
        clone_name = _clone_name(proc, arm_type)
        # The clone lands in the interposer's own module (appended to sub.parent).
        clones[(proc, arm_type)] = (clone_name, _module_name_of(sub))
        append_children(sub.parent, _clone_interposer(sub, proc, plan.abstract_base, arm_type, clone_name))

    for call, obj, proc, arm_type in redirects:
        if (proc, arm_type) not in clones:
            continue
        clone_name, clone_mod = clones[(proc, arm_type)]
        # Capture the call's scope/module BEFORE replacing it (replace detaches it).
        call_sub = find_ancestor(call, SCOPES)
        call_mod = _module_name_of(call)
        args = call.children[1]
        argstr = ", ".join(str(a) for a in args.children) if args is not None else ""
        callee = str(obj) + (f", {argstr}" if argstr else "")
        replace_node(call, _parse_exec(f"call {clone_name}({callee})"))
        if call_sub is not None and clone_mod is not None and call_mod != clone_mod:
            _ensure_use(call_sub, clone_mod, clone_name)

    # the original interposers are now dead (every dispatch was redirected to a
    # concrete clone); drop each fully-redirected one + its base TBP binding so no
    # residual ``fir.dispatch`` survives in the now-unreachable shared body.
    proc_binding = {proc: bname for bname, proc in interposers.items()}
    for proc in {p for p, _ in clones}:
        binding = proc_binding.get(proc)
        if binding is not None and not _has_binding_dispatch(program, binding):
            _drop_interposer(program, proc, binding, plan.abstract_base)

    return len(clones)


def _has_binding_dispatch(program: f03.Program, binding: str) -> bool:
    """True if any ``obj%binding(...)`` type-bound dispatch still remains."""
    for call in walk(program, f03.Call_Stmt):
        designator = call.children[0]
        if isinstance(designator, f03.Procedure_Designator) and str(designator.children[2]).lower() == binding.lower():
            return True
    return False


def _drop_interposer(program: f03.Program, proc: str, binding: str, base: str) -> None:
    """Remove the dead interposer subprogram ``proc`` and the base's ``binding => proc`` TBP."""
    for dtdef in _type_defs_named(program, base):
        for spec in walk(dtdef, f03.Specific_Binding):
            _, _, _, bname, target = spec.children
            if str(bname).lower() == binding.lower() and target is not None:
                remove_self(spec)
    sub = _find_subprogram(program, proc)
    if sub is not None:
        remove_self(sub)


def _in_interface(node: f03.Base) -> bool:
    anc = node.parent
    while anc is not None:
        if isinstance(anc, f03.Interface_Block):
            return True
        anc = anc.parent
    return False


def _concrete_type_spec(concrete: str) -> f03.Declaration_Type_Spec:
    prog = parse_program(f"subroutine zz_tmp()\ntype({concrete}) :: zz_v\nend subroutine\n")
    return walk(prog, f03.Type_Declaration_Stmt)[0].children[0]


def retype_to_concrete(program: f03.Program, base: str, concrete: str) -> int:
    """Rewrite every ``CLASS(base)`` declaration to ``TYPE(concrete)`` for an axis fixed to one type, except
    in abstract interfaces (deferred signatures stay polymorphic). Returns the number retyped."""
    count = 0
    for decl in walk(program, (f03.Type_Declaration_Stmt, f03.Data_Component_Def_Stmt)):
        if _in_interface(decl):
            continue
        type_spec = decl.children[0]
        if (
            isinstance(type_spec, f03.Declaration_Type_Spec)
            and type_spec.children[0] == "CLASS"
            and str(type_spec.children[1]).lower() == base.lower()
        ):
            replace_node(type_spec, _concrete_type_spec(concrete))
            count += 1
    return count


# Pointer-association tag source: ICON binds ``t_lhs%trans``/``%agen`` by ``this%slot => dummy`` in a
# constructor, with the concrete arm arriving as an actual one call away. The constructor is cloned per
# arm, dummy retyped and association rewritten to set the tag, and each call redirected.


def _dummy_arg_names(sub: f03.Base) -> list[str]:
    """Ordered dummy-argument names of subprogram ``sub``."""
    stmt = ast_utils.atmost_one(ast_utils.children_of_type(sub, (f03.Subroutine_Stmt, f03.Function_Stmt)))
    if stmt is None:
        return []
    dal = next(iter(walk(stmt, f03.Dummy_Arg_List)), None)
    if dal is not None:
        return [str(a) for a in dal.children]
    # a single dummy is a lone Name in the statement, not a Dummy_Arg_List.
    names = [str(n) for n in ast_utils.children_of_type(stmt, f03.Name)]
    return names[1:] if names else []  # drop the subprogram's own name


def _arm_ancestor_rank(tinfos: dict, type_name: str) -> dict:
    """``{lower-cased type name: inheritance depth}`` for ``type_name`` (depth 0) and
    each of its ``EXTENDS`` ancestors (1, 2, ...).  Used to match a concrete type
    against a ``SELECT TYPE`` ``CLASS IS`` guard: an ancestor matches, the nearest
    (smallest depth) wins."""
    rank: dict = {}
    t: str | None = type_name.lower()
    depth = 0
    while t and t not in rank:
        rank[t] = depth
        ti = tinfos.get(t)
        t = ti.parent if ti is not None else None
        depth += 1
    return rank


def _resolve_select_type_on_dummy(scope: f03.Base, dummy: str, arm_type: str, tinfos: dict) -> None:
    """Statically resolve every ``SELECT TYPE(dummy)`` in ``scope`` -- whose ``dummy``
    a per-arm clone retyped from ``CLASS(base)`` to the concrete ``TYPE(arm_type)`` --
    to its matching type-guard branch, in place.  A concrete selector is not
    polymorphic, so the construct cannot survive (flang rejects it).  Fortran's
    guard-matching picks ``TYPE IS (arm_type)`` (exact), else the nearest
    ``CLASS IS (ancestor)``, else ``CLASS DEFAULT`` (else the construct is dropped)."""
    rank = _arm_ancestor_rank(tinfos, arm_type)
    for cst in list(walk(scope, f03.Select_Type_Construct)):
        sel_stmt = cst.children[0]
        assoc, selector = sel_stmt.children
        if not (isinstance(selector, f03.Name) and str(selector).lower() == dummy.lower()):
            continue
        # split the flat construct into (guard, [body statements]) groups
        groups: list[tuple[f03.Type_Guard_Stmt, list[f03.Base]]] = []
        for ch in cst.children[1:-1]:
            if isinstance(ch, f03.Type_Guard_Stmt):
                groups.append((ch, []))
            elif groups:
                groups[-1][1].append(ch)
        chosen: list[f03.Base] | None = None
        default: list[f03.Base] | None = None
        best: int | None = None
        for guard, body in groups:
            kind = str(guard.children[0]).upper()
            gtype = str(guard.children[1]).lower() if guard.children[1] is not None else None
            if kind == "CLASS DEFAULT":
                default = body
            elif kind == "TYPE IS" and gtype == arm_type.lower():
                chosen, best = body, -1
                break
            elif kind == "CLASS IS" and gtype in rank and (best is None or rank[gtype] < best):
                chosen, best = body, rank[gtype]
        body = chosen if chosen is not None else (default if default is not None else [])
        stmts = _parse_exec("\n".join(str(s) for s in body)) if body else []
        # `SELECT TYPE (s => dummy)` binds the branch body to `s`; the branch now runs
        # directly on the concrete dummy, so rename `s` -> dummy in the spliced body.
        if assoc is not None and stmts:
            aname = str(assoc).lower()
            for stmt in stmts:
                for nm in walk(stmt, f03.Name):
                    if str(nm).lower() == aname:
                        replace_node(nm, f03.Name(dummy))
        if stmts:
            replace_node(cst, stmts)
        else:
            remove_self(cst)


def _clone_ptr_constructor(
    sub: f03.Base,
    proc: str,
    base: str,
    arm_type: str,
    clone_name: str,
    dummy: str,
    plan: MonomorphizationPlan,
    hybrid_slots: set[str],
    tinfos: dict,
) -> f03.Base:
    """Clone constructor ``proc`` with ``dummy`` retyped to ``TYPE(arm_type)`` and each ``this%slot => dummy``
    rewritten to set the tag and associate the arm slot. A hybrid slot also keeps the original
    association, so the CLASS slot its data reads target stays bound."""
    text = sub.tofortran()
    text = re.sub(r"\b" + re.escape(proc) + r"\b", clone_name, text)
    text = re.sub(r"CLASS\s*\(\s*" + re.escape(base) + r"\s*\)", f"TYPE({arm_type})", text, flags=re.IGNORECASE)
    clone = walk(parse_program(f"module zz_tmp\ncontains\n{text}\nend module\n"), SCOPES)[0]
    tag, arm = _find_arm(plan, arm_type)
    for pa in list(walk(clone, f03.Pointer_Assignment_Stmt)):
        lhs, _, rhs = pa.children
        if not (isinstance(rhs, f03.Name) and str(rhs).lower() == dummy.lower()):
            continue
        pt = _member_prefix_and_tail(lhs)
        if pt is None:
            continue
        prefix, slot = pt
        assoc = f"{prefix}%{_tag_var(slot)} = {tag}\n{prefix}%{_arm_slot(slot, arm)} => {rhs}"
        if slot.lower() in hybrid_slots:
            assoc = f"{prefix}%{slot} => {rhs}\n{assoc}"
        replace_node(pa, _parse_exec(assoc))
    # The retyped (now concrete) dummy is no longer polymorphic, so any
    # ``SELECT TYPE(dummy)`` in the body must be resolved to its matching guard
    # branch -- flang rejects a ``SELECT TYPE`` on a non-polymorphic selector.
    _resolve_select_type_on_dummy(clone, dummy, arm_type, tinfos)
    return clone


def _host_scope_specs(scope: f03.Base) -> list[f03.Specification_Part]:
    """Specification parts visible from ``scope`` by host association -- the scope's
    own, then each enclosing procedure's / module's, nearest first.  A concrete-arm
    typed entity passed as an actual, or a dispatch receiver, is often a *module*
    variable (ICON's ``free_sfc_solver`` / ``free_sfc_solver_trans_triv``), not a
    local of the constructor's caller, so a type lookup must climb into the host."""
    specs = []
    node = scope
    seen: set[int] = set()
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        sp = ast_utils.atmost_one(ast_utils.children_of_type(node, f03.Specification_Part))
        if sp is not None:
            specs.append(sp)
        node = find_ancestor(node, (*SCOPES, f03.Module, f03.Main_Program))
    return specs


class DerivedKind(Enum):
    """How a derived-type entity is declared."""

    TYPE = "TYPE"
    CLASS = "CLASS"


class DerivedDeclaration(NamedTuple):
    kind: DerivedKind
    type_name: str


class EntityType(NamedTuple):
    declared: bool
    derived: DerivedDeclaration | None


def derived_type_name(ts: f03.Base) -> str | None:
    """The declared type name of a ``TYPE(t)``/``CLASS(t)`` spec, else ``None``."""
    if isinstance(ts, f03.Declaration_Type_Spec) and ts.children[0] in ("TYPE", "CLASS"):
        return str(ts.children[1])
    return None


def _lookup_entity_type(scope: f03.Base, name: str) -> EntityType:
    """Whether ``name`` visible from ``scope`` (own scope, then host association) is
    declared, and its derived-type declaration (``None`` for an intrinsic type).  The nearest scope wins -- a local
    shadows a host entity -- so the search stops at the first scope declaring it."""
    name_l = name.lower()
    for spec in _host_scope_specs(scope):
        for decl in walk(spec, f03.Type_Declaration_Stmt):
            if name_l not in {str(e.children[0]).lower() for e in walk(decl, f03.Entity_Decl)}:
                continue
            ts = decl.children[0]
            tname = derived_type_name(ts)
            if tname is not None:
                return EntityType(True, DerivedDeclaration(DerivedKind(ts.children[0]), tname))
            return EntityType(True, None)
    return EntityType(False, None)


def _entity_declared_type(scope: f03.Base, name: str) -> str | None:
    """Declared derived-type name of ``name`` visible from ``scope`` for a
    ``TYPE(t)`` *or* ``CLASS(t)`` declaration (the type used to resolve a
    dispatch), ``None`` for an intrinsic type or a missing declaration."""
    derived = _lookup_entity_type(scope, name).derived
    return derived.type_name.lower() if derived is not None else None


def _component_type(dtds: dict, type_name: str, comp: str) -> str | None:
    """Derived-type name of component ``comp`` of ``type_name`` (searching its
    ``EXTENDS`` parents), ``None`` if absent or intrinsic."""
    dtd = dtds.get(type_name.lower())
    if dtd is None:
        return None
    for cdef in walk(dtd, f03.Data_Component_Def_Stmt):
        comps = {str(cd.children[0]).lower() for cd in walk(cdef, f03.Component_Decl)}
        if comp.lower() in comps:
            ts = cdef.children[0]
            tname = derived_type_name(ts)
            if tname is not None:
                return tname.lower()
            return None
    parent = read_type_info(dtd).parent
    return _component_type(dtds, parent, comp) if parent else None


def _type_of_ref(scope: f03.Base, ref: f03.Base, dtds: dict) -> str | None:
    """Derived-type name a reference resolves to: a bare ``Name`` (local/dummy) or a
    member path ``a%b%c`` (each component's type walked through ``dtds``)."""
    if isinstance(ref, f03.Name):
        return _entity_declared_type(scope, str(ref))
    if isinstance(ref, f03.Data_Ref):
        parts = list(ref.children)
        t = _entity_declared_type(scope, str(parts[0]))
        for p in parts[1:]:
            if t is None:
                return None
            t = _component_type(dtds, t, str(p))
        return t
    return None


def _binding_target(tinfos: dict, type_name: str, binding: str) -> str | None:
    """Concrete procedure a static ``type_name%binding`` dispatch resolves to,
    walking ``EXTENDS`` for an overriding binding.  ``None`` if the binding is
    deferred at ``type_name`` (resolved only by the dynamic type -- not a static
    caller of any one arm) or absent."""
    t = type_name.lower()
    b = binding.lower()
    while t in tinfos:
        ti = tinfos[t]
        if b in ti.overrides:
            return ti.overrides[b]
        if b in ti.deferred:
            return None
        t = ti.parent
    return None


def _resolved_call_targets(program: f03.Program) -> set[str]:
    """Lower-cased procedure names that some ``Call_Stmt`` resolves to -- a direct
    ``CALL proc`` or a statically-resolvable ``obj%binding`` dispatch.  A dispatch
    whose receiver type cannot be resolved is treated conservatively (every arm
    that overrides that binding is kept live) so a still-referenced constructor is
    never dropped out from under a caller."""
    tinfos, dtds = _derived_types(program)
    targets: set[str] = set()
    for call in walk(program, f03.Call_Stmt):
        des = call.children[0]
        if isinstance(des, f03.Name):
            targets.add(str(des).lower())
        elif isinstance(des, f03.Procedure_Designator):
            obj, _, binding = des.children
            b = str(binding).lower()
            scope = find_ancestor(call, SCOPES)
            tn = _type_of_ref(scope, obj, dtds) if scope is not None else None
            tgt = _binding_target(tinfos, tn, b) if tn is not None else None
            if tgt is not None:
                targets.add(tgt)
            elif tn is None:
                # unresolved receiver: keep every overrider of this binding live.
                for ti in tinfos.values():
                    if b in ti.overrides:
                        targets.add(ti.overrides[b])
    return targets


def _drop_use_only_import(program: f03.Program, name: str) -> None:
    """Remove ``name`` from every ``USE mod, ONLY: ...`` import (dropping the whole
    statement when it was the sole imported name).  Called when a cloned constructor
    is deleted: an intermediate clone (an interposer specialised for the axis, later
    re-specialised and dropped) is imported at earlier redirect sites via
    :func:`_ensure_use`, and those imports would otherwise dangle."""
    name_l = name.lower()
    for use in list(walk(program, f03.Use_Stmt)):
        if "ONLY" not in str(use).upper():
            continue
        names = [str(n) for n in walk(use, f03.Name)]
        imported = names[1:]  # names[0] is the module
        if name_l not in {n.lower() for n in imported}:
            continue
        keep = [n for n in imported if n.lower() != name_l]
        if keep:
            replace_node(use, f03.Use_Stmt(f"USE {names[0]}, ONLY: {', '.join(keep)}"))
        else:
            remove_self(use)


def _drop_dead_constructors(program: f03.Program, procs: set[str]) -> None:
    """Remove each constructor in ``procs`` and its ``binding => proc`` TBPs once no
    call resolves to it, to a fixed point (a pass-through goes dead only after the
    caller that still dispatches it is dropped).  A cloned original still holds the
    pre-expansion ``this%slot => dummy`` -- referencing an expanded-away component --
    and its ``dummy%binding`` calls stay polymorphic, so leaving a dead one would
    fail to compile or reach the bridge's polymorphism reject."""
    remaining = set(procs)
    changed = True
    while changed and remaining:
        changed = False
        live = _resolved_call_targets(program)
        for proc in sorted(remaining):
            if proc in live:
                continue
            for b in [
                b
                for b in walk(program, f03.Specific_Binding)
                if b.children[4] is not None and str(b.children[4]).lower() == proc
            ]:
                remove_self(b)
            sub = _find_subprogram(program, proc)
            if sub is not None:
                remove_self(sub)
            _drop_use_only_import(program, proc)
            remaining.discard(proc)
            changed = True


class Callee(NamedTuple):
    name: str | None
    passed_object: f03.Base | None
    has_passed_object: bool


def _callee_of(call: f03.Call_Stmt, scope: f03.Base | None, tinfos: dict, dtds: dict) -> Callee:
    """``(proc_name, passed_object, has_passed_object)`` of a call. A type-bound ``obj%binding`` is resolved by
    the static type of ``obj``: binding names repeat across types, so a name-keyed map picks wrong arms."""
    des = call.children[0]
    if isinstance(des, f03.Name):
        return Callee(str(des).lower(), None, False)
    if isinstance(des, f03.Procedure_Designator):
        obj, _, binding = des.children
        tn = _type_of_ref(scope, obj, dtds) if scope is not None else None
        proc = _binding_target(tinfos, tn, str(binding)) if tn is not None else None
        return Callee(proc, obj, True)
    return Callee(None, None, False)


def _dummy_is_dispatched(sub: f03.Base, dummy: str) -> bool:
    """True if ``sub`` dispatches on its dummy ``dummy`` -- a ``dummy%binding(...)``
    type-bound call (a :class:`Procedure_Designator` whose object is the bare dummy).
    A plain ``dummy%member`` data read is a :class:`Data_Ref`, not a dispatch, so a
    data-only ``CLASS(base)`` dummy (which compiles fine) is not cloned."""
    d = dummy.lower()
    for des in walk(sub, f03.Procedure_Designator):
        obj = des.children[0]
        if isinstance(obj, f03.Name) and str(obj).lower() == d:
            return True
    return False


def _class_base_dummies(sub: f03.Base, base: str) -> dict:
    """``{dummy: position}`` for the ``CLASS(base)`` dummies of ``sub``, which a concrete arm can flow into."""
    class_names = _class_names(sub, base)
    dummies = [d.lower() for d in _dummy_arg_names(sub)]
    return {d: i for i, d in enumerate(dummies) if d in class_names}


def _actuals_by_class_dummy(call: f03.Call_Stmt, cbd: dict, passed_object: bool) -> Iterator[tuple[str, int, f03.Base]]:
    """``(dummy, actual index, actual)`` for each ``CLASS(base)`` dummy of ``cbd`` that ``call`` passes."""
    args = call.children[1]
    actuals = list(args.children) if args is not None else []
    for dummy, dummy_idx in cbd.items():
        # A passed object binds dummy 0, so the actual of dummy k is at k-1.
        actual_idx = dummy_idx - 1 if passed_object else dummy_idx
        if 0 <= actual_idx < len(actuals):
            yield dummy, actual_idx, actuals[actual_idx]


def _actual_texts(call: f03.Call_Stmt) -> list[str]:
    args = call.children[1]
    return [str(a) for a in args.children] if args is not None else []


def devirtualize_pointer_flow(program: f03.Program, plan: MonomorphizationPlan) -> int:
    """Interprocedural fixed point over concrete-arm argument flow: clone each callee receiving a concrete
    actual in a ``CLASS(base)`` dummy with that dummy retyped, and redirect the call. The clone then
    forwards a concrete actual itself, so the rounds walk ICON's constructor chain down to
    ``this%trans => trans``. Returns the number of ``(proc, arm)`` clones."""
    base = plan.abstract_base
    # ``ALLOCATE``-constructed axes belong to the component ladder: flow cloning would clone unrelated
    # chains.
    if not any(_ptr_assoc_slot_sites(s, base) for s in walk(program, SCOPES)):
        return 0
    # Slots the component pass kept as CLASS (data-carrying hybrids) still appear as
    # CLASS(base) components; their ``this%slot => dummy`` association is preserved
    # (for the native data reads) in addition to the tag + per-arm pointer.
    hybrid_slots = _slot_component_names(program, base)
    cloned = {}  # (proc, arm) -> (clone_name, clone_mod)

    changed = True
    while changed:
        changed = False
        subs = {(find_name_of_node(s) or "").lower(): s for s in walk(program, SCOPES)}
        tinfos, dtds = _derived_types(program)
        flows = []  # (call, obj, proc, arm, dummy, passed_object)
        for call in walk(program, f03.Call_Stmt):
            scope = find_ancestor(call, SCOPES)
            proc, obj, passed_object = _callee_of(call, scope, tinfos, dtds)
            if proc is None or proc not in subs:
                continue
            cbd = _class_base_dummies(subs[proc], base)
            if not cbd:
                continue
            for dummy, _, actual in _actuals_by_class_dummy(call, cbd, passed_object):
                if not isinstance(actual, f03.Name) or scope is None:
                    continue
                arm = _entity_concrete_type(scope, str(actual))
                if arm is not None and arm.lower() in {a.type_name.lower() for a in plan.arms}:
                    flows.append((call, obj, proc, arm, dummy, passed_object))

        for _, _, proc, arm, dummy, _ in flows:
            if (proc, arm) in cloned:
                continue
            sub = subs[proc]
            clone_name = _clone_name(proc, arm)
            clone = _clone_ptr_constructor(sub, proc, base, arm, clone_name, dummy, plan, hybrid_slots, tinfos)
            append_children(sub.parent, clone)
            cloned[(proc, arm)] = (clone_name, _module_name_of(sub))
            changed = True

        for call, obj, proc, arm, _, passed_object in flows:
            clone_name, clone_mod = cloned[(proc, arm)]
            call_sub = find_ancestor(call, SCOPES)
            call_mod = _module_name_of(call)
            callee = ", ".join(([str(obj)] if passed_object else []) + _actual_texts(call))
            replace_node(call, _parse_exec(f"call {clone_name}({callee})"))
            if call_sub is not None and clone_mod is not None and call_mod != clone_mod:
                _ensure_use(call_sub, clone_mod, clone_name)

    # Drop dead originals (their ``this%slot => dummy`` is now invalid), including partial clones left by
    # a previous axis.
    _drop_dead_constructors(program, {p for (p, _) in cloned})

    return len(cloned)


def devirtualize_dummy_dispatch(program: f03.Program, plan: MonomorphizationPlan) -> int:
    """Runtime-tag sibling of :func:`devirtualize_pointer_flow`: a hybrid slot PASSED to a helper that
    dispatches on its ``CLASS(base)`` dummy (ICON's ``ocean_restart_gmres(trans)%sync``). Clone the helper
    per arm and replace the call with a tag ladder. Returns the number of clones."""
    base = plan.abstract_base
    hybrid_slots = _slot_component_names(program, base)
    if not hybrid_slots:
        return 0
    subs = {(find_name_of_node(s) or "").lower(): s for s in walk(program, SCOPES)}
    tinfos, dtds = _derived_types(program)

    # (call, proc, actual_idx, prefix, slot) for each hybrid-slot -> dispatched-dummy pass.
    sites = []
    for call in walk(program, f03.Call_Stmt):
        scope = find_ancestor(call, SCOPES)
        proc, _, passed_object = _callee_of(call, scope, tinfos, dtds)
        if proc is None or proc not in subs:
            continue
        cbd = _class_base_dummies(subs[proc], base)
        if not cbd:
            continue
        for dummy, actual_idx, actual in _actuals_by_class_dummy(call, cbd, passed_object):
            if not _dummy_is_dispatched(subs[proc], dummy):
                continue
            if not isinstance(actual, f03.Data_Ref):
                continue  # a concrete-arm local Name is handled by devirtualize_pointer_flow
            prefix, tail = _ref_prefix_and_tail(actual)
            if tail.lower() not in hybrid_slots:
                continue
            sites.append((call, proc, actual_idx, prefix, tail))

    clones = {}  # (proc, arm) -> (clone_name, clone_mod)
    for _, proc, _, _, _ in sites:
        for arm in plan.arms:
            if (proc, arm.type_name) in clones:
                continue
            sub = subs[proc]
            clone_name = _clone_name(proc, arm.type_name)
            clones[(proc, arm.type_name)] = (clone_name, _module_name_of(sub))
            append_children(sub.parent, _clone_interposer(sub, proc, base, arm.type_name, clone_name))

    for call, proc, actual_idx, prefix, slot in sites:
        call_sub = find_ancestor(call, SCOPES)
        call_mod = _module_name_of(call)
        actuals = _actual_texts(call)
        bodies = []
        for arm in plan.arms:
            clone_name, clone_mod = clones[(proc, arm.type_name)]
            per = list(actuals)
            per[actual_idx] = f"{prefix}%{_arm_slot(slot, arm.type_name)}"
            bodies.append(f"  call {clone_name}({', '.join(per)})")
            if call_sub is not None and clone_mod is not None and call_mod != clone_mod:
                _ensure_use(call_sub, clone_mod, clone_name)
        replace_node(call, _tag_ladder(f"{prefix}%{_tag_var(slot)}", bodies))

    return len(clones)


# Driver over a per-translation-unit spec of independent axes (ICON's solver has three). A *ladder*
# axis is allocated to one of several arms, a *retype* axis is pinned to one type.
LADDER = "ladder"
RETYPE = "retype"


@dataclass(slots=True)
class AxisSpec:
    """One polymorphic dispatch axis and how to collapse it.

    ``strategy`` is :data:`LADDER` (closed set of runtime arms -> tag ladder +
    interposer clone; ``concrete`` unused) or :data:`RETYPE` (pinned to a single
    ``concrete`` type at the construction site -> declaration retype)."""

    base: str
    strategy: str
    concrete: str | None = None


@dataclass(slots=True)
class MonomorphizationSpec:
    """The per-translation-unit monomorphisation plan: each polymorphic axis
    paired with its collapse strategy.  Hand-written first; auto-generated later.
    Retype axes are applied before ladder axes so a cloned interposer that reads
    a retyped member already sees the concrete type."""

    axes: list[AxisSpec]


@dataclass(slots=True)
class MonomorphizationStats:
    """Per-strategy counts of what the driver rewrote, so a caller can detect a
    no-op axis or assert the expected amount of rewriting happened."""

    locals_rewritten: int = 0
    components_rewritten: int = 0
    interposers_cloned: int = 0
    declarations_retyped: int = 0
    pointer_constructors_cloned: int = 0
    dummy_dispatch_cloned: int = 0


def monomorphize(program: f03.Program, spec: MonomorphizationSpec, stack_slots: bool = False) -> MonomorphizationStats:
    """Collapse every axis of ``spec`` in place and return the rewrite counts. Plans are read from the
    pristine AST, retypes run before ladders.

    Raises :class:`UnsupportedProgram` for an unsupported hierarchy, ``ValueError`` for a malformed spec."""
    unknown = sorted({a.strategy for a in spec.axes if a.strategy not in (LADDER, RETYPE)})
    if unknown:
        raise ValueError(f"unknown monomorphisation strategy(s): {unknown}")

    retype_axes = [a for a in spec.axes if a.strategy == RETYPE]
    ladder_axes = [a for a in spec.axes if a.strategy == LADDER]

    # Plans are pure names, so the retypes below cannot stale them. Scoped to the spec's ladder axes:
    # unrelated dispatch roots in a large closure must not reject the unit.
    plans = (
        {p.abstract_base.lower(): p for p in analyze(program, only_bases=[a.base for a in ladder_axes])}
        if ladder_axes
        else {}
    )

    stats = MonomorphizationStats()
    for axis in retype_axes:
        if axis.concrete is None:
            raise ValueError(f"retype axis `{axis.base}` needs a concrete type to retype to")
        stats.declarations_retyped += retype_to_concrete(program, axis.base, axis.concrete)

    ladder_plans = []
    for axis in ladder_axes:
        plan = plans.get(axis.base.lower())
        if plan is None:
            raise ValueError(
                f"ladder axis `{axis.base}` has no dispatch plan: the abstract base is "
                f"absent, non-polymorphic, or has no concrete arm in this translation unit"
            )
        ladder_plans.append(plan)
        stats.locals_rewritten += monomorphize_local_dispatch(program, plan, stack_slots)
        stats.components_rewritten += monomorphize_component_dispatch(program, plan, stack_slots)
        stats.interposers_cloned += clone_shared_interposers(program, plan)

    # After every axis is expanded and laddered: the transfer and lhs flows cross the backend dispatch and
    # each other's constructors.
    for plan in ladder_plans:
        stats.pointer_constructors_cloned += devirtualize_pointer_flow(program, plan)

    # Last, once every slot is expanded and every clone settled.
    for plan in ladder_plans:
        stats.dummy_dispatch_cloned += devirtualize_dummy_dispatch(program, plan)

    return stats


# Auto-discovery: the inliner pipeline monomorphises by default, without a hand-written spec.


def _dispatch_binding_names(program: f03.Program) -> set[str]:
    """Lower-cased binding names that appear in a live type-bound dispatch
    ``obj%binding(...)`` -- a :class:`Procedure_Designator` (a ``CALL obj%b`` or
    a function-reference ``obj%b(...)``) anywhere in the program."""
    names: set[str] = set()
    for des in walk(program, f03.Procedure_Designator):
        names.add(str(des.children[2]).lower())
    return names


def _has_inunit_construction(program: f03.Program, plan: MonomorphizationPlan) -> bool:
    """True if some arm of ``plan`` is constructed in this unit via
    ``ALLOCATE(arm :: ...)`` -- the tag source a ladder needs.  Without it a
    ladder would leave every tag 0 (no arm runs), so a multi-arm axis with no
    in-unit construction is not laddered (see :func:`discover_axes`)."""
    arms = {a.type_name.lower() for a in plan.arms}
    for alloc in walk(program, f03.Allocate_Stmt):
        alloc_type = alloc.children[0]
        if alloc_type is not None and str(alloc_type).lower() in arms:
            return True
    return False


def _entity_concrete_type(scope: f03.Base, name: str) -> str | None:
    """The concrete ``TYPE(t)`` name declared for entity ``name`` visible from
    ``scope`` (a local, dummy, or host-associated *module* variable), or ``None``
    when it is polymorphic (``CLASS(...)``) or intrinsic.  Reads the arm type of a
    concrete actual passed to a pointer-assoc constructor (the ladder's tag
    source); ICON declares those actuals as module variables, so the lookup climbs
    into the host module (:func:`_lookup_entity_type`)."""
    derived = _lookup_entity_type(scope, name).derived
    return derived.type_name if (derived is not None and derived.kind is DerivedKind.TYPE) else None


class SlotAssociation(NamedTuple):
    statement: f03.Pointer_Assignment_Stmt
    slot: str
    dummy: str


def _ptr_assoc_slot_sites(scope: f03.Base, base: str, slot_names: set[str] | None = None) -> list[SlotAssociation]:
    """``(assignment, slot, dummy)`` for each ``<prefix>%<slot> => <CLASS(base) dummy>`` in ``scope``.
    ``slot_names`` None takes any slot, which also works after the component has been expanded away."""
    class_names = _class_names(scope, base)
    if not class_names:
        return []
    out = []
    for pa in walk(scope, f03.Pointer_Assignment_Stmt):
        lhs, _, rhs = pa.children
        pt = _member_prefix_and_tail(lhs)
        if pt is None or (slot_names is not None and pt[1].lower() not in slot_names):
            continue
        if isinstance(rhs, f03.Name) and str(rhs).lower() in class_names:
            out.append(SlotAssociation(pa, pt[1], str(rhs)))
    return out


def _slot_component_names(program: f03.Program, base: str) -> set[str]:
    """Lower-cased names of every ``CLASS(base)`` derived-type *component* (the
    stored slots a dispatch reads as ``obj%slot%binding``)."""
    return {n.lower() for _, names in _component_slots(program, base) for n in names}


def _has_concrete_arm_actual(program: f03.Program, plan: MonomorphizationPlan) -> bool:
    """True if some call in the unit passes a concrete-arm-typed entity as an actual
    argument -- the seed that lets the pointer-association ladder resolve a non-zero
    tag (an ``ALLOCATE``-free axis whose arm never enters as a concrete actual could
    not be laddered without silently no-oping).  The seed is frequently a *module*
    variable (ICON's ``free_sfc_solver_trans_triv``), so the arm-typed names are
    collected program-wide (any scope) rather than per call-site."""
    arms = {a.type_name.lower() for a in plan.arms}
    arm_typed: set[str] = set()
    for decl in walk(program, f03.Type_Declaration_Stmt):
        ts = decl.children[0]
        if (
            isinstance(ts, f03.Declaration_Type_Spec)
            and ts.children[0] == "TYPE"
            and str(ts.children[1]).lower() in arms
        ):
            arm_typed |= {str(e.children[0]).lower() for e in walk(decl, f03.Entity_Decl)}
    if not arm_typed:
        return False
    for call in walk(program, f03.Call_Stmt):
        args = call.children[1]
        if args is not None and any(str(a).lower() in arm_typed for a in walk(args, f03.Name)):
            return True
    return False


def _has_pointer_assoc_construction(program: f03.Program, plan: MonomorphizationPlan) -> bool:
    """Whether arms are constructed by ``slot => dummy`` association. Needs both an association site and a
    concrete-arm actual, so that the ladder gets a non-zero tag."""
    base = plan.abstract_base
    slot_names = _slot_component_names(program, base)
    if not slot_names:
        return False
    if not any(_ptr_assoc_slot_sites(scope, base, slot_names) for scope in walk(program, SCOPES)):
        return False
    return _has_concrete_arm_actual(program, plan)


def discover_axes(program: f03.Program) -> list[AxisSpec]:
    """Every abstract dispatch axis that can soundly be collapsed, with its strategy.

    An axis needs live dispatch AND a concrete arm in the unit: a kernel with an externalised halo is left
    untouched. One arm: :data:`RETYPE`. Several with a tag source (``ALLOCATE`` or pointer association):
    :data:`LADDER`. Several without: skipped (logged), only an explicit spec can pin it. Hierarchies
    :func:`analyze` rejects are skipped too, for externalisation or the bridge's polymorphism reject."""
    live = _dispatch_binding_names(program)
    if not live:
        return []

    # ``GENERIC :: apply => lhs_wp``: a live generic keeps its specifics live. ICON's ``t_lhs_agen`` is
    # dispatched only through generics.
    for gb in walk(program, f03.Generic_Binding):
        _, gname, plist = gb.children
        if str(gname).lower() in live and plist is not None:
            live |= {str(s).lower() for s in plist.children}

    # Candidate bases: abstract dispatch roots (a type with deferred bindings)
    # at least one of whose deferred bindings is live.
    candidates: list[str] = []
    for dtd in walk(program, f03.Derived_Type_Def):
        ti = read_type_info(dtd)
        if ti.deferred and any(d in live for d in ti.deferred):
            candidates.append(ti.name)

    axes: list[AxisSpec] = []
    for base in sorted(set(candidates)):
        try:
            plans = analyze(program, only_bases=[base])
        except UnsupportedProgram as exc:
            logger.debug("monomorphize: skipping abstract base `%s` (not soundly monomorphisable: %s)", base, exc)
            continue
        if not plans:
            continue
        plan = plans[0]
        if len(plan.arms) == 1:
            axes.append(AxisSpec(base, RETYPE, concrete=plan.arms[0].type_name))
        elif _has_inunit_construction(program, plan) or _has_pointer_assoc_construction(program, plan):
            axes.append(AxisSpec(base, LADDER))
        else:
            logger.warning(
                "monomorphize: abstract base `%s` has %d concrete arms (%s) but no in-unit construction; "
                "cannot infer the runtime arm -- leaving the dispatch polymorphic (pin it with an explicit "
                "MonomorphizationSpec if it must lower)",
                base,
                len(plan.arms),
                ", ".join(a.type_name for a in plan.arms),
            )
    return axes


def _module_of(program: f03.Program, type_name: str) -> f03.Module | None:
    """The :class:`Module` whose specification part defines ``type_name``."""
    for mod in walk(program, f03.Module):
        spec = ast_utils.atmost_one(ast_utils.children_of_type(mod, f03.Specification_Part))
        if spec is None:
            continue
        for dtd in ast_utils.children_of_type(spec, f03.Derived_Type_Def):
            if read_type_info(dtd).name == type_name.lower():
                return mod
    return None


def _module_name(mod: f03.Module) -> str:
    stmt = ast_utils.singular(ast_utils.children_of_type(mod, f03.Module_Stmt))
    return str(stmt.children[1]).lower()


def _toposort_type_defs(spec: f03.Specification_Part) -> None:
    """Reorder the derived-type definitions in ``spec`` so a type appears after
    every local type it depends on (its ``EXTENDS`` parent and any local type
    used as a component).  After consolidation a container that was retyped to a
    formerly-downstream arm would otherwise be "used before defined"."""
    dtds = list(ast_utils.children_of_type(spec, f03.Derived_Type_Def))
    if len(dtds) <= 1:
        return
    local = {read_type_info(d).name: d for d in dtds}

    def deps(dtd: f03.Derived_Type_Def) -> set[str]:
        ti = read_type_info(dtd)
        out = {ti.parent} if ti.parent in local else set()
        for ts in walk(dtd, f03.Declaration_Type_Spec):
            tname = str(ts.children[1]).lower() if len(ts.children) > 1 else None
            if tname in local and tname != ti.name:
                out.add(tname)
        return out

    # Stable DFS post-order topo-sort (a back-edge from a self/cyclic ref is
    # ignored -- it can only be a recursive pointer, which Fortran allows).
    ordered: list[f03.Derived_Type_Def] = []
    seen: set[str] = set()
    onstack: set[str] = set()

    def visit(name: str) -> None:
        if name in seen:
            return
        seen.add(name)
        onstack.add(name)
        for d in sorted(deps(local[name])):
            if d not in onstack:
                visit(d)
        onstack.discard(name)
        ordered.append(local[name])

    for d in dtds:
        visit(read_type_info(d).name)

    if [id(d) for d in ordered] == [id(d) for d in dtds]:
        return  # already in dependency order
    # Derived-type defs must follow USE / IMPLICIT and precede their users.
    non_dtd = [c for c in spec.children if c not in dtds]
    ins = 0
    for i, c in enumerate(non_dtd):
        if isinstance(c, (f03.Use_Stmt, f03.Implicit_Part)):
            ins = i + 1
    new_content = non_dtd[:ins] + ordered + non_dtd[ins:]
    spec.content[:] = new_content
    for c in new_content:
        c.parent = spec


def _redirect_uses(program: f03.Program, old_mod: str, new_mod: str) -> None:
    """Rewrite every ``USE old_mod[...]`` to ``USE new_mod[...]`` (its symbols
    now live in ``new_mod`` after a module merge); a self-``USE`` of the merged
    module is dropped."""
    for use in walk(program, f03.Use_Stmt):
        nm = ast_utils.atmost_one(ast_utils.children_of_type(use, f03.Name))
        if nm is None or str(nm).lower() != old_mod.lower():
            continue
        enclosing = _module_name_of(use)
        if enclosing == new_mod.lower():
            remove_self(use)  # the symbols are now local to this module
        else:
            replace_node(
                use,
                f03.Use_Stmt(
                    re.sub(r"\b" + re.escape(old_mod) + r"\b", new_mod, str(use), count=1, flags=re.IGNORECASE)
                ),
            )


def _module_scope_declared_names(mod: f03.Module) -> set[str]:
    """Lower-cased names DECLARED at ``mod``'s own specification-part scope (module
    variables / named constants).  Names introduced only by ``USE`` (imports) or
    inside a contained procedure are excluded -- they are not module-scope
    definitions and would not clash as redefinitions on a merge."""
    spec = ast_utils.atmost_one(ast_utils.children_of_type(mod, f03.Specification_Part))
    if spec is None:
        return set()
    return {
        str(ent.children[0]).lower()
        for decl in ast_utils.children_of_type(spec, f03.Type_Declaration_Stmt)
        for ent in walk(decl, f03.Entity_Decl)
    }


def _rename_module_scope_entity(mod: f03.Module, old: str, new: str) -> None:
    """Rename a module-scope entity ``old`` -> ``new`` throughout ``mod`` (its
    declaration and every reference), skipping any contained procedure that
    declares its own ``old`` (a local shadow that binds to a different entity)."""
    old_l = old.lower()
    shadow = set()
    for sub in walk(mod, SCOPES):
        sp = ast_utils.atmost_one(ast_utils.children_of_type(sub, f03.Specification_Part))
        if sp is not None and any(
            str(ent.children[0]).lower() == old_l
            for decl in ast_utils.children_of_type(sp, f03.Type_Declaration_Stmt)
            for ent in walk(decl, f03.Entity_Decl)
        ):
            shadow.add(id(sub))
    for nm in list(walk(mod, f03.Name)):
        if str(nm).lower() != old_l:
            continue
        enc = find_ancestor(nm, SCOPES)
        if enc is not None and id(enc) in shadow:
            continue
        replace_node(nm, f03.Name(new))


def consolidate_arm_module(program: f03.Program, base_type: str, arm_type: str) -> bool:
    """Move the types, declarations and procedures of ``arm_type``'s module into ``base_type``'s and redirect
    every ``USE``, so that a retyped container creates no circular dependency. False if they already share
    a module."""
    base_mod = _module_of(program, base_type)
    arm_mod = _module_of(program, arm_type)
    if base_mod is None or arm_mod is None or base_mod is arm_mod:
        return False
    base_name, arm_name = _module_name(base_mod), _module_name(arm_mod)

    base_spec = ast_utils.singular(ast_utils.children_of_type(base_mod, f03.Specification_Part))
    arm_spec = ast_utils.atmost_one(ast_utils.children_of_type(arm_mod, f03.Specification_Part))

    # 0. Rename colliding arm entities first: sibling arm modules (ICON's Krylov backends) each carry a
    # private ``this_mod_name``.
    for nm in sorted(_module_scope_declared_names(arm_mod) & _module_scope_declared_names(base_mod)):
        _rename_module_scope_entity(arm_mod, nm, f"{nm}__{arm_name}")

    # 1. Move the declarations, ``USE``s PREPENDED: a ``USE`` after a type definition is illegal and
    # ``alias_specs`` misses it, dropping host-associated types (ICON's ``t_subset_range``).
    if arm_spec is not None:
        for child in list(arm_spec.children):
            if isinstance(child, f03.Implicit_Part):
                continue
            if isinstance(child, f03.Use_Stmt):
                use_name = ast_utils.atmost_one(ast_utils.children_of_type(child, f03.Name))
                if use_name is not None and str(use_name).lower() in (base_name, arm_name):
                    continue  # base symbols are already in scope post-merge
                remove_self(child)
                prepend_children(base_spec, child)
                continue
            remove_self(child)
            append_children(base_spec, child)

    # 2. Move the procedures: a new ``Module_Subprogram_Part`` goes BEFORE ``END MODULE``.
    arm_sub = ast_utils.atmost_one(ast_utils.children_of_type(arm_mod, f03.Module_Subprogram_Part))
    if arm_sub is not None:
        base_sub = ast_utils.atmost_one(ast_utils.children_of_type(base_mod, f03.Module_Subprogram_Part))
        subs = [c for c in arm_sub.children if isinstance(c, SCOPES)]
        if base_sub is None:
            for s in subs:
                remove_self(s)
            new_part = f03.Module_Subprogram_Part(
                get_reader("contains\n" + "\n".join(s.tofortran() for s in subs) + "\n")
            )
            end_stmt = ast_utils.singular(ast_utils.children_of_type(base_mod, f03.End_Module_Stmt))
            base_mod.content.insert(base_mod.children.index(end_stmt), new_part)
            new_part.parent = base_mod
        else:
            for s in subs:
                remove_self(s)
                append_children(base_sub, s)

    # 3. Redirect USEs, drop the emptied arm module, order the merged types.
    remove_self(arm_mod)
    _redirect_uses(program, arm_name, base_name)
    # A self-``USE`` of the base module, left from before the merge, is rejected by compilers.
    for use in list(walk(base_mod, f03.Use_Stmt)):
        use_name = ast_utils.atmost_one(ast_utils.children_of_type(use, f03.Name))
        if use_name is not None and str(use_name).lower() == base_name:
            remove_self(use)
    _toposort_type_defs(base_spec)

    # 4. Retyped dummies and components elsewhere (ICON's ``t_patch%comm_pat_*``) may not import the
    # arm type, so import it at module level.
    arm_l = arm_type.lower()
    for mod in walk(program, f03.Module):
        if _module_name(mod) == base_name:
            continue
        if any(
            len(ts.children) > 1 and str(ts.children[1]).lower() == arm_l for ts in walk(mod, f03.Declaration_Type_Spec)
        ):
            _ensure_use(mod, base_name, arm_type)
    return True


def monomorphize_auto(program: f03.Program, stack_slots: bool = False) -> MonomorphizationStats:
    """Discover and collapse every soundly-monomorphisable single-level abstract
    dispatch axis in ``program``, in place -- the default, spec-free pass.

    Returns the per-strategy rewrite counts (all-zero when the program has no
    live abstract dispatch with a concrete arm present, the common case)."""
    axes = discover_axes(program)
    if not axes:
        return MonomorphizationStats()
    logger.debug(
        "monomorphize: auto-collapsing %d axis(es): %s", len(axes), ", ".join(f"{a.base}->{a.strategy}" for a in axes)
    )
    # Arm types per ladder axis, read before the rewrite drops the bindings. Ladders call per-arm
    # procedures from the base module, so every arm module must be consolidated like a retype's.
    ladder_arms = {}
    for axis in axes:
        if axis.strategy == LADDER:
            plans = analyze(program, only_bases=[axis.base])
            if plans:
                ladder_arms[axis.base] = [arm.type_name for arm in plans[0].arms]
    stats = monomorphize(program, MonomorphizationSpec(axes), stack_slots=stack_slots)
    # Co-locate arms with their base module to avoid a circular ``USE``.
    merged = False
    for axis in axes:
        arms = (
            [axis.concrete] if axis.strategy == RETYPE and axis.concrete is not None else ladder_arms.get(axis.base, [])
        )
        for arm in arms:
            if consolidate_arm_module(program, axis.base, arm):
                logger.debug("monomorphize: consolidated arm `%s` into base `%s`'s module", arm, axis.base)
                merged = True
    if merged:
        # The base may now precede a module it gained from the arm, and ``alias_specs`` needs topological
        # order, else re-exported host types are dropped ("used before defined").
        keep_sorted_used_modules(program)
    return stats
