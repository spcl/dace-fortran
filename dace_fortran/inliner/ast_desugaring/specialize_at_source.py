# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Specialize a *named* set of subprograms to their call sites by source-level inlining.

Why not HLFIR inline-all: ICON's halo ``sync_patch_array`` wrappers rebind ``p_pat => p_patch%comm_pat_<X>``
under an ``IF (typ==N)`` ladder, which ``hlfir-rewrite-pointer-assigns`` rejects before HLFIR inlining could
fold it. Inlining at the source lets each call site's constant ``typ`` collapse the ladder first.

A call the splice cannot express soundly is left untouched, never miscompiled.
"""

import logging
import re
from collections.abc import Callable, Iterable
from typing import NamedTuple, Union

from fparser.two import Fortran2003 as f03
from fparser.two.utils import BlockBase, StmtBase, walk

from dace_fortran.inliner import ast_utils
from dace_fortran.inliner.ast_desugaring import analysis, pruning, types, utils
from dace_fortran.inliner.ast_desugaring.monomorphize import parse_program
from dace_fortran.inliner.ast_utils import children_of_type

logger = logging.getLogger(__name__)

#: Whole-word match: ``arr`` must not hit inside ``arr_g``.
_IDENT = r"(?<![A-Za-z0-9_])({names})(?![A-Za-z0-9_])"

#: Inline rounds before assuming a cycle.
_MAX_ROUNDS = 256

#: Stands in for an omitted optional. A live occurrence after folding abandons the inline.
_ABSENT = "f2dace_absent_arg"


#: Keyword-argument name position (``(kw =``): the CALLEE's parameter name, never substituted.
_KW_BEFORE = re.compile(r"[(,]\s*$")
_KW_AFTER = re.compile(r"^\s*=(?!=)")

#: After ``%`` a name is a component or binding, so renaming it would invent a non-existent one.
_COMP_BEFORE = re.compile(r"%\s*$")


def _subst(text: str, mapping: dict[str, str]) -> str:
    """Replace whole-word keys (case-insensitive) in one pass, skipping keyword-argument names and
    ``%`` selectors. Relies on fparser serialising one statement per line."""
    if not mapping:
        return text
    lower = {k.lower(): v for k, v in mapping.items()}
    pat = re.compile(_IDENT.format(names="|".join(re.escape(k) for k in lower)), re.IGNORECASE)

    def repl(m: "re.Match") -> str:
        before = text[max(0, m.start() - 16) : m.start()]
        if _KW_BEFORE.search(before) and _KW_AFTER.match(text[m.end() : m.end() + 4]):
            return m.group(1)
        if _COMP_BEFORE.search(before):
            return m.group(1)
        return lower[m.group(1).lower()]

    return pat.sub(repl, text)


#: ``OPTIONAL`` as a whole attribute word in a declaration's attribute list.
_OPTIONAL_ATTR = re.compile(r"(?i)(?:^|,)\s*OPTIONAL\s*(?:,|$)")


def _optional_dummy_names(callee_spec: f03.Base | None, dummies: set[str]) -> set[str]:
    """The ``dummies`` declared ``OPTIONAL``. Matched on the declaration text: an ``isinstance`` against
    fparser's dynamically built ``Attr_Spec_List`` silently misses."""
    opt: set[str] = set()
    if callee_spec is None:
        return opt
    for decl in children_of_type(callee_spec, f03.Type_Declaration_Stmt):
        lhs, sep, _ = str(decl).partition("::")
        if not sep or not _OPTIONAL_ATTR.search(lhs):
            continue
        for ed in walk(decl, f03.Entity_Decl):
            nm = next(iter(children_of_type(ed, f03.Name)), None)
            if nm is not None and str(nm).lower() in dummies:
                opt.add(str(nm).lower())
    return opt


#: Actuals that stay one operand wherever the dummy stood. Any other expression is parenthesised.
_PRIMARIES = (
    f03.Name,
    f03.Data_Ref,
    f03.Part_Ref,
    f03.Array_Element,
    f03.Array_Section,
    f03.Function_Reference,
    f03.Intrinsic_Function_Reference,
    f03.Structure_Constructor,
    f03.Array_Constructor,
    f03.Parenthesis,
    f03.Char_Literal_Constant,
    *types.LITERAL_CLASSES,
)


def _actual_text(actual: f03.Base | str) -> str:
    return str(actual) if isinstance(actual, (str, *_PRIMARIES)) else f"({actual})"


class DummyBinding(NamedTuple):
    present: dict[str, str]
    absent: set[str]


def _bind_actuals_to_dummies(call: f03.Call_Stmt, dummies: list[str], optionals: set[str]) -> DummyBinding | None:
    """Dummies bound to actual texts, and the omitted optionals (also those forwarding the absent marker).
    ``None`` when a non-optional dummy is unsupplied."""
    _, arglist = call.children
    actuals = list(arglist.children) if arglist is not None else []
    present: dict[str, str] = {}
    pos = 0
    for a in actuals:
        if isinstance(a, f03.Actual_Arg_Spec):
            kw, val = a.children
            present[str(kw).lower()] = _actual_text(val)
        else:
            if pos >= len(dummies):
                return None
            present[dummies[pos].lower()] = _actual_text(a)
            pos += 1
    absent: set[str] = set()
    for d in dummies:
        dl = d.lower()
        if dl not in present:
            if dl not in optionals:
                return None
            absent.add(dl)
        elif present[dl].strip().lower() == _ABSENT:
            del present[dl]
            absent.add(dl)
    return DummyBinding(present, absent)


def _statically_present(bound: dict[str, str], caller_sub: f03.Base | None, caller_spec: f03.Base | None) -> set[str]:
    """The bound dummies whose ``PRESENT`` is statically ``.TRUE.``: all but those bound to a bare
    reference to one of the CALLER's OPTIONAL dummies, which propagates absence (F2018 15.5.2.12).

    Folding those deleted ICON's ``ELSE start_level = 1`` default, so the loop read out of bounds."""
    if caller_sub is None:
        return set(bound)
    stmt = next(iter(children_of_type(caller_sub, (f03.Subroutine_Stmt, f03.Function_Stmt))), None)
    if stmt is None:
        return set(bound)
    dummies = {d.lower() for d in ast_utils.dummy_arg_names_of_stmt(stmt)}
    caller_optionals = _optional_dummy_names(caller_spec, dummies)
    return {d for d, actual in bound.items() if actual.strip().lower() not in caller_optionals}


def _fold_optionals(text: str, present: set[str], absent: set[str]) -> str:
    """Fold ``PRESENT``/``SIZE`` of dummies with statically known presence, before the names are
    substituted away. ``SIZE`` of an absent field is 0."""
    for d in present:
        text = re.sub(r"(?i)\bPRESENT\s*\(\s*" + re.escape(d) + r"\s*\)", ".TRUE.", text)
    for d in absent:
        text = re.sub(r"(?i)\bPRESENT\s*\(\s*" + re.escape(d) + r"\s*\)", ".FALSE.", text)
        text = re.sub(r"(?i)\bSIZE\s*\(\s*" + re.escape(d) + r"\s*(,[^()]*)?\)", "0", text)
    return text


def _drop_absent_actuals(text: str) -> str:
    """Drop ``keyword = <absent>`` actuals and their commas."""
    s = _ABSENT
    text = re.sub(r",\s*\w+\s*=\s*" + s + r"\b", "", text)  # ", kw=absent" (not first)
    text = re.sub(r"\b\w+\s*=\s*" + s + r"\s*,\s*", "", text)  # "kw=absent, " (first)
    return re.sub(r"\(\s*\w+\s*=\s*" + s + r"\s*\)", "()", text)  # sole arg


def _drop_calls_passing_absent(text: str) -> str:
    """Drop ``CALL``s still passing the absent marker positionally: passing an absent optional to a
    non-optional dummy is invalid, so in this copy such a call is dead."""
    if _ABSENT not in text:
        return text
    kept = []
    for line in text.splitlines():
        if _ABSENT in line and re.search(r"\bCALL\b", line, re.IGNORECASE):
            continue
        kept.append(line)
    return "\n".join(kept)


def _carry_uses(callee_sub: f03.Base) -> list[str]:
    """``USE`` text the spliced body needs in the caller: the callee's, its module's (host association)
    and a whole-module ``USE <callee_module>`` for module-level siblings and variables."""
    uses: list[str] = []
    spec = next(iter(children_of_type(callee_sub, f03.Specification_Part)), None)
    if spec is not None:
        uses.extend(str(u) for u in children_of_type(spec, f03.Use_Stmt))
    mod = utils.find_ancestor(callee_sub, f03.Module)
    if mod is not None:
        mspec = next(iter(children_of_type(mod, f03.Specification_Part)), None)
        if mspec is not None:
            uses.extend(str(u) for u in children_of_type(mspec, f03.Use_Stmt))
        mstmt = next(iter(children_of_type(mod, f03.Module_Stmt)), None)
        modname = str(mstmt.children[1]) if mstmt is not None else None
        if modname:
            uses.append(f"USE {modname}")
    return uses


def _local_decls(callee_spec: f03.Base | None, dummies: set[str]) -> list[f03.Base]:
    """The callee's non-dummy declarations, which the caller has to declare."""
    if callee_spec is None:
        return []
    out: list[f03.Base] = []
    for decl in children_of_type(callee_spec, f03.Type_Declaration_Stmt):
        decl_names = {str(n).lower() for ed in walk(decl, f03.Entity_Decl) for n in children_of_type(ed, f03.Name)}
        if decl_names and decl_names.isdisjoint(dummies):
            out.append(decl)
    return out


#: Whole-line ``name = .TRUE./.FALSE.``.
_LOGICAL_LIT_ASSIGN = re.compile(r"(?im)^[ \t]*([A-Za-z]\w*)[ \t]*=[ \t]*(\.TRUE\.|\.FALSE\.)[ \t]*$")


def _fold_logical_literal_locals(exec_text: str) -> str:
    """Propagate a local assigned a logical literal exactly once (``lsend = PRESENT(send)``) into its
    uses, so the branch pruner can resolve guards written through it. Needs no alias map."""
    counts: dict[str, int] = {}
    lit: dict[str, str] = {}
    for m in _LOGICAL_LIT_ASSIGN.finditer(exec_text):
        nm = m.group(1).lower()
        counts[nm] = counts.get(nm, 0) + 1
        lit[nm] = m.group(2)
    const = {nm: lit[nm] for nm, c in counts.items() if c == 1}
    if not const:
        return exec_text
    kept = [
        line
        for line in exec_text.splitlines()
        if not ((assign := _LOGICAL_LIT_ASSIGN.match(line)) and assign.group(1).lower() in const)
    ]
    return _subst("\n".join(kept), const)


class ReparsedFragment(NamedTuple):
    specification: list[f03.Base]
    execution: list[f03.Base]


def _reparse_fragment(uses: list[str], decls: list[str], exec_text: str) -> ReparsedFragment:
    """Reparse carried ``USE``s, renamed declarations and substituted body, pruning dead branches."""
    # Without this a dead arm's ``_ABSENT`` marker would abandon the inline. The full const propagation
    # cannot run here: the ``USE``d modules are absent from the fragment.
    exec_text = _fold_logical_literal_locals(exec_text)
    # Fortran statement order: USE, then IMPLICIT, then declarations, then body.
    head = "\n".join([*uses, "implicit none", *decls])
    text = f"module zz_inl_m\ncontains\nsubroutine zz_inl_s\n{head}\n{exec_text}\nend subroutine\nend module\n"
    prog = parse_program(text)
    pruning.prune_branches(prog, alias_map={})
    sub = next(iter(walk(prog, (f03.Subroutine_Subprogram,))))
    spec = next(iter(children_of_type(sub, f03.Specification_Part)), None)
    expart = next(iter(children_of_type(sub, f03.Execution_Part)), None)
    spec_children = list(spec.children) if spec is not None else []
    exec_children = list(expart.children) if expart is not None else []
    return ReparsedFragment(spec_children, exec_children)


def _returns_early(frag_exec: list[f03.Base]) -> bool:
    """Drop a ``RETURN`` that ends the body. True when a live ``RETURN`` remains: spliced into the caller it
    would leave the caller."""
    if frag_exec and isinstance(frag_exec[-1], f03.Return_Stmt):
        frag_exec.pop()
    return any(walk(c, f03.Return_Stmt) for c in frag_exec)


def _fragment_has_absent(frag_spec: list[f03.Base], frag_exec: list[f03.Base]) -> bool:
    """Whether live code still uses an omitted optional, which this specialization cannot express."""
    return any(_ABSENT in str(c) for c in frag_exec) or any(_ABSENT in str(c) for c in frag_spec)


def _enclosing_module_name(node: f03.Base) -> str | None:
    """Lower-cased name of the MODULE lexically containing ``node``, or None."""
    mod = utils.find_ancestor(node, f03.Module)
    if mod is None:
        return None
    mstmt = next(iter(children_of_type(mod, f03.Module_Stmt)), None)
    return str(mstmt.children[1]).lower() if mstmt is not None else None


def _merge_into_caller_spec(caller_spec: f03.Base, frag_spec: list[f03.Base]) -> None:
    """Merge the fragment's ``USE``s (prepended, deduplicated) and declarations into the caller's spec
    part. A ``USE`` of the caller's own module is skipped: invalid, and already host-associated."""
    own_module = _enclosing_module_name(caller_spec)
    existing = {str(c).strip().lower() for c in caller_spec.children}
    for node in frag_spec:
        if str(node).strip().lower() in existing:
            continue
        if isinstance(node, f03.Use_Stmt):
            used = next(iter(children_of_type(node, f03.Name)), None)
            if own_module is not None and used is not None and str(used).lower() == own_module:
                continue
            utils.prepend_children(caller_spec, node)
        elif isinstance(node, f03.Type_Declaration_Stmt):
            utils.append_children(caller_spec, node)
        # The harness's ``implicit none`` is dropped: the caller has its own policy.
        existing.add(str(node).strip().lower())


_CALLER_CLASSES = (f03.Subroutine_Subprogram, f03.Function_Subprogram, f03.Main_Program)


def _renamed_locals(local_decls: list[f03.Base], suffix: str) -> dict[str, str]:
    """``{local: unique name}``, so callee locals cannot clash with caller names."""
    return {
        str(nm): f"{nm!s}_{suffix}"
        for decl in local_decls
        for ed in walk(decl, f03.Entity_Decl)
        if (nm := next(iter(children_of_type(ed, f03.Name)), None)) is not None
    }


def _bound_body(
    callee_exec: f03.Base,
    binding: DummyBinding,
    rename: dict[str, str],
    caller_sub: f03.Base,
    caller_spec: f03.Base,
) -> str:
    """The callee body text with actuals, the absent marker and unique local names substituted."""
    bound, absent = binding
    # Fold PRESENT/SIZE before the names are substituted away.
    text = _fold_optionals(str(callee_exec), _statically_present(bound, caller_sub, caller_spec), absent)
    mapping = {**bound, **dict.fromkeys(absent, _ABSENT), **rename}
    return _drop_calls_passing_absent(_drop_absent_actuals(_subst(text, mapping)))


def _inline_one_call(call: f03.Call_Stmt, callee_sub: f03.Base, counter: int) -> bool:
    """Splice ``callee_sub``'s body into ``call``'s site with the actuals bound.
    Returns True on success, False when the call shape is left untouched."""
    callee_stmt = next(iter(children_of_type(callee_sub, (f03.Subroutine_Stmt,))), None)
    if callee_stmt is None:
        return False
    dummies = ast_utils.dummy_arg_names_of_stmt(callee_stmt)
    callee_spec0 = next(iter(children_of_type(callee_sub, f03.Specification_Part)), None)
    optionals = _optional_dummy_names(callee_spec0, {d.lower() for d in dummies})
    binding = _bind_actuals_to_dummies(call, dummies, optionals)
    if binding is None:
        return False

    caller_sub = utils.find_ancestor(call, _CALLER_CLASSES)
    if caller_sub is None:
        return False
    caller_spec = next(iter(children_of_type(caller_sub, f03.Specification_Part)), None)
    if caller_spec is None:
        return False

    callee_spec = next(iter(children_of_type(callee_sub, f03.Specification_Part)), None)
    callee_exec = next(iter(children_of_type(callee_sub, f03.Execution_Part)), None)
    if callee_exec is None:
        # Nothing to inline (a stub body); just drop the call.
        utils.remove_self(call)
        return True

    local_decls = _local_decls(callee_spec, {d.lower() for d in dummies})
    rename = _renamed_locals(local_decls, f"inl{counter}")
    exec_text = _bound_body(callee_exec, binding, rename, caller_sub, caller_spec)

    decl_texts = [_subst(str(d), rename) for d in local_decls]
    uses = _carry_uses(callee_sub)

    frag_spec, frag_exec = _reparse_fragment(uses, decl_texts, exec_text)
    if _returns_early(frag_exec) or _fragment_has_absent(frag_spec, frag_exec):
        return False
    if not frag_exec:
        utils.remove_self(call)
        return True

    _merge_into_caller_spec(caller_spec, frag_spec)
    utils.replace_node(call, frag_exec)
    return True


def _hoist_point(ref: f03.Base) -> f03.Base | None:
    """The statement or construct that the body of the function referenced by ``ref`` goes in front of.
    None unless the reference is evaluated exactly once each time control reaches that point, which excludes
    ``DO WHILE`` and ``ELSE IF`` conditions, the action of a one-line ``IF`` and ``WHERE``/``FORALL``."""
    stmt = ref
    while stmt is not None and not isinstance(stmt, StmtBase):
        stmt = stmt.parent
    if stmt is None or isinstance(stmt.parent, f03.If_Stmt):
        return None
    if utils.find_ancestor(stmt, (f03.Where_Construct, f03.Forall_Construct)) is not None:
        return None
    if isinstance(stmt, (f03.Nonlabel_Do_Stmt, f03.Label_Do_Stmt)):
        control = next(iter(children_of_type(stmt, f03.Loop_Control)), None)
        if control is None or control.children[1] is None:
            return None
        anchor = stmt.parent
    elif isinstance(stmt, (f03.If_Then_Stmt, f03.Select_Case_Stmt)):
        anchor = stmt.parent
    elif isinstance(stmt, (f03.Else_If_Stmt, f03.Case_Stmt, f03.Where_Stmt, f03.Forall_Stmt)):
        return None
    else:
        anchor = stmt
    return anchor if isinstance(anchor.parent, (f03.Execution_Part, BlockBase)) else None


def _inline_one_funcref(ref: f03.Base, callee_sub: f03.Base, counter: int) -> bool:
    """Splice a FUNCTION body in before the statement referencing it, and replace the reference with the
    renamed, caller-declared result variable."""
    func_stmt = next(iter(children_of_type(callee_sub, (f03.Function_Stmt,))), None)
    if func_stmt is None:
        return False
    dummies = ast_utils.dummy_arg_names_of_stmt(func_stmt)
    callee_spec = next(iter(children_of_type(callee_sub, f03.Specification_Part)), None)
    optionals = _optional_dummy_names(callee_spec, {d.lower() for d in dummies})
    binding = _bind_actuals_to_dummies(ref, dummies, optionals)
    if binding is None:
        return False

    callee_exec = next(iter(children_of_type(callee_sub, f03.Execution_Part)), None)
    if callee_exec is None:
        return False
    anchor = _hoist_point(ref)
    if anchor is None:
        return False
    caller_sub = utils.find_ancestor(anchor, _CALLER_CLASSES)
    if caller_sub is None:
        return False
    caller_spec = next(iter(children_of_type(caller_sub, f03.Specification_Part)), None)
    if caller_spec is None:
        return False

    result_name = utils.function_result_name(func_stmt)
    local_decls = _local_decls(callee_spec, {d.lower() for d in dummies})
    rename = _renamed_locals(local_decls, f"fn{counter}")
    result_repl = rename.get(result_name)
    if result_repl is None:
        # An implicit-typed result cannot be re-declared in the caller.
        return False

    exec_text = _bound_body(callee_exec, binding, rename, caller_sub, caller_spec)

    decl_texts = [_subst(str(d), rename) for d in local_decls]
    frag_spec, frag_exec = _reparse_fragment(_carry_uses(callee_sub), decl_texts, exec_text)
    if _returns_early(frag_exec) or _fragment_has_absent(frag_spec, frag_exec):
        return False

    _merge_into_caller_spec(caller_spec, frag_spec)
    utils.replace_node(anchor, (*frag_exec, anchor))
    utils.replace_node(ref, f03.Name(result_repl))
    return True


def _target_defs(ast: f03.Program, want: set[str], stmt_type: Union[type, tuple[type, ...]]) -> dict[str, f03.Base]:
    """``{target name: definition}``. Fallback for a call landing outside the alias scope: an inlined
    wrapper's forwarded ``CALL mixprec`` has no local ``USE`` of ``mo_sync``."""
    out: dict[str, f03.Base] = {}
    for sub in walk(ast, (f03.Subroutine_Subprogram, f03.Function_Subprogram)):
        stmt = next(iter(children_of_type(sub, stmt_type)), None)
        if stmt is None:
            continue
        nm = (utils.find_name_of_stmt(stmt) or "").lower()
        if nm in want and nm not in out:
            out[nm] = sub
    return out


def _resolve_target_callee(
    procname: f03.Name,
    alias_map: types.SPEC_TABLE,
    want: set[str],
    target_defs: dict[str, f03.Base],
    stmt_type: Union[type, tuple[type, ...]],
) -> f03.Base | None:
    """The target definition a call names: through the local alias scope (``USE`` renames), else by name."""
    spec = analysis.search_real_local_alias_spec(procname, alias_map)
    if spec is not None and spec in alias_map:
        callee_stmt = alias_map[spec]
        if isinstance(callee_stmt, stmt_type):
            callee_name = (utils.find_name_of_stmt(callee_stmt) or "").lower()
            is_target = callee_name in want or procname.string.lower() in want
            if is_target and isinstance(callee_stmt.parent, (f03.Subroutine_Subprogram, f03.Function_Subprogram)):
                return callee_stmt.parent
    return target_defs.get(procname.string.lower())


def inline_named(
    ast: f03.Program,
    targets: Iterable[str],
    *,
    ref_types: Union[type, tuple[type, ...]],
    stmt_type: Union[type, tuple[type, ...]],
    inline_one: Callable[[f03.Base, f03.Base, int], bool],
) -> int:
    """Fixpoint driver of both inliners: re-walk the mutating AST until a round inlines nothing."""
    want = {t.lower() for t in targets}
    if not want:
        return 0
    inlined = 0
    for _ in range(_MAX_ROUNDS):
        alias_map = analysis.alias_specs(ast)
        target_defs = _target_defs(ast, want, stmt_type)
        progressed = False
        for ref in list(walk(ast, ref_types)):
            if ref.parent is None:
                continue  # already spliced away this round
            name = ref.children[0]
            if not isinstance(name, f03.Name):
                continue  # type-bound or indirect
            callee_sub = _resolve_target_callee(name, alias_map, want, target_defs, stmt_type)
            if callee_sub is None:
                continue
            if inline_one(ref, callee_sub, inlined):
                inlined += 1
                progressed = True
                break  # re-walk: the AST mutated
        if not progressed:
            break
    return inlined


def inline_named_functions(ast: f03.Program, targets: Iterable[str]) -> int:
    """Inline references to FUNCTIONs in ``targets`` (used as expressions) into
    their enclosing statement.  Returns the number of references inlined."""
    # fparser cannot tell a call from an array index, so ``Part_Ref``s are walked too. Only names
    # resolving to a target function are touched.
    return inline_named(
        ast,
        targets,
        ref_types=(f03.Function_Reference, f03.Part_Ref),
        stmt_type=f03.Function_Stmt,
        inline_one=_inline_one_funcref,
    )


def inline_named_subprograms(ast: f03.Program, targets: Iterable[str]) -> int:
    """Inline every call to a ``targets`` subroutine (resolve generics first), to a fixpoint so that
    targets calling targets flatten. Returns the number of call sites inlined."""
    return inline_named(
        ast,
        targets,
        ref_types=f03.Call_Stmt,
        stmt_type=f03.Subroutine_Stmt,
        inline_one=_inline_one_call,
    )


class SpecializedCounts(NamedTuple):
    subprograms: int
    functions: int


def specialize_at_source(ast: f03.Program, targets: Iterable[str]) -> SpecializedCounts:
    """Inline every SUBROUTINE call and FUNCTION reference to ``targets``. No-op when empty."""
    n_sub = inline_named_subprograms(ast, targets)
    n_fun = inline_named_functions(ast, targets)
    # A surviving target call carries its runtime-selected construct into the bridge.
    want = {t.lower() for t in targets}
    survivors = sorted(
        {
            c.children[0].string.lower()
            for c in walk(ast, f03.Call_Stmt)
            if isinstance(c.children[0], f03.Name) and c.children[0].string.lower() in want
        }
    )
    if survivors:
        logger.warning(
            "specialize_at_source: %d TARGET call(s) NOT inlined (will block lowering): %s", len(survivors), survivors
        )
    return SpecializedCounts(n_sub, n_fun)
