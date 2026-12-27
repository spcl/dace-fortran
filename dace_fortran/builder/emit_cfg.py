# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Control-flow emission: assigns, loops, whiles and conditionals. The compute itself lives in ``emit_tasklet``."""

from __future__ import annotations

import ast
import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Sequence
from functools import partial
from itertools import pairwise
from typing import TYPE_CHECKING, NamedTuple, cast

import dace
from dace import InterstateEdge
from dace.sdfg.nodes import AccessNode, Tasklet
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState

from dace_fortran.builder.access import (
    acc,
    array_read_to_dace_expr,
    collect_indirect,
    find_array_subscripts,
    indirect_exprs,
    indirect_to_dace,
    iter_view_dim_map,
    materialize_indirect_view_sources,
    resolve_object_member,
    resolve_object_member_expr,
    sdfg_is_len1_array,
    storage_names,
)
from dace_fortran.builder.context import Ctx
from dace_fortran.builder.descriptors import auto_declare_synth, declare_synth_array, is_character_data
from dace_fortran.builder.emit_tasklet import assign_reads_array, emit_complex_component_assign, emit_tasklet
from dace_fortran.builder.records import AccessLike, NodeLike, SyntheticNode, SyntheticVar

if TYPE_CHECKING:
    from dace_fortran.builder import SDFGBuilder

_DACE_CAST_RE = re.compile(r"dace\.(?:int32|int64|float32|float64)\(")


#: Calls whose result is an integer, and calls whose result is real; any other call has the kind of its arguments.
_INTEGER_CALLS = frozenset({"int", "int8", "int16", "int32", "int64", "int_floor", "len"})
_REAL_CALLS = frozenset(
    {"float", "float32", "float64", "sqrt", "exp", "exp2", "log", "log2", "log10", "sin", "cos", "tan"}
    | {"asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh"}
)
_PROMOTING_CALLS = frozenset({"abs", "Abs", "min", "max", "Min", "Max", "FtnMod", "FtnModulo", "Mod"})


def truncate_integer_divisions(expr: str, is_integer: Callable[[str], bool | None]) -> str:
    """Spell every integer ``/`` in ``expr`` as Fortran truncating division, since DaCe reads ``/`` in a symbolic
    expression as true division. A real ``/`` stays.

    :param is_integer: whether a name holds integers, ``None`` for an unknown name.
    :raises NotImplementedError: a ``/`` that is neither provably integer nor provably real.
    """
    if "/" not in expr:
        return expr

    def promoted(kinds: Iterable[bool | None]) -> bool | None:
        """One real operand makes the result real, only integers make it an integer."""
        kinds = list(kinds)
        return False if False in kinds else None if None in kinds else True

    def integral(node: ast.AST) -> bool | None:
        if isinstance(node, ast.Constant):
            return isinstance(node.value, int)
        if isinstance(node, ast.Name):
            return is_integer(node.id)
        if isinstance(node, ast.Subscript):
            return integral(node.value)
        if isinstance(node, ast.UnaryOp):
            return isinstance(node.op, ast.Not) or integral(node.operand)
        if isinstance(node, ast.BinOp):
            # Children first, so a division still standing here is a real one
            return False if isinstance(node.op, ast.Div) else promoted([integral(node.left), integral(node.right)])
        if isinstance(node, (ast.Compare, ast.BoolOp)):
            return True
        if isinstance(node, ast.IfExp):
            return promoted([integral(node.body), integral(node.orelse)])
        if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute)):
            name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr
            if name in _INTEGER_CALLS or name in _REAL_CALLS:
                return name in _INTEGER_CALLS
            if name in _PROMOTING_CALLS:
                return promoted(map(integral, node.args))
        return None

    class Truncate(ast.NodeTransformer):
        def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
            self.generic_visit(node)
            if not isinstance(node.op, ast.Div):
                return node
            kind = promoted([integral(node.left), integral(node.right)])
            if kind is None:
                raise NotImplementedError(
                    f"division {ast.unparse(node)!r} in {expr!r}: neither provably integer, which Fortran truncates, "
                    "nor provably real"
                )
            if not kind:
                return node
            a, b = ast.unparse(node.left), ast.unparse(node.right)
            return ast.parse(f"int_floor(({a}) - FtnMod({a}, {b}), {b})", mode="eval").body

    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise NotImplementedError(f"cannot tell integer from real division in {expr!r}: {exc.msg}") from exc
    return ast.unparse(Truncate().visit(tree))


def _is_integer_name(builder: SDFGBuilder, ctx: Ctx, name: str) -> bool | None:
    """Whether the symbol or container ``name`` holds integers, ``None`` when the SDFG has no such name."""
    if name in ctx.iter_map or name in ctx.iter_map.values():
        return True
    if name in ctx.sdfg.symbols:
        return ctx.sdfg.symbols[name] in dace.dtypes.INTEGER_TYPES
    if name in ctx.sdfg.arrays:
        return ctx.sdfg.arrays[name].dtype in dace.dtypes.INTEGER_TYPES
    if name in builder.symbols:
        return builder.symbols[name].dtype.startswith("int")
    return None


def _strip_dace_casts(expr: str) -> str:
    """Drop ``dace.<dtype>(...)`` casts from an interstate expression, where ``dace`` would be a free symbol. The target
    symbol's dtype does the conversion.
    """
    if not isinstance(expr, str) or "dace." not in expr:
        return expr
    while True:
        m = _DACE_CAST_RE.search(expr)
        if not m:
            return expr
        open_paren = m.end() - 1
        depth, i = 0, open_paren
        while i < len(expr):
            if expr[i] == "(":
                depth += 1
            elif expr[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if i >= len(expr):
            return expr  # unbalanced -- leave as-is
        expr = expr[: m.start()] + "(" + expr[open_paren + 1 : i] + ")" + expr[i + 1 :]


def _anchor_views_referenced_in_expr(
    builder: SDFGBuilder, expr: str, region: ControlFlowRegion, pre: SDFGState
) -> SDFGState:
    """Give every ``view_alias`` named in ``expr`` an AccessNode upstream of the interstate edge carrying it, else
    framecode synthesises an unlinked one and ``get_view_edge`` fails. Returns the state to chain from.
    """
    if not isinstance(expr, str):
        return pre
    # A name is referenced iff it is one of the expression's maximal word runs (what ``\bname\b`` matches).
    words = dict.fromkeys(re.findall(r"\w+", expr))
    referenced = [nm for nm in words if (arr := builder.arrays.get(nm)) is not None and arr.role == "view_alias"]
    if not referenced:
        return pre
    anchor = region.add_state(f"view_anchor_{builder.nid()}")
    region.add_edge(pre, anchor, InterstateEdge())
    for nm in referenced:
        acc(builder, anchor, nm)
    return anchor


def _rewrite_section_aliases_in_expr(builder: SDFGBuilder, expr: str) -> str:
    """Rewrite ``dummy[i, j]`` of section aliases to ``source[i, j, k]``, since the dummy has no descriptor. Input
    subscripts are 0-based, the ``view_dim_map`` scalar slots Fortran-based.
    """
    if not isinstance(expr, str):
        return expr
    # Phantom object-alias members must be rewritten before the section aliases.
    expr = resolve_object_member_expr(builder, expr)
    if "[" not in expr:
        return expr
    section_dummies = {nm for nm, v in builder.arrays.items() if v.role == "section_alias"}
    if not section_dummies:
        return expr

    matches = list(find_array_subscripts(expr, builder.arrays, partial(resolve_object_member, builder)))
    if not matches:
        return expr
    out = expr
    for start, end, arr, parts in reversed(matches):
        if arr not in section_dummies:
            continue
        v = builder.arrays[arr]
        new_parts = []
        for src_dim, slot, dummy_dim in iter_view_dim_map(v.view_dim_map):
            if dummy_dim is not None:
                new_parts.append(parts[dummy_dim] if dummy_dim < len(parts) else "0")
            else:
                new_parts.append(f"({slot}) - offset_{v.view_source}_d{src_dim}")
        out = out[:start] + f"{v.view_source}[{', '.join(new_parts)}]" + out[end:]
    return out


def _tasklet_accesses(state: SDFGState) -> tuple[set[str], set[str]]:
    """The containers tasklets of ``state`` read, and those they write."""
    reads: set[str] = set()
    writes: set[str] = set()
    for node in state.nodes():
        if isinstance(node, AccessNode):
            if any(isinstance(e.src, Tasklet) for e in state.in_edges(node)):
                writes.add(node.data)
            if any(isinstance(e.dst, Tasklet) for e in state.out_edges(node)):
                reads.add(node.data)
    return reads, writes


def emit_assign(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Scalar or symbol assignment: a symbol becomes an interstate assignment in a new state, an array target or a RHS
    reading an array element a tasklet, a plain scalar is queued on ``ctx.pending``.
    """
    # Synthetic scalars have no ``hlfir.declare``, so register them on first assign.
    auto_declare_synth(builder, n.target, ctx)
    if n.target in builder.symbols:
        # The bridge's ``n.expr`` holds bare names, so rebuild the subscripts (and ``name[0]`` for length-1 arrays). A
        # read nested in an index is staged into a symbol first, since an access names only symbols.
        if indirect_exprs(builder, n):
            ctx.flush(builder, region)
            ctx.ensure(region)
        indirect_syms = mint_indirect_syms(builder, ctx, region, n)
        rhs = array_read_to_dace_expr(builder, n, ctx.iter_map, ctx.sdfg, indirect_syms)
        rhs = _strip_dace_casts(rhs)
        rhs = truncate_integer_divisions(rhs, partial(_is_integer_name, builder, ctx))
        # Drop a symbol self-assignment (inlined ``blockno`` dummy): the edge would declare a local shadowing the free
        # symbol, a ``-Werror`` failure.
        if rhs.strip() == n.target:
            return
        ctx.flush(builder, region)
        ctx.ensure(region)
        dst = region.add_state(f"post_{n.target}_{builder.nid()}")
        region.add_edge(ctx.cur, dst, InterstateEdge(assignments={n.target: rhs}))
        ctx.cur = dst
        return
    if is_character_data(builder, n.target):
        # A CHARACTER target has no container.
        return
    if n.target in builder.complex_component_aliases:
        # Write to a complex-as-2-reals alias: read-modify-write in a tasklet.
        ctx.flush(builder, region)
        ctx.ensure(region)
        emit_complex_component_assign(builder, ctx.cur, n, builder.nid(), ctx.iter_map)
        return
    if n.target_is_array or assign_reads_array(n, builder.arrays):
        ctx.flush(builder, region)
        ctx.ensure(region)

        # The scheduler only honours RAW edges on shared access nodes, so force a new state if an earlier tasklet read
        # or wrote what this assign touches (cloudsc WAR violation). Mirror changes in ``_sibling_rw_hazard``, the
        # AST-list form.
        if isinstance(ctx.cur, SDFGState):
            prior_reads, prior_writes = _tasklet_accesses(ctx.cur)
            new_reads = {ac.array_name for ac in n.accesses if ac.is_read and ac.array_name in builder.arrays}
            new_writes = {n.target} if (n.target_is_array and n.target in builder.arrays) else set()
            new_writes |= {ac.array_name for ac in n.accesses if ac.is_write and ac.array_name in builder.arrays}
            # A reused scalar temp has the same hazard (NPB-LU read ``rho_i(i-1)`` for ``rho_i(i)``). Only the scalar
            # target counts: a scalar RAW is already serialised, and splitting on it would fragment every block.
            if n.target in builder.scalars:
                new_writes |= {n.target}
            # RAW, WAR, WAW.
            hazard = (new_reads & prior_writes) or (new_writes & prior_reads) or (new_writes & prior_writes)
            if hazard:
                ctx.new_state(builder, region, label=f"asn_{n.target}_{builder.nid()}")

        # Inside an IF body no batch path mints the indirect symbols.
        indirect_syms = mint_indirect_syms(builder, ctx, region, n)
        emit_tasklet(builder, ctx.cur, n, builder.nid(), ctx.iter_map, indirect_syms or None)
        return
    ctx.pending.append((n.target, n.expr))


def _guard_value(builder: SDFGBuilder, ctx: Ctx, region: ControlFlowRegion, n: NodeLike, expr: str) -> str:
    """``expr`` as a guard tasklet can read it. The tasklet has no inputs, so it only sees symbols: an expression with
    anything else (a scalar, an array element) is read here, on an interstate edge, into a symbol of its own.
    """
    if all(name in ctx.sdfg.symbols or name in ("max", "min") for name in re.findall(r"[A-Za-z_]\w*", expr)):
        return expr
    sym = f"__req_{builder.nid()}"
    emit_assign(builder, ctx, SyntheticNode(kind="assign", target=sym, expr=expr, accesses=list(n.accesses)), region)
    return sym


def emit_guard(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Trap with a message when an in-kernel re-ALLOCATE needs more than the caller's buffer holds, instead of writing
    out of bounds.
    """
    ctx.flush(builder, region)
    ctx.ensure(region)
    condition = _guard_value(builder, ctx, region, n, n.condition)
    msg = n.expr.replace("\\", "\\\\").replace("'", "\\'")
    # fflush before abort: abort does not flush stdio, so the message would be lost on a pipe (the
    # subprocess test reads it) without it.
    code = f"if {condition}:\n    printf('{msg}\\n')\n    fflush(0)\n    abort()\n"
    ctx.cur.add_tasklet(f"guard_{builder.nid()}", {}, {}, code).side_effects = True


def emit_lbound_guard(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Trap where an in-kernel ALLOCATE of a caller-owned array gives another lower bound than the offset in use:
    ``n.condition`` is the bound, ``n.target`` the offset symbol.
    """
    if n.target not in ctx.sdfg.symbols:  # the array is not part of the SDFG
        return
    known = builder.offset_values.get(n.target)
    offset = n.target if known is None else str(known)
    if n.condition == offset:
        return
    ctx.flush(builder, region)
    ctx.ensure(region)
    lower = _guard_value(builder, ctx, region, n, n.condition)
    msg = n.expr.replace("\\", "\\\\").replace("'", "\\'")
    msg += "gives lower bound %d, the caller buffer starts at %d, which is unsupported; aborting\\n"
    code = f"if {lower} != {offset}:\n    printf('{msg}', int({lower}), int({offset}))\n"
    ctx.cur.add_tasklet(f"guard_{builder.nid()}", {}, {}, code + "    fflush(0)\n    abort()\n").side_effects = True


def emit_symbol_init(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Stage a position-array read ``arr(consts)`` used as index, bound or extent into symbol ``n.target`` on an
    interstate edge, since a subset cannot hold a data lookup.
    """
    sym = n.target
    # Phantom object-alias member names (``p_pat_fn1_n_pnts``) resolve to
    # the real flattened SDFG symbol/array; read the symbol-init value from
    # there so the interstate edge doesn't carry an unregistered name.
    arr = resolve_object_member(builder, n.expr) or n.expr
    idxs = list(n.pos_indices)
    if sym not in ctx.sdfg.symbols:
        ctx.sdfg.add_symbol(sym, dace.int64)
    ctx.flush(builder, region)
    ctx.ensure(region)
    dst = region.add_state(f"sym_init_{sym}_{builder.nid()}")
    # A symbol (QE ``dfftt_ngm``) or a Scalar takes no subscript.
    src_desc = ctx.sdfg.arrays.get(arr)
    if arr in ctx.sdfg.symbols or isinstance(src_desc, dace.data.Scalar):
        read_expr = arr
    elif not idxs:
        raise ValueError(f"symbol_init {sym!r}: {arr!r} is an array, but the bridge gave no element index")
    else:
        # A one-element member has no offset symbol: its lower bound is 1.
        lower = [f"offset_{arr}_d{d}" if f"offset_{arr}_d{d}" in ctx.sdfg.symbols else "1" for d in range(len(idxs))]
        read_expr = f"{arr}[{', '.join(f'{i} - {lb}' for i, lb in zip(idxs, lower, strict=True))}]"
    region.add_edge(ctx.cur, dst, InterstateEdge(assignments={sym: read_expr}))
    ctx.cur = dst


def _fortran_subs_to_dace(expr: str, builder: SDFGBuilder) -> str:
    """Rewrite ``<arr>[...]`` in ``expr`` to the 0-based offset-symbol form, for loop bounds."""
    if not isinstance(expr, str):
        return expr
    # Phantom object-alias members first.
    expr = resolve_object_member_expr(builder, expr)
    if "[" not in expr:
        return expr

    matches = list(find_array_subscripts(expr, builder.arrays, partial(resolve_object_member, builder)))
    if not matches:
        return expr
    out = []
    cursor = 0
    for start, end, arr, parts in matches:
        out.append(expr[cursor:start])
        # A section alias has no offset symbols: its dimensions start at 1, spliced against the source below.
        alias = (var := builder.arrays.get(arr)) is not None and var.role == "section_alias"
        new_inner = ", ".join(
            f"({_fortran_subs_to_dace(p, builder)}) - {1 if alias else f'offset_{arr}_d{d}'}"
            for d, p in enumerate(parts)
        )
        out.append(f"{arr}[{new_inner}]")
        cursor = end
    out.append(expr[cursor:])
    return _rewrite_section_aliases_in_expr(builder, "".join(out))


def _is_trivial_bound(expr: str, builder: SDFGBuilder | None = None) -> bool:
    """True for a bare identifier or integer literal, which needs no hoisting. A data array name is not trivial when
    ``builder`` is given: it is a pointer in C, so ``if (arr)`` would always be true.
    """
    s = expr.strip()
    if not s:
        return True
    # Bare integer literal (incl. signed).
    if s.lstrip("-+").isdigit():
        return True
    # Bare identifier (single name, no operators, no brackets).
    if all(ch.isalnum() or ch == "_" for ch in s) and not s[0].isdigit():
        return builder is None or s not in builder.arrays
    return False


def routine_write_set(builder: SDFGBuilder) -> set:
    """Every name the routine may store into, memoised. Over-approximate (any call argument counts), since
    under-approximating would license a wrong reuse.
    """
    if builder.write_set is None:
        builder.write_set = written_names(builder, builder.ast)
    return builder.write_set


def written_names(builder: SDFGBuilder, nodes: Sequence[NodeLike]) -> set:
    """Every name ``nodes`` may store into, the storage behind it included; see :func:`routine_write_set`."""
    written: set = set()
    for c in nodes:
        if c.target:
            written.add(c.target)
        if c.loop_iter:
            written.add(c.loop_iter)
        for a in c.accesses or []:
            if (not a.is_read) and a.array_name:
                written.add(a.array_name)
        for arg in c.call_args or []:
            written.add(str(arg).split("[", 1)[0].strip())
        written |= written_names(builder, c.children) | written_names(builder, c.else_children)
    return {storage for name in written for storage in storage_names(builder, name)}


def cond_reuse_key(builder: SDFGBuilder, cond: str) -> str | None:
    """The cache key under which ``cond`` may be reused, or ``None``. Every name it reads must be a source datum the
    routine never writes, since builder-minted symbols are reassigned per statement.
    """
    names = set(re.findall(r"\b([A-Za-z_]\w*)\b", cond))
    # Drop the literals ``buildBoolExpr`` emits; everything else must resolve.
    names -= {"True", "False", "true", "false", "and", "or", "not"}
    if not names:
        return None
    written = routine_write_set(builder)
    for nm in names:
        if not written.isdisjoint(storage_names(builder, nm)):
            return None
        if nm not in builder.scalars and nm not in builder.arrays:
            return None
    return cond


def _deref_scalar_arrays_for_interstate(expr_str: str, ctx: Ctx) -> str:
    """Rewrite bare references to ``(1,)`` arrays as ``name[0]``: interstate edges do not dereference, so the generated
    C++ would do pointer arithmetic.

    :param expr_str: expression headed for an interstate assignment or condition.
    :param ctx: the build context.
    """
    if not isinstance(expr_str, str) or not expr_str:
        return expr_str

    out = []
    pos = 0
    for m in re.finditer(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expr_str):
        name = m.group(0)
        out.append(expr_str[pos : m.start()])
        # Skip when already subscripted (next non-space char is ``[``).
        tail = expr_str[m.end() :]
        already_subscripted = tail.lstrip().startswith("[")
        if not already_subscripted and sdfg_is_len1_array(ctx.sdfg, name):
            out.append(f"{name}[0]")
        else:
            out.append(name)
        pos = m.end()
    out.append(expr_str[pos:])
    return "".join(out)


def _hoist_bound_to_symbol(
    ctx: Ctx,
    region: ControlFlowRegion,
    builder: SDFGBuilder,
    expr_str: str,
    prefix: str,
    body_writes: Collection[str] = (),
) -> str | None:
    """Stage a non-trivial loop bound onto a new ``<prefix>_<nid>`` symbol before the LoopRegion.

    :param expr_str: the rendered bound.
    :param prefix: symbol-name prefix.
    :param body_writes: names the body may store into. Fortran fixes the trip count at entry, so these are hoisted too.
    :returns: the symbol name, or ``None`` for a trivial bound.
    """
    if _is_trivial_bound(expr_str, builder) and set(body_writes).isdisjoint(storage_names(builder, expr_str.strip())):
        return None
    sym = f"{prefix}_{builder.nid()}"
    if sym not in ctx.sdfg.symbols:
        ctx.sdfg.add_symbol(sym, dace.int64)
    ctx.ensure(region)
    nxt = region.add_state(f"pre_{sym}")
    deref_expr = _deref_scalar_arrays_for_interstate(expr_str, ctx)
    region.add_edge(ctx.cur, nxt, InterstateEdge(assignments={sym: deref_expr}))
    ctx.cur = nxt
    return sym


def _sibling_rw_hazard(assigns: Sequence[NodeLike]) -> bool:
    """Whether sibling assigns, sharing one state, could be reordered into a clobber (``f = g*g; g = g/(1+g)``). The
    AST-list form of the guard in ``emit_assign``.

    :param assigns: sibling assign ASTNodes in source order.
    """
    write_names_so_far: set[str] = set()
    for a in assigns:
        reads = {ac.array_name for ac in a.accesses if ac.is_read}
        if reads & write_names_so_far:
            return True
        for ac in a.accesses:
            if ac.is_write:
                write_names_so_far.add(ac.array_name)
    # Also catch later-writer / earlier-reader patterns that would
    # otherwise race within a single state.
    later_writes: set[str] = set()
    for a in reversed(assigns):
        reads = {ac.array_name for ac in a.accesses if ac.is_read}
        if reads & later_writes:
            return True
        for ac in a.accesses:
            if ac.is_write:
                later_writes.add(ac.array_name)
    return False


def _rhs_free_symbols(rhs: str) -> set[str]:
    """Names an interstate RHS reads. An identifier scan, since a symbolic parse reads ``idx[i]`` as a call."""
    return set(re.findall(r"[A-Za-z_]\w*", str(rhs)))


def _hoist_hazard_targets(hoisted_pairs: Sequence[tuple[str, str]], later_targets: set[str]) -> set[str]:
    """Targets that must not be hoisted ahead of ``later_targets``: reading a name defined there would see the previous
    iteration's value (QE ``i0 = INT(qm) + 1`` before ``qm``). Transitive.
    """
    hazardous: set[str] = set()
    while True:
        grown = False
        for tgt, rhs in hoisted_pairs:
            if tgt not in hazardous and (_rhs_free_symbols(rhs) & (later_targets | hazardous)):
                hazardous.add(tgt)
                grown = True
        if not grown:
            return hazardous


def _scalar_reassign_in_state(state: SDFGState, a: NodeLike, builder: SDFGBuilder) -> bool:
    """True if emitting ``a`` would re-write a scalar already live in ``state``. ``_sibling_rw_hazard`` cannot see it,
    since ``accesses`` lists arrays only. Keep in sync with the guard in ``emit_assign``.
    """
    if a.target not in builder.scalars:
        return False
    reads, writes = _tasklet_accesses(state)
    return a.target in reads or a.target in writes


def emit_loop(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Fortran DO loop -> LoopRegion with exact Fortran bounds."""
    # Flush earlier siblings' scalars into the parent ``region``, else they land in the top-level SDFG as orphan states.
    ctx.flush(builder, region)
    # The source iterator name is kept (``UniqueLoopIterators`` renames it post-gen), so ``iter_map`` is the
    # identity over the active iterators.
    uid = n.loop_iter

    # ``arr[idx]`` (Fortran 1-based) -> DaCe 0-based form so the
    # LoopRegion's init / cond hit the correct element.
    bound = _fortran_subs_to_dace(n.loop_bound, builder)
    lower_expr = _fortran_subs_to_dace(n.loop_lower_expr, builder) if n.loop_lower_expr else ""
    lower = lower_expr or (n.loop_lower if n.loop_lower >= 0 else 1)

    # Hoist non-trivial bounds, and any the body writes, onto symbols set before the LoopRegion.
    body_writes = written_names(builder, n.children)
    _b = _hoist_bound_to_symbol(ctx, region, builder, str(bound), "loopend", body_writes)
    if _b is not None:
        bound = _b
    _l = _hoist_bound_to_symbol(ctx, region, builder, str(lower), "loopbegin", body_writes)
    if _l is not None:
        lower = _l

    iter_map = {**ctx.iter_map, uid: uid}

    # ``loop_lower`` / ``loop_bound`` are Fortran's start and end as written, so a negative step starts at the larger
    # value.
    step = n.loop_step
    step_expr = n.loop_step_expr or ""
    trip = ""

    if step_expr:
        # A step of unknown sign: DaCe reads a loop end only off ``iter < end``, so count Fortran's trip count and
        # derive the iterator from it.
        step_expr = _fortran_subs_to_dace(step_expr, builder)
        _s = _hoist_bound_to_symbol(ctx, region, builder, str(step_expr), "loopstep", body_writes)
        if _s is not None:
            step_expr = _s
        trips = f"Max(int_floor(({bound}) - ({lower}) + ({step_expr}), {step_expr}), 0)"
        trip_sym = _hoist_bound_to_symbol(ctx, region, builder, trips, "looptrips", body_writes)
        trip = f"{uid}_trip_{builder.nid()}"
        ctx.sdfg.add_symbol(trip, dace.int64)
        if uid not in ctx.sdfg.symbols:
            ctx.sdfg.add_symbol(uid, dace.int64)
        loop = LoopRegion(
            label=f"loop_{uid}_{builder.nid()}",
            condition_expr=f"{trip} < {trip_sym}",
            loop_var=trip,
            initialize_expr=f"{trip} = 0",
            update_expr=f"{trip} = {trip} + 1",
        )
    elif step >= 0:
        loop = LoopRegion(
            label=f"loop_{uid}_{builder.nid()}",
            condition_expr=f"{uid} < {bound} + 1",
            loop_var=uid,
            initialize_expr=f"{uid} = {lower}",
            update_expr=(f"{uid} = {uid} + 1" if step == 1 else f"{uid} = {uid} + {step}"),
        )
    else:
        # Reverse: from ``loop_lower`` down to ``loop_bound``, inclusive.
        loop = LoopRegion(
            label=f"loop_{uid}_{builder.nid()}",
            condition_expr=f"{uid} >= {bound}",
            loop_var=uid,
            initialize_expr=f"{uid} = {lower}",
            update_expr=(f"{uid} = {uid} - 1" if step == -1 else f"{uid} = {uid} + {step}"),
        )
    region.add_node(loop)
    if ctx.cur is not None:
        region.add_edge(ctx.cur, loop, InterstateEdge())
    ctx.cur = loop
    emit_loop_body(builder, ctx, n, loop, iter_map)
    if step_expr:
        value = f"({lower}) + {trip} * ({step_expr})"
        start = loop.start_block if loop.nodes() else loop.add_state(f"body_{builder.nid()}", is_start_block=True)
        # dace annotates ``add_state_before``'s anchor as an SDFGState; any control-flow block works.
        loop.add_state_before(cast("SDFGState", start), f"iter_{uid}", is_start_block=True, assignments={uid: value})
        ctx.cur = region.add_state(f"post_{uid}_{builder.nid()}")
        region.add_edge(loop, ctx.cur, InterstateEdge(assignments={uid: value}))


def emit_loop_body(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, loop: LoopRegion, iter_map: dict[str, str]) -> None:
    """Emit the children of the DO node ``n`` into ``loop``."""
    # Cache .children once  --  nanobind copies on every access.
    children = n.children

    child_loops = [c for c in children if c.kind == "loop"]
    # This batch path calls ``emit_tasklet`` directly, so it repeats the CHARACTER guard.
    child_assigns = [c for c in children if c.kind == "assign" and not is_character_data(builder, c.target)]
    # Anything but nested DOs and plain assigns needs the state-machine walk.
    has_structured = any(c.kind not in ("loop", "assign") for c in children)

    if has_structured:
        inner_ctx = Ctx(ctx.sdfg, builder)
        inner_ctx.iter_map = iter_map
        body_start = loop.add_state(f"body_{builder.nid()}", is_start_block=True)
        inner_ctx.cur = body_start
        builder.emit_nodes(inner_ctx, list(children), loop)
        inner_ctx.flush(builder, loop)
    elif child_loops:
        inner_ctx = Ctx(ctx.sdfg, builder)
        inner_ctx.iter_map = iter_map
        for c in children:
            if c.kind == "loop":
                emit_loop(builder, inner_ctx, c, loop)
            elif c.kind == "assign":
                emit_assign(builder, inner_ctx, c, loop)
        inner_ctx.flush(builder, loop)
    elif child_assigns:
        # Indirect-access symbols are assigned on an interstate edge, ahead of the compute state.
        indirect_syms = collect_indirect(builder, child_assigns)

        # Scalar-staged indirection (``ci0 = icidx(je,jb,1)``) has a symbol target, so it goes on the same edges.
        symbol_assigns = [a for a in child_assigns if a.target in builder.symbols]
        compute_assigns = [a for a in child_assigns if a.target not in builder.symbols]

        # Serialise sibling assigns that share an array as RW (see
        # ``_sibling_rw_hazard``): one state per assign when hazardous.
        serialise = _sibling_rw_hazard(compute_assigns)

        # One interstate edge per symbol, innermost first: assignments on one edge count as parallel.
        per_sym_assigns: list[tuple[str, str]] = []
        for expr, sym in indirect_syms.items():
            # Scalar-index promotion (bare scalar name) reads straight into the
            # symbol; array-indirect (``arr[...]``) goes through indirect_to_dace.
            rhs = expr if "[" not in expr else indirect_to_dace(builder, expr, iter_map, indirect_syms)
            per_sym_assigns.append((sym, rhs))
            if sym not in ctx.sdfg.symbols:
                ctx.sdfg.add_symbol(sym, dace.int64)
        symbol_assign_pairs: list[tuple[str, str]] = []
        for a in symbol_assigns:
            rhs = array_read_to_dace_expr(builder, a, iter_map, ctx.sdfg, indirect_syms)
            symbol_assign_pairs.append((a.target, rhs))

        def _emit_one(st: SDFGState, a: NodeLike, i: int) -> None:
            # A complex-as-2-reals component-alias write (``qg(c,i)=...``) is a
            # staged re/im RMW on the complex source, not a normal tasklet.
            if a.target in builder.complex_component_aliases:
                emit_complex_component_assign(builder, st, a, i, iter_map, indirect_syms)
            else:
                emit_tasklet(builder, st, a, i, iter_map, indirect_syms)

        compute_targets = {a.target for a in compute_assigns}
        # Hoist hazards: the indirect symbols skip past symbol assignments and computes, the latter past computes only.
        hazardous = _hoist_hazard_targets(symbol_assign_pairs, compute_targets)
        hazardous |= _hoist_hazard_targets(per_sym_assigns, compute_targets | {t for t, _ in symbol_assign_pairs})

        # A symbol assign after a compute cannot hoist over it either: the compute may read the old value.
        if hazardous or any(
            a.target not in builder.symbols and b.target in builder.symbols for a, b in pairwise(child_assigns)
        ):
            # A hoist would rotate a value by one iteration, so emit statement by statement in source order.
            sym_rhs = dict(per_sym_assigns)
            pre = loop.add_state(f"pre_{builder.nid()}")
            materialize_indirect_view_sources(builder, pre, indirect_syms)
            cur = pre
            edge = InterstateEdge()
            batch_lhs: set[str] = set()
            emitted_syms: set[str] = set()
            sym_i = compute_i = 0
            for a in child_assigns:
                # Only this statement's indirect symbols: their RHS may read one an earlier statement assigns.
                for expr, _arr in indirect_exprs(builder, a):
                    sym = indirect_syms.get(expr)
                    if sym is None or sym in emitted_syms:
                        continue
                    emitted_syms.add(sym)
                    if edge.assignments:
                        # DaCe gives no order to same-edge assignments, so a pending batch this
                        # symbol may read has to close onto its own state first.
                        nxt = loop.add_state(f"sym_chain_{builder.nid()}")
                        loop.add_edge(cur, nxt, edge)
                        cur, edge, batch_lhs = nxt, InterstateEdge(), set()
                    nxt = loop.add_state(f"sym_{sym}_{builder.nid()}")
                    loop.add_edge(cur, nxt, InterstateEdge(assignments={sym: sym_rhs[sym]}))
                    cur = nxt
                if a.target in builder.symbols:
                    # ``symbol_assigns`` filtered ``child_assigns`` in order, so the pairs line up.
                    tgt, rhs = symbol_assign_pairs[sym_i]
                    sym_i += 1
                    if edge.assignments and (_rhs_free_symbols(rhs) & batch_lhs):
                        nxt = loop.add_state(f"sym_chain_{builder.nid()}")
                        loop.add_edge(cur, nxt, edge)
                        cur, edge, batch_lhs = nxt, InterstateEdge(), set()
                    edge.assignments[tgt] = rhs
                    batch_lhs.add(tgt)
                    emitted_syms -= {sym for expr, sym in indirect_syms.items() if tgt in _rhs_free_symbols(expr)}
                    continue
                # A pending symbol edge -- or a sibling array/scalar hazard -- closes the state
                # first; the first compute always opens one so nothing lands in ``pre``.
                if compute_i == 0 or edge.assignments or serialise or _scalar_reassign_in_state(cur, a, builder):
                    nxt = loop.add_state(f"body_{builder.nid()}")
                    loop.add_edge(cur, nxt, edge)
                    cur, edge, batch_lhs = nxt, InterstateEdge(), set()
                _emit_one(cur, a, compute_i)
                compute_i += 1
                emitted_syms -= {sym for expr, sym in indirect_syms.items() if a.target in _rhs_free_symbols(expr)}
            if edge.assignments:  # trailing symbol assignments still need a state to land on
                loop.add_edge(cur, loop.add_state(f"body_{builder.nid()}"), edge)
            return

        if per_sym_assigns or symbol_assign_pairs:
            pre = loop.add_state(f"pre_{builder.nid()}")
            # A view read only as an indirect index gets its link here, ahead of the ``sym_*`` states.
            materialize_indirect_view_sources(builder, pre, indirect_syms)
            cur = pre
            # Indirect symbols first, one state each.
            for sym, rhs in per_sym_assigns:
                nxt = loop.add_state(f"sym_{sym}_{builder.nid()}")
                loop.add_edge(cur, nxt, InterstateEdge(assignments={sym: rhs}))
                cur = nxt
            # Scalar-to-symbol writes share an edge unless one reads a target written earlier on it, which DaCe forbids.
            # The RHS names are scanned, so casts like ``int32(...)`` do not count.
            edge = InterstateEdge()
            batch_lhs = set()
            for tgt, rhs in symbol_assign_pairs:
                if edge.assignments and (_rhs_free_symbols(rhs) & batch_lhs):
                    nxt = loop.add_state(f"sym_chain_{builder.nid()}")
                    loop.add_edge(cur, nxt, edge)
                    cur, edge, batch_lhs = nxt, InterstateEdge(), set()
                edge.assignments[tgt] = rhs
                batch_lhs.add(tgt)
            body = loop.add_state("body")
            loop.add_edge(cur, body, edge)
        else:
            body = loop.add_state("body")

        # One state per assign on an array hazard among siblings (``_sibling_rw_hazard``), else only where a
        # reused scalar temp is re-written.
        prev = body
        for idx, a in enumerate(compute_assigns):
            if idx > 0 and (serialise or _scalar_reassign_in_state(prev, a, builder)):
                nxt = loop.add_state(f"body_{builder.nid()}")
                loop.add_edge(prev, nxt, InterstateEdge())
                prev = nxt
            _emit_one(prev, a, idx)


def mint_indirect_syms(builder: SDFGBuilder, ctx: Ctx, region: ControlFlowRegion, n: NodeLike) -> dict[str, str]:
    """Mint a symbol for each inline indirect index of ``n`` on interstate edges after ``ctx.cur``. A memlet subset
    cannot hold the index array itself.

    :returns: the expression to symbol map for :func:`emit_tasklet`.
    """
    return materialize_indirect_syms(builder, ctx, region, collect_indirect(builder, [n]))


def materialize_indirect_syms(
    builder: SDFGBuilder, ctx: Ctx, region: ControlFlowRegion, indirect_syms: dict[str, str]
) -> dict[str, str]:
    """Assign each symbol of ``indirect_syms`` (innermost first) on its own interstate edge after ``ctx.cur``.

    :returns: ``indirect_syms``.
    """
    if not indirect_syms:
        return indirect_syms
    # See ``materialize_indirect_view_sources``: ``ctx.cur`` precedes the
    # ``sym_*`` states minted below, so the view_alias link lands first.
    materialize_indirect_view_sources(builder, ctx.cur, indirect_syms)
    for expr, sym in indirect_syms.items():
        # A bare scalar index is read straight into the symbol.
        rhs = (
            expr if "[" not in expr else _strip_dace_casts(indirect_to_dace(builder, expr, ctx.iter_map, indirect_syms))
        )
        if sym not in ctx.sdfg.symbols:
            ctx.sdfg.add_symbol(sym, dace.int64)
        nxt = region.add_state(f"sym_{sym}_{builder.nid()}")
        region.add_edge(ctx.cur, nxt, InterstateEdge(assignments={sym: rhs}))
        ctx.cur = nxt
    return indirect_syms


def rendered_condition(n: NodeLike) -> str:
    """The condition of ``n``, ``True`` when it has none.

    :raises NotImplementedError: the bridge left the ``?`` placeholder, which no default can stand in for.
    """
    if n.condition == "?":
        raise NotImplementedError(
            f"unresolved condition placeholder ``?`` on a {n.kind} node. The C++ AST builder could not render "
            "the condition; check bridge/ast/expressions.cpp ``buildExpr`` against this kernel's HLFIR."
        )
    return n.condition or "True"


class StagedCondition(NamedTuple):
    state: SDFGState
    expr: str


def _stage_cond_scalar(
    builder: SDFGBuilder,
    ctx: Ctx,
    region: ControlFlowRegion,
    pre: SDFGState,
    sym: str,
    cond: str,
    cond_accesses: list[AccessLike],
) -> StagedCondition:
    """Compute an array-dependent condition into a SCALAR transient via a tasklet, returning ``(new_pre_state, name)``.
    The region reads it by bare name.
    """
    if sym not in ctx.sdfg.arrays:
        ctx.sdfg.add_scalar(sym, dace.int64, transient=True, find_new_name=False)
    builder.scalars.setdefault(sym, SyntheticVar(fortran_name=sym, dtype="int64", role="scalar"))
    pre = _anchor_views_referenced_in_expr(builder, cond, region, pre)
    synth = SyntheticNode(kind="assign", target=sym, expr=cond, target_is_array=False, accesses=cond_accesses)
    ctx.cur = pre
    indirect_syms = mint_indirect_syms(builder, ctx, region, synth)
    nxt = region.add_state(f"pre_{sym}")
    region.add_edge(ctx.cur, nxt, InterstateEdge())
    ctx.cur = nxt
    emit_tasklet(builder, nxt, synth, builder.nid(), ctx.iter_map, indirect_syms or None)
    return StagedCondition(nxt, sym)


def _dedupe_cond_accesses(accesses: Sequence[AccessLike] | None) -> list[AccessLike]:
    """Condition accesses without repeats, in source order, so each gets one connector."""
    deduped: list[AccessLike] = []
    if accesses:
        seen_acc = set()
        for ac in accesses:
            key = (ac.array_name, tuple(ac.index_exprs), ac.is_read)
            if key in seen_acc:
                continue
            seen_acc.add(key)
            deduped.append(ac)
    return deduped


def _rewrite_out_scalar_refs(builder: SDFGBuilder, cond: str) -> str:
    """Rewrite ``intent(out/inout)`` scalars as ``name[0]``, the element of their length-1 array."""
    for nm, v in builder.scalars.items():
        if v.intent in ("out", "inout"):
            cond = re.sub(rf"\b{re.escape(nm)}\b", f"{nm}[0]", cond)
    return cond


def _cond_access_counts_match(cond: str, cond_array_reads: Sequence[AccessLike], builder: SDFGBuilder) -> bool:
    """False when the access list does not cover every array read in ``cond``, which makes the tasklet lift unsafe."""
    occurrences = Counter(tok for tok in re.findall(r"\b([A-Za-z_]\w*)\b", cond) if tok in builder.arrays)
    return occurrences == Counter(ac.array_name for ac in cond_array_reads)


def _liftable_reads(builder: SDFGBuilder, cond: str, accesses: Sequence[AccessLike]) -> list[AccessLike]:
    """The array reads of ``accesses`` a tasklet can compute ``cond`` from, none when they do not cover it."""
    reads = [ac for ac in accesses if ac.is_read and ac.array_name in builder.arrays]
    return reads if reads and _cond_access_counts_match(cond, reads, builder) else []


def emit_while(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """``DO WHILE``: a LoopRegion whose breaks are child nodes of the body."""
    pre = ctx.flush_and_ensure(builder, region)
    cond = rendered_condition(n)

    # Same condition rewrites as ``emit_cond``.
    cond = _rewrite_section_aliases_in_expr(builder, cond)

    # Array reads are lifted through a tasklet. The ``[0]`` rewrite is skipped there, it would survive as
    # ``_in_<nm>[0]`` on a scalar connector.
    cond_accesses = _dedupe_cond_accesses(n.accesses)
    will_lift = bool(_liftable_reads(builder, cond, cond_accesses))
    if not will_lift:
        # Otherwise read element 0 of the length-1 arrays.
        cond = _rewrite_out_scalar_refs(builder, cond)

    if will_lift and not _is_trivial_bound(cond, builder):
        # Lift an array-dependent loop condition into a SCALAR transient;
        # the LoopRegion reads it by its bare name (no ``[0]``).
        sym = f"while_cond_{builder.nid()}"
        pre, cond = _stage_cond_scalar(builder, ctx, region, pre, sym, cond, cond_accesses)

    loop = LoopRegion(label=f"while_{builder.nid()}", condition_expr=cond)
    region.add_node(loop)
    region.add_edge(pre, loop, InterstateEdge())
    ctx.cur = loop

    body_start = loop.add_state(f"while_body_{builder.nid()}", is_start_block=True)
    inner_ctx = Ctx(ctx.sdfg, builder)
    inner_ctx.cur = body_start
    builder.emit_nodes(inner_ctx, list(n.children), loop)
    inner_ctx.flush(builder, loop)


def _prepare_cond_expr(
    builder: SDFGBuilder, ctx: Ctx, region: ControlFlowRegion, pre: SDFGState, n: NodeLike
) -> StagedCondition:
    """``(pre_state, cond_expr)`` for one ``conditional`` branch."""
    cond = _rewrite_section_aliases_in_expr(builder, rendered_condition(n))

    accesses = n.accesses
    will_lift = bool(accesses) and any(ac.is_read and ac.array_name in builder.arrays for ac in accesses)
    if not will_lift:
        cond = _rewrite_out_scalar_refs(builder, cond)

    if _is_trivial_bound(cond, builder):
        return StagedCondition(pre, cond)

    cond_accesses = _dedupe_cond_accesses(accesses)
    if _liftable_reads(builder, cond, cond_accesses):
        sym = f"if_cond_{builder.nid()}"
        pre, cond = _stage_cond_scalar(builder, ctx, region, pre, sym, cond, cond_accesses)
    else:
        reuse_key = cond_reuse_key(builder, cond)
        cached = ctx.cond_cache.get(reuse_key) if reuse_key is not None else None
        if cached is not None:
            cond = cached
        else:
            sym = f"if_cond_{builder.nid()}"
            if reuse_key is not None:
                ctx.cond_cache[reuse_key] = sym
            if sym not in ctx.sdfg.symbols:
                ctx.sdfg.add_symbol(sym, dace.int64)
            pre = _anchor_views_referenced_in_expr(builder, cond, region, pre)
            nxt = region.add_state(f"pre_{sym}")
            region.add_edge(pre, nxt, InterstateEdge(assignments={sym: cond}))
            pre = nxt
            ctx.cur = nxt
            cond = sym
    return StagedCondition(pre, cond)


def is_total(builder: SDFGBuilder, n: NodeLike) -> bool:
    """Whether the condition of ``n`` may be evaluated before earlier branches. One of them may guard a division, an
    array read or an absent scalar.
    """
    names = set(re.findall(r"[A-Za-z_]\w*", n.condition))
    return not (
        any(ac.is_read and ac.array_name in builder.arrays for ac in n.accesses)
        or "/" in n.condition
        or names & {"int_floor", "FtnMod", "PyMod", "CMod"}
        or any(builder.scalars[nm].intent in ("out", "inout") for nm in names & builder.scalars.keys())
    )


def emit_cond(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Emit a ``ConditionalBlock``. ``else if`` chains are flattened while the next condition :func:`is_total`, the rest
    stays nested.
    """
    pre = ctx.flush_and_ensure(builder, region)

    branches = []
    tail_children = []
    cur = n
    while True:
        pre, cond = _prepare_cond_expr(builder, ctx, region, pre, cur)
        branches.append((cond, list(cur.children)))
        else_children = list(cur.else_children)
        nested = else_children[0] if len(else_children) == 1 else None
        if nested is not None and nested.kind == "conditional" and nested.condition and is_total(builder, nested):
            cur = nested
            continue
        tail_children = else_children
        break

    uid = builder.nid()
    cond_block = ConditionalBlock(f"if_{uid}")
    region.add_node(cond_block, ensure_unique_name=True)
    region.add_edge(pre, cond_block, InterstateEdge())

    def _populate_branch(label: str, children: list) -> ControlFlowRegion:
        branch = ControlFlowRegion(label, sdfg=ctx.sdfg)
        inner = Ctx(ctx.sdfg, builder)
        inner.iter_map = ctx.iter_map
        builder.emit_nodes(inner, children, branch)
        inner.flush(builder, branch)
        # An empty branch (e.g. the EXIT arm of a Flang-lowered DO+EXIT)
        # still needs a start block, otherwise the validator complains.
        if len(branch.nodes()) == 0:
            branch.add_state(f"{label}_noop", is_start_block=True)
        return branch

    for i, (cond, children) in enumerate(branches):
        branch_region = _populate_branch(f"if_{uid}_b{i}", children)
        cond_block.add_branch(cond, branch_region)
    if tail_children:
        else_region = _populate_branch(f"if_{uid}_else", tail_children)
        cond_block.add_branch(None, else_region)

    # The ConditionalBlock is itself the "current" control-flow node;
    # subsequent statements get a fresh state edge-connected to it.
    ctx.cur = cond_block


def emit_declare_transient(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Handle ``kind="declare_transient"``. ``<src>_d<N>`` placeholders resolve to the source's actual shape, else a
    library node sees two distinct symbols for one extent.
    """
    shape = list(n.accesses[0].index_exprs) if n.accesses else []
    resolved = []
    for entry in shape:
        s = str(entry)
        m = re.fullmatch(r"([A-Za-z_][A-Za-z_0-9]*)_d(\d+)", s)
        if m:
            src, dim = m.group(1), int(m.group(2))
            if src in ctx.sdfg.arrays:
                desc = ctx.sdfg.arrays[src]
                if 0 <= dim < len(desc.shape):
                    resolved.append(desc.shape[dim])
                    continue
        resolved.append(entry)

    for i, entry in enumerate(resolved):
        if not isinstance(entry, str):
            continue
        reads_data = "[" in entry or any(
            nm in builder.scalars and nm not in builder.symbols for nm in re.findall(r"\b[A-Za-z_]\w*\b", entry)
        )
        if reads_data:
            # An extent read from data (``SUM(deeq(ih, 1 : nh(nt), ...))``'s ``nh[nt]``) is staged into a symbol:
            # a shape and the subsets over it may name only symbols.
            sym = _hoist_bound_to_symbol(ctx, region, builder, _fortran_subs_to_dace(entry, builder), "extent")
            resolved[i] = sym or entry
    declare_synth_array(builder, n.target, resolved, n.expr or "int32", ctx)
