# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Control-flow-graph emission: assign, loop, while, conditional.

These produce the SDFG's CFG skeleton  --  LoopRegions, ConditionalBlocks,
and interstate-edge state-change assignments for symbol writes.  The
actual per-element compute lives in ``emit_tasklet``; this module only
stitches states and regions together.
"""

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
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion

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
    storage_names,
)
from dace_fortran.builder.context import Ctx
from dace_fortran.builder.descriptors import auto_declare_synth, declare_synth_array, is_character_data
from dace_fortran.builder.emit_tasklet import assign_reads_array, emit_complex_component_assign, emit_tasklet
from dace_fortran.builder.records import AccessLike, NodeLike, SyntheticNode, SyntheticVar

if TYPE_CHECKING:
    from dace import SDFG
    from dace.sdfg.state import SDFGState

    from dace_fortran.builder import SDFGBuilder

_DACE_CAST_RE = re.compile(r"dace\.(?:int32|int64|float32|float64)\(")


#: Calls whose result is an integer, and calls whose result is real; any other call has the kind of its arguments.
_INTEGER_CALLS = frozenset({"int", "int8", "int16", "int32", "int64", "int_floor", "len"})
_REAL_CALLS = frozenset(
    {"float", "float32", "float64", "sqrt", "exp", "exp2", "log", "log2", "log10", "sin", "cos", "tan"}
    | {"asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh"}
)
#: ``<arr>_d<i>``, the symbol an ``ALLOCATE`` binds.
_CALLER_EXTENT_RE = re.compile(r"(.+)_d\d+$")
_PROMOTING_CALLS = frozenset({"abs", "Abs", "min", "max", "Min", "Max", "FtnMod", "FtnModulo", "Mod"})


def truncate_integer_divisions(expr: str, is_integer: Callable[[str], bool | None]) -> str:
    """``expr`` with every integer ``a / b`` spelled as Fortran's truncating division,
    ``int_floor(a - FtnMod(a, b), b)``. A symbol assignment's right-hand side comes in tasklet form, where ``/`` is
    C++'s truncation; DaCe reads ``/`` in a symbolic expression as true division (QE newdxx's
    ``numblock = (ngms + 255) / 256``). A real ``/`` stays.

    :param is_integer: whether a name holds integers, ``None`` for a name it does not know.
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
    """Drop tasklet-style ``dace.<dtype>(...)`` casts from a symbolic
    interstate-edge expression.

    The bridge renders a Fortran ``fir.convert`` (e.g. a real->int
    truncation ``it = ap1``) as ``dace.int32(...)`` so a *tasklet* lowers it
    via ``static_cast``.  On an interstate edge the assignment is parsed by
    DaCe's symbolic engine, which has no ``dace`` symbol -- it would treat
    ``dace`` as a free symbol (``KeyError: 'dace'`` in ``arglist``).  The
    target symbol's own dtype performs the same truncation/widening on
    assignment, so dropping the wrapper is value-preserving here.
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
    builder: SDFGBuilder, expr: str, region: ControlFlowRegion, pre: SDFGState, sdfg: SDFG
) -> SDFGState:
    """Ensure every ``view_alias`` array referenced (by name) in ``expr``
    has at least one real AccessNode in a state upstream of the
    interstate edge that will carry ``expr``.

    DaCe's framecode scans interstate-edge free_symbols and synthesises
    a bare ``AccessNode`` if the symbol is an array name with no real
    node yet  --  which then trips ``allocate_view -> get_view_edge ->
    state.in_edges`` because the synthetic node isn't in any state.
    The anchor state's call to ``acc()`` registers the view's
    ``src -> view`` linking memlet, so framecode finds a real instance
    first in topological order.

    Section-alias dummies are excluded  --  they have no SDFG descriptor
    and ``expr`` should have already been rewritten through
    ``_rewrite_section_aliases_in_expr`` before this runs.

    Returns the (possibly updated) ``pre`` state to chain off.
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
    """Rewrite ``dummy[i, j]`` to ``source[i, j, k_const]`` for every
    section_alias dummy referenced in ``expr``.

    Used by emit_cond / emit_loop when condition / bound expressions
    get lifted onto interstate-edge assignments  --  the dummy itself has
    no SDFG descriptor, so a bare ``dummy`` symbol in the edge's free
    symbols would trip ``sdfg.arglist`` (KeyError) and DaCe's
    allocation-lifetime tracker.

    The input subscripts are 0-based DaCe-form (built by
    ``buildExprWithSubscripts`` as ``(idx) - 1``); ``view_dim_map``'s
    scalar slots are Fortran-form, so we subtract the source's lower
    bound when splicing them in.
    """
    if not isinstance(expr, str):
        return expr
    # Phantom object-alias scalar members may appear in condition/bound
    # expressions; rewrite them to real SDFG symbols before section-alias
    # handling so the downstream interstate edge references a registered name.
    expr = resolve_object_member_expr(builder, expr)
    if "[" not in expr:
        return expr
    section_dummies = {nm for nm, v in builder.arrays.items() if v.role == "section_alias"}
    if not section_dummies:
        return expr

    def resolver(n):
        return resolve_object_member(builder, n)

    matches = list(find_array_subscripts(expr, builder.arrays, resolver))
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


def _deallocates(builder: SDFGBuilder, name: str) -> bool:
    """Whether the kernel has a ``DEALLOCATE`` of ``name``: an ``<name>_allocated = 0`` besides the initial one, which
    the bridge puts first."""

    def is_reset(c: NodeLike) -> bool:
        return c.kind == "assign" and c.target == f"{name}_allocated" and c.expr == "0"

    def count(nodes: Sequence[NodeLike]) -> int:
        return sum(is_reset(c) + count(c.children) + count(c.else_children) for c in nodes)

    initial = False
    for c in builder.ast:
        if not (c.kind == "assign" and c.target.endswith("_allocated") and c.expr == "0"):
            break
        initial = initial or is_reset(c)
    return count(builder.ast) > int(initial)


def emit_caller_extent_guard(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """A re-``ALLOCATE`` of a caller's array keeps the caller's buffer: stop where it is smaller than ``n.expr``,
    instead of writing past its end.

    :raises NotImplementedError: the bridge could not render the extent.
    """
    if "?" in n.expr:
        raise NotImplementedError(f"re-ALLOCATE of a caller's array: extent {n.expr!r} of {n.target} cannot be checked")
    ctx.flush(builder, region)
    ctx.ensure(region)
    need = _guard_value(builder, ctx, region, n, n.expr)
    name = n.target.rsplit("_d", 1)[0]
    msg = (
        f"dace-fortran: in-kernel ALLOCATE of caller-owned allocatable \\'{name}\\' needs more storage than the "
        "caller provided; aborting instead of overflowing the caller buffer"
    )
    # fflush: abort() does not flush stdio.
    code = f"if {n.target} < {need}:\n    printf('{msg}\\n')\n    fflush(0)\n    abort()\n"
    ctx.cur.add_tasklet(f"guard_{builder.nid()}", {}, {}, code).side_effects = True
    ctx.new_state(builder, region)


def _guard_value(builder: SDFGBuilder, ctx: Ctx, region: ControlFlowRegion, n: NodeLike, expr: str) -> str:
    """``expr`` as a guard tasklet can read it. The tasklet has no inputs, so it only sees symbols: an expression with
    anything else (a scalar, an array element) is read here, on an interstate edge, into a symbol of its own.
    """
    if all(name in ctx.sdfg.symbols or name in ("max", "min") for name in re.findall(r"[A-Za-z_]\w*", expr)):
        return expr
    sym = f"__req_{builder.nid()}"
    emit_assign(builder, ctx, SyntheticNode(kind="assign", target=sym, expr=expr, accesses=list(n.accesses)), region)
    return sym


def emit_lbound_guard(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Trap where an in-kernel ``ALLOCATE`` of a caller's array gives another lower bound than the offset in use:
    ``n.condition`` is the bound, ``n.target`` the offset symbol.

    :raises NotImplementedError: the array is the caller's and the bound could not be rendered.
    """
    name = n.target.removeprefix("offset_").rsplit("_d", 1)[0]
    array = ctx.sdfg.arrays.get(name)
    if array is None or array.transient or n.target not in ctx.sdfg.symbols:
        return
    if "?" in n.condition:
        raise NotImplementedError(f"re-ALLOCATE of a caller's array: a lower bound of {name} cannot be checked")
    known = builder.offset_values.get(n.target)
    offset = n.target if known is None else str(known)
    if n.condition == offset:
        return
    ctx.flush(builder, region)
    ctx.ensure(region)
    lower = _guard_value(builder, ctx, region, n, n.condition)
    msg = n.expr.replace("\\", "\\\\").replace("'", "\\'")
    msg += "gives lower bound %d, the caller buffer starts at %d, which is unsupported; aborting\\n"
    # fflush: abort() does not flush stdio.
    code = f"if {lower} != {offset}:\n    printf('{msg}', int({lower}), int({offset}))\n    fflush(0)\n    abort()\n"
    ctx.cur.add_tasklet(f"guard_{builder.nid()}", {}, {}, code).side_effects = True


def emit_assign(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Scalar or symbol assignment.

    Routes by target kind:
      * ``symbols``    -> interstate-edge assignment that forces a new state.
      * ``array``      -> tasklet via ``emit_tasklet`` with per-occurrence
                         array-read connectors.
      * ``scalar`` whose RHS reads an array element (``s = d(2,1) + 1.0``)
                         -> same tasklet path; the subscripted read needs a
                         real memlet so the codegen sees a connector, not
                         a bare array-pointer identifier.
      * plain ``scalar`` (``i = i + 1``, ``c = 0.5``) -> queued on
                         ``ctx.pending`` for ``emit_scalar_assign`` at
                         flush time.
    """
    # Synthetic scalars (``__sc_N`` / ``__al_N``) from the faithful
    # scf.while walker don't come in as ``hlfir.declare`` ops, so
    # ``add_descriptors`` never saw them.  Register on first assign.
    auto_declare_synth(builder, n.target, ctx)
    extent = _CALLER_EXTENT_RE.fullmatch(n.target)
    if extent is not None:
        array = ctx.sdfg.arrays.get(extent.group(1))
        # A record member has no extent symbol of its own to rebind: every ALLOCATE of it is checked.
        if (
            array is not None
            and not array.transient
            and (n.target not in builder.symbols or _deallocates(builder, extent.group(1)))
        ):
            emit_caller_extent_guard(builder, ctx, n, region)
            return
    if n.target in builder.symbols:
        # Symbol-target reads of an array (``ci0 = icidx(je, jb, 1)``  --
        # the scalar-staged indirection load) need the bridge's bare-name
        # ``n.expr`` (just ``"icidx"``) reconstructed into a full DaCe
        # subscript expression with Fortran->0-based offsets and
        # iter_map remap; otherwise the interstate edge would assign the
        # whole array to a scalar symbol.  Plain symbol writes
        # (``i = i + 1``) keep ``n.expr`` verbatim.
        # ``array_read_to_dace_expr`` lifts every builder.arrays read to the
        # uniform offset-subset form AND derefs length-1 Array scalars to
        # ``name[0]``.  Scalar I/O convention: ``intent(inout)`` /
        # ``intent(out)`` scalar dummies (and module globals like ``kunit`` /
        # ``npool`` the kernel updates) register in the SDFG as length-1
        # ``Array`` descriptors (writable buffer for the caller's binding);
        # ``intent(in)`` scalars register as ``Scalar``.  The C ABI binds an
        # Array as ``T*`` and a Scalar as ``T``, so a bare ``<name>`` on the
        # RHS of a symbol-target interstate-edge assignment leaks the pointer
        # (``int* / int*``) unless dereferenced.  The token-walk handles this
        # uniformly for both single-name (``indices_end = endidx``) and
        # COMPOUND (``nks = kunit * ifloor(nkbl / npool)``) right-hand sides;
        # plain ``i = i + 1`` passes through verbatim.
        # A read an index nests (``stown(i1, i2)`` in ``gr = iproc2(stown(i1, i2))``) indexes data, so it is staged
        # into a symbol first: an access names only symbols.
        if indirect_exprs(builder, n):
            ctx.flush(builder, region)
            ctx.ensure(region)
        indirect_syms = mint_indirect_syms(builder, ctx, region, n)
        rhs = array_read_to_dace_expr(builder, n, ctx.iter_map, ctx.sdfg, indirect_syms)
        rhs = _strip_dace_casts(rhs)
        rhs = truncate_integer_divisions(rhs, partial(_is_integer_name, builder, ctx))
        # No-op symbol self-assignment (``x = x``): an inlined callee dummy
        # bound to an actual that flattens to the SAME symbol name -- e.g. the
        # nested block-loop inline ``grad_fd_norm_oce_3d_onblock(.., blockno)``
        # whose ``blockno`` dummy and the enclosing loop var both mangle to
        # ``grad_fd_norm_oce_3d_blockno``.  It moves no value, but materialising
        # it as an inter-state edge assignment forces a spurious state AND makes
        # DaCe codegen declare a local of the same name -- which shadows the
        # free-symbol parameter of that name (a gfortran/-Werror hard error).
        # The RHS is the target verbatim only for a genuine self-assign; a
        # same-named length-1 array read renders ``x[0]`` and is NOT dropped.
        if rhs.strip() == n.target:
            return
        ctx.flush(builder, region)
        ctx.ensure(region)
        dst = region.add_state(f"post_{n.target}_{builder.nid()}")
        region.add_edge(ctx.cur, dst, InterstateEdge(assignments={n.target: rhs}))
        ctx.cur = dst
        return
    if is_character_data(builder, n.target):
        # CHARACTER target: ``add_descriptors`` registers no container for it, so
        # emitting the store mints a descriptor-less AccessNode that KeyErrors in
        # the first ``used_symbols`` walk of any post-gen pass.  See
        # :func:`is_character_data`.
        return
    if n.target in builder.complex_component_aliases:
        # Complex-as-2-reals component alias write (``qg(c, i) = ...``): a
        # staged read-modify-write on the complex source's element, setting
        # component ``c`` (re/im).  No descriptor / no View -- handled wholly
        # in a tasklet with ``.real()`` / ``.imag()``.
        ctx.flush(builder, region)
        ctx.ensure(region)
        emit_complex_component_assign(builder, ctx.cur, n, builder.nid(), ctx.iter_map)
        return
    if n.target_is_array or assign_reads_array(n, builder.arrays):
        ctx.flush(builder, region)
        ctx.ensure(region)

        # WAR / WAW hazard guard.  When the current state already
        # contains tasklets that read or write any array this new
        # assign touches, force a new state so state-edge ordering
        # enforces Fortran's sequential semantics.  Without this,
        # the codegen scheduler (which sees only RAW dependencies
        # on shared AccessNodes) is free to reorder sibling tasklets
        # that share underlying storage  --  yielding the WAR-violation
        # diagnosed at commit a9bf02173 (cloudsc Section 4.5).
        # This is the realised-graph form of the same sequential-
        # semantics invariant ``_sibling_rw_hazard`` enforces on an
        # AST-list (``emit_loop``'s flat ``child_assigns`` path): a
        # correctness change to one must be mirrored in the other.
        # Here ``has_structured`` / IF-body emission processes children
        # one at a time and would otherwise share the current state, so
        # the check runs against ``ctx.cur``'s already-built nodes.
        from dace.sdfg.nodes import AccessNode, Tasklet
        from dace.sdfg.state import SDFGState

        if isinstance(ctx.cur, SDFGState):
            prior_writes = set()
            prior_reads = set()
            for nd in ctx.cur.nodes():
                if isinstance(nd, AccessNode):
                    has_w = any(isinstance(e.src, Tasklet) for e in ctx.cur.in_edges(nd))
                    has_r = any(isinstance(e.dst, Tasklet) for e in ctx.cur.out_edges(nd))
                    if has_w:
                        prior_writes.add(nd.data)
                    if has_r:
                        prior_reads.add(nd.data)
            new_reads = {ac.array_name for ac in n.accesses if ac.is_read and ac.array_name in builder.arrays}
            new_writes = {n.target} if (n.target_is_array and n.target in builder.arrays) else set()
            new_writes |= {ac.array_name for ac in n.accesses if ac.is_write and ac.array_name in builder.arrays}
            # A reassigned SCALAR temp has the same WAR/WAW hazard as an array
            # but is invisible to the array-only sets above.  Fortran reuses a
            # scalar freely (``tmp = rho_i(i); u = tmp*x; tmp = rho_i(i-1);
            # v = tmp*y``); the bridge maps every use of ``tmp`` onto one DaCe
            # scalar, so the second write + its reads share storage with the
            # first.  DaCe expresses scalar dataflow as values, not ordered
            # memory, so two writes to one scalar in a state carry no ordering
            # and the scheduler may hoist the second write before the first
            # write's reads -- the NPB-LU viscous-flux miscompile (``u21i`` read
            # ``rho_i(i-1)`` instead of ``rho_i(i)``).  Add the scalar *target*
            # to ``new_writes`` so a re-store of an already-read/written scalar
            # forces a new state (each scalar is then written at most once per
            # state -> no intra-state WAR).  Deliberately NOT adding scalar
            # *reads* to ``new_reads``: a scalar RAW (``b = a+1`` after
            # ``a = ...``) is already serialised by the shared AccessNode edge,
            # and splitting on it would fragment almost every straight-line
            # block.  ``prior_reads`` / ``prior_writes`` above already see scalar
            # AccessNodes, so WAR/WAW resolve correctly.
            if n.target in builder.scalars:
                new_writes |= {n.target}
            # RAW: new reads vs prior writes (state-edge would chain through
            # the shared AccessNode anyway, but be explicit).
            # WAR: new writes vs prior reads.
            # WAW: new writes vs prior writes.
            hazard = (new_reads & prior_writes) or (new_writes & prior_reads) or (new_writes & prior_writes)
            if hazard:
                ctx.new_state(builder, region, label=f"asn_{n.target}_{builder.nid()}")

        # Inline indirect accesses: ``vn(iqidx(je,jb,1), jk, iqblk(je,jb,1))``
        # inside an IF body skips ``emit_loop``'s batch path, so the
        # indirect symbols would otherwise never get minted.
        indirect_syms = mint_indirect_syms(builder, ctx, region, n)
        emit_tasklet(builder, ctx.cur, n, builder.nid(), ctx.iter_map, indirect_syms or None)
        return
    ctx.pending.append((n.target, n.expr))


def emit_symbol_init(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Stage a position-array -> SDFG-symbol read at SDFG entry.

    The bridge mints one of these for every ``arr(consts)`` it sees used
    as an array index, section bound, or shape extent (e.g.
    ``a(pos(1):pos(2))`` or ``allocate(buf(shp(1,2,1)))``).  ``n.target``
    is the symbol name (``__sym_pos_1`` / ``__sym_shp_1_2_1``), ``n.expr``
    the source array name, and ``n.pos_indices`` the per-dim 1-based
    Fortran indices.  We add the symbol and emit an interstate edge
    ``__sym_pos_1 = pos[0]`` (``__sym_shp_1_2_1 = shp[0, 1, 0]``) so every
    memlet / shape referencing the symbol resolves to a closed-form
    expression rather than a data lookup DaCe can't represent in a subset.
    """
    sym = n.target
    # Phantom object-alias member names (``p_pat_fn1_n_pnts``) resolve to
    # the real flattened SDFG symbol/array; read the symbol-init value from
    # there so the interstate edge doesn't carry an unregistered name.
    arr = resolve_object_member(builder, n.expr) or n.expr
    idxs = list(n.pos_indices or [])
    if not idxs:  # back-compat: scalar mirror on loop_lower
        idxs = [int(n.loop_lower)]
    if sym not in ctx.sdfg.symbols:
        ctx.sdfg.add_symbol(sym, dace.int64)
    ctx.flush(builder, region)
    ctx.ensure(region)
    dst = region.add_state(f"sym_init_{sym}_{builder.nid()}")
    # Reference the source without a subscript when it isn't a real
    # multi-element data array:
    #   * ``arr`` is already a SYMBOL -- a flattened struct-member scalar
    #     promoted to a shape symbol (QE ``dfftt%ngm`` -> ``dfftt_ngm``)
    #     holds the value directly; ``dfftt_ngm[0]`` would subscript a
    #     symbol and ``sdfg.validate`` raises ``KeyError`` looking it up
    #     as data.
    #   * ``arr`` is a Scalar on the SDFG (the bridge folds length-1
    #     transients to Scalar) -- a Scalar has no subscript.
    # Otherwise emit the (multi-dim) 0-based subscript.
    from dace.data import Scalar

    src_desc = ctx.sdfg.arrays.get(arr)
    if arr in ctx.sdfg.symbols or isinstance(src_desc, Scalar):
        read_expr = arr
    else:
        # A one-element member has no offset symbol: its lower bound is 1.
        lower = [f"offset_{arr}_d{d}" if f"offset_{arr}_d{d}" in ctx.sdfg.symbols else "1" for d in range(len(idxs))]
        read_expr = f"{arr}[{', '.join(f'{i} - {lb}' for i, lb in zip(idxs, lower, strict=True))}]"
    region.add_edge(ctx.cur, dst, InterstateEdge(assignments={sym: read_expr}))
    ctx.cur = dst


def _fortran_subs_to_dace(expr: str, builder: SDFGBuilder) -> str:
    """Rewrite every ``<arr>[<idx>, ...]`` substring in ``expr`` to
    DaCe 0-based form ``<arr>[(<idx>) - offset_<arr>_d<i>, ...]`` for
    each known array.  Used by ``emit_loop`` to convert Fortran-form
    bound expressions (e.g. ``row_ptr[(i_0+1)]``) into valid DaCe
    subscripts before they land in a LoopRegion's init / cond.
    Non-array names (or untracked synthesised arrays) are left
    unchanged.  Walks brackets balanced via ``find_array_subscripts``
    so nested subscripts are handled correctly."""
    if not isinstance(expr, str):
        return expr
    # Phantom object-alias scalar members (loop bounds, steps, ...) resolve to
    # real SDFG symbols; rewrite them before the array-subscript pass so the
    # LoopRegion's init/cond/update expressions reference registered names.
    expr = resolve_object_member_expr(builder, expr)
    if "[" not in expr:
        return expr

    def resolver(n):
        return resolve_object_member(builder, n)

    matches = list(find_array_subscripts(expr, builder.arrays, resolver))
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
    """A bound / condition expression is trivial when it's a bare
    identifier or a single integer literal -- hoisting it to a symbol
    would be pure ceremony.  Anything with operators, brackets, or
    whitespace is non-trivial and gets hoisted.

    A bare identifier naming a DATA ARRAY is NOT trivial: it is a pointer in C, so leaving it in a
    condition emits ``if (arr)`` -- always true for a non-null pointer -- instead of reading an
    element (QE ``IF (upf(np) % tpawp)``, whose flattened access renders as the bare
    ``upf_tpawp``).  Pass ``builder`` to enable that check; the staging path then lifts the read
    through the per-occurrence connector machinery, which applies the access's own subscript.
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
    """Every name the routine may STORE INTO, walked once and memoised.

    Deliberately over-approximate: a name is counted as written when it is an
    assign/reduce/copy target, a non-read access, a loop iterator, or an
    argument of ANY call (a Fortran callee's ``intent`` is not visible at this
    level, so an argument is assumed writable).  Over-approximating only costs
    a missed reuse; under-approximating would license a WRONG reuse.

    A name absent from the result is therefore read-only for the whole routine.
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
    """The cache key under which ``cond`` may be reused, or ``None``.

    Reuse is sound only when re-evaluating the condition later is guaranteed to
    give the same answer, so every name it reads must be a source-level datum
    the routine never writes.  Bail on anything else -- an unknown identifier
    could be a builder-minted symbol (``<arr>_at7``, ``if_cond_3``) that IS
    reassigned per statement, and reusing across one of those rotates the read
    exactly like the bug this file's hoisting rules already guard against.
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
    """Rewrite bare references to scalar ``(1,)``-shape SDFG data
    descriptors as ``name[0]``.

    Interstate-edge assignments do not auto-dereference scalar-array
    data on the LHS / RHS the way tasklet codegen does (``int _in_x =
    x[0];``).  Any module-level scalar exposed on the SDFG as a
    ``(1,)``-Array (the bridge's default for module variables that
    are not promoted to symbols) must therefore be referenced as
    ``name[0]`` in interstate expressions or the C++ unparser emits
    ``int64_t loopend_N = (x - 1);`` -- pointer arithmetic against a
    ``int*`` parameter -- and the build fails.

    :param expr_str: a rendered expression string headed for an
        ``InterstateEdge.assignments`` value or condition.
    :param ctx: the build context (carries ``ctx.sdfg`` whose
        ``.arrays`` map is the source of truth for shapes).
    :returns: ``expr_str`` with bare names of scalar arrays substituted
        for ``name[0]``; identifiers that are not scalar arrays, are
        already subscripted, or aren't known to the SDFG are left
        untouched.
    """
    import re

    if not isinstance(expr_str, str) or not expr_str:
        return expr_str

    sdfg_arrays = ctx.sdfg.arrays

    def _is_scalar_array(name: str) -> bool:
        # Only ``(1,)``-shape ``dace.data.Array`` entries need
        # dereferencing -- ``dace.data.Scalar`` is passed by value in
        # the C++ signature, so subscripting one ('``n[0]``' where ``n``
        # is a plain ``int``) is a hard compile error.
        desc = sdfg_arrays.get(name)
        if not isinstance(desc, dace.data.Array):
            return False
        shape = tuple(desc.shape)
        if len(shape) != 1:
            return False
        try:
            return int(shape[0]) == 1
        except (TypeError, ValueError):
            return False

    out = []
    pos = 0
    for m in re.finditer(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expr_str):
        name = m.group(0)
        out.append(expr_str[pos : m.start()])
        # Skip when already subscripted (next non-space char is ``[``).
        tail = expr_str[m.end() :]
        already_subscripted = tail.lstrip().startswith("[")
        if _is_scalar_array(name) and not already_subscripted:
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
    """Stage a non-trivial loop-bound expression onto a fresh
    ``<prefix>_<nid>`` ``int64`` symbol via a pre-LoopRegion interstate
    edge, so the LoopRegion's init / cond carry only a symbol name.

    :param expr_str: the rendered bound expression.
    :param prefix: symbol-name prefix (``loopend`` / ``loopbegin``).
    :param body_writes: names the loop body may store into. Fortran fixes the trip count at entry, so
                        a bare name among them is hoisted too; the loop condition re-reads it otherwise.
    :returns: the new symbol name, or ``None`` when ``expr_str`` is a
              trivial bound (the caller keeps its original value).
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
    """Sequential-semantics hazard test over a list of sibling assign
    ASTNodes (the AST-list form of the invariant ``emit_assign``'s
    in-state guard enforces on the realised graph).

    An inlined elemental body like ``f = g*g; g = g/(1+g)`` puts both
    tasklets in one state with no dataflow edge; since both access
    nodes back the same non-transient storage, DaCe's scheduler (which
    honours only RAW edges on shared AccessNodes) may reorder the write
    ahead of the read and clobber the value.  When this returns true
    the caller must emit one state per assign so state-edge ordering
    enforces Fortran order.  Both a forward pass (read after an earlier
    sibling's write) and a reverse pass (read before a later sibling's
    write) are checked.

    :param assigns: sibling assign ASTNodes in source order.
    :returns: ``True`` if any name-sharing R/W pair would race in one
        state.
    """
    write_names_so_far: set[str] = set()
    for a in assigns:
        reads = {ac.array_name for ac in a.accesses if ac.is_read}
        if reads & write_names_so_far:
            return True
        for ac in a.accesses:
            if ac.is_write:
                write_names_so_far.add(ac.array_name)
            if ac.is_read and ac.array_name in {ac2.array_name for ac2 in a.accesses if ac2.is_write}:
                # self-update within one assign  --  fine (handled by
                # the write-sink logic in emit_tasklet), but any later
                # sibling that reads the same name must be in a new
                # state so it sees the updated value.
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
    """Names an interstate-assignment RHS reads, the array of a subscript included.

    An identifier scan: a symbolic parse sees ``idx[i]`` as a call and loses ``idx``.  It also
    yields function names, which only ever over-approximates the read set.
    """
    return set(re.findall(r"[A-Za-z_]\w*", str(rhs)))


def _hoist_hazard_targets(hoisted_pairs: Sequence[tuple[str, str]], later_targets: set[str]) -> set[str]:
    """Targets in ``hoisted_pairs`` that MUST NOT be hoisted ahead of ``later_targets``.

    An assignment lifted onto a pre-``body`` interstate edge runs BEFORE everything the hoist
    skips past, so one reading a name defined there would read the PREVIOUS iteration's (or, first
    iteration, an uninitialised) value.  QE's ``qvan2``: ``qm = qmod(ig)*dqi`` is a compute (real*8
    tasklet) and ``i0 = INT(qm) + 1`` a symbol -- hoisting ``i0`` rotates it by one iteration.
    Closes transitively: an assignment reading a hazardous target is hazardous too (``i1 = i0 + 1``).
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
    """True if emitting assign ``a`` would RE-WRITE a scalar whose prior
    value is still live (already read or written) in ``state``.

    The reused-scalar WAR/WAW that ``_sibling_rw_hazard`` cannot see:
    Fortran reuses a scalar freely (``tmp = rho_i(i); u = tmp*x;
    tmp = rho_i(i-1); v = tmp*y``), but ``accesses`` only carries ARRAY
    AccessInfo -- the scalar target and scalar reads come from a separate
    token scan in ``emit_tasklet`` -- so the sibling-list test never sees
    ``tmp``'s two writes.  The bridge maps every use of ``tmp`` onto ONE
    DaCe scalar; two writes to it in a single state carry no ordering, so
    DaCe's scheduler may hoist the second write before the first write's
    reads (the NPB-LU viscous-flux miscompile: ``u21i`` read ``rho_i(i-1)``
    instead of ``rho_i(i)``).  Splitting a new state at the re-write makes
    each scalar written at most once per state, so the interstate edge
    orders the second write after the first write's reads.

    Granular by design: only the WAR/WAW re-write of a scalar already in
    the state triggers a split -- a benign scalar RAW (``b = a+1`` after
    ``a = ...``) is already serialised by the shared AccessNode edge and is
    NOT split on (else nearly every straight-line loop body would shatter
    into one-state-per-assign).  Mirror of ``emit_assign``'s realised-graph
    guard for the ``has_structured`` / IF-body path; keep the two in sync.
    """
    tgt = a.target
    if tgt is None or tgt not in builder.scalars:
        return False
    from dace.sdfg.nodes import AccessNode, Tasklet

    for nd in state.nodes():
        if isinstance(nd, AccessNode) and nd.data == tgt:
            # tgt already WRITTEN (WAW) or READ (WAR) in this state.
            if any(isinstance(e.src, Tasklet) for e in state.in_edges(nd)):
                return True
            if any(isinstance(e.dst, Tasklet) for e in state.out_edges(nd)):
                return True
    return False


def emit_loop(
    builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion, iter_map: dict[str, str] | None = None
) -> None:
    """Fortran DO loop -> LoopRegion with exact Fortran bounds."""
    # Flush any pending scalar assigns from earlier siblings INTO the
    # parent region.  Without ``region`` here, ``ctx.flush`` would land
    # them in ``ctx.sdfg`` (the top-level SDFG)  --  disconnected from the
    # nested loop and orphaned: e.g. ``acc = 0.0d0`` ahead of an inner
    # ``do j = ...`` would surface as a duplicate top-level ``s_*``
    # state with no incoming edge, making the parent CFG's start block
    # ambiguous.
    ctx.flush(builder, region)
    # The bridge keeps the source loop iterator names -- the
    # ``UniqueLoopIterators`` post-pass (run from ``SDFGBuilder.build()``
    # via ``_run_post_gen_passes``) renames every ``LoopRegion.loop_var``
    # to a globally-unique ``_loop_it_<N>`` symbol and propagates the
    # rename through the body.  ``emit_loop`` therefore uses the
    # source-Fortran iter name verbatim, and ``iter_map`` is the
    # identity map kept here only so the few callers that still pipe
    # expressions through ``rename_iters`` see a no-op rather than a
    # missing dict.
    if iter_map is None:
        iter_map = dict(ctx.iter_map) if ctx.iter_map else {}

    uid = n.loop_iter

    # ``arr[idx]`` (Fortran 1-based) -> DaCe 0-based form so the
    # LoopRegion's init / cond hit the correct element.
    bound = _fortran_subs_to_dace(n.loop_bound, builder)
    lower_expr = _fortran_subs_to_dace(n.loop_lower_expr, builder) if n.loop_lower_expr else ""
    lower = lower_expr or (n.loop_lower if n.loop_lower >= 0 else 1)

    # Hoist non-trivial bounds onto pre-LoopRegion symbols so the
    # LoopRegion's init / cond carry only symbol names -- the bridge
    # then doesn't need to embed expression-rewrite logic in bound
    # rendering (the hoisted assignment goes through the same
    # interstate-edge symbol-staging path indirect-array reads use).
    # Bare-symbol bounds the body leaves alone are skipped; the staging would be pure noise.
    body_writes = written_names(builder, n.children)
    _b = _hoist_bound_to_symbol(ctx, region, builder, str(bound), "loopend", body_writes)
    if _b is not None:
        bound = _b
    _l = _hoist_bound_to_symbol(ctx, region, builder, str(lower), "loopbegin", body_writes)
    if _l is not None:
        lower = _l

    iter_map = {**iter_map, n.loop_iter: uid}

    # ``DO i = a, b, step`` semantics.  Flang's ``fir.do_loop``
    # carries (lower, upper, step) literally  --  for forward step the
    # iter walks lower->upper inclusive; for negative step the
    # MLIR-level lower is actually the START (e.g. NCLV-1 for ``DO
    # JN = NCLV-1, 1, -1``) and upper is the END (1).  The bridge
    # passes them through as ``loop_lower`` and ``loop_bound`` without
    # reordering, so emit_loop is responsible for picking the right
    # one as init.
    step = n.loop_step
    step_expr = n.loop_step_expr or ""
    trip = ""

    if step_expr:
        # Symbolic step  --  ``DO jbnd = jstart, jend, many_fft``
        # where ``many_fft`` is a runtime config integer, or
        # ``DO j = 1, n, stride_arr(idx)`` where the step reads an
        # array element.  Apply the same hoist-to-symbol path the
        # bounds use so the update_expr stays a bare symbol -- this
        # keeps the bridge's "loop iterator / array access / loop
        # bounds are symbols" design consistent, and the Fortran
        # 1-based -> DaCe 0-based conversion of ``arr(idx)`` to
        # ``arr[(idx) - offset_arr_d0]`` happens once on the
        # hoisted interstate-edge assignment instead of being
        # embedded in the loop body.  The sign is a runtime value and
        # DaCe reads a loop end only off ``iter < end``, so the loop counts
        # Fortran's trip count and derives the iterator from it.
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
        # Reverse: ``loop_lower`` is the START (the larger value),
        # ``loop_bound`` is the END (the smaller value).  Iter walks
        # from lower DOWN to bound, inclusive.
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
    # CHARACTER-target stores are dropped here as they are in ``emit_assign``:
    # this flat batch path calls ``emit_tasklet`` directly, so it needs its own
    # copy of the guard.
    child_assigns = [c for c in children if c.kind == "assign" and not is_character_data(builder, c.target)]
    # Anything beyond nested DO loops and plain assignments (IF/ELSE,
    # WHILE, reductions, library-node calls, ...) forces the generic
    # state-machine walk  --  the flat ``body`` tasklet path can't host
    # interstate edges.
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
                emit_loop(builder, inner_ctx, c, loop, iter_map)
            elif c.kind == "assign":
                emit_assign(builder, inner_ctx, c, loop)
        inner_ctx.flush(builder, loop)
    elif child_assigns:
        # Inline indirect accesses (``z_kin(edge_idx(jc,k), jk)``) mint a
        # fresh ``<arr>_at<gid>`` SDFG symbol per occurrence; the value is
        # assigned on an interstate edge so a new state is forced before
        # the compute tasklet runs.
        indirect_syms = collect_indirect(builder, child_assigns)

        # Scalar-staged indirection (``ci0 = icidx(je, jb, 1); w(ci0,...)``):
        # the bridge classifies ``ci0`` as a symbol (it feeds an
        # ``hlfir.designate`` index downstream), so the assign cannot land
        # as a tasklet  --  DaCe has no array named ``ci0``.  Lift each such
        # assign onto the same pre->body interstate edge that hosts the
        # inline indirect symbols; the consuming tasklet then reads the
        # symbol value uniformly.  The compute tasklets run on the
        # remaining (array-target) child assigns.
        symbol_assigns = [a for a in child_assigns if a.target in builder.symbols]
        compute_assigns = [a for a in child_assigns if a.target not in builder.symbols]

        # Serialise sibling assigns that share an array as RW (see
        # ``_sibling_rw_hazard``): one state per assign when hazardous.
        serialise = _sibling_rw_hazard(compute_assigns)

        # For each indirect symbol, emit an ``InterstateEdge`` carrying
        # its assignment.  Nested indirection (``idx1[idx2[idx3[i]]]``)
        # mints one symbol per level, innermost-first; placing each one
        # on its OWN interstate edge in that order lets the outer levels
        # read the inner symbol's value through DaCe's normal symbol
        # propagation -- a single edge with all assignments triggers the
        # race-condition validator because edge-side assignments are
        # treated as parallel.  Empty intermediate states are fine; DaCe
        # collapses the chain at codegen time.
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
        # Two hoists to check, in the order the fast path below emits them.  Group 1 (the inline
        # indirect symbols) clears BOTH the group-2 symbol assignments and the computes; group 2
        # clears only the computes.
        hazardous = _hoist_hazard_targets(symbol_assign_pairs, compute_targets)
        hazardous |= _hoist_hazard_targets(per_sym_assigns, compute_targets | {t for t, _ in symbol_assign_pairs})

        # A symbol assign after a compute cannot hoist over it either: the compute may read the old value.
        if hazardous or any(
            a.target not in builder.symbols and b.target in builder.symbols for a, b in pairwise(child_assigns)
        ):
            # At least one hoisted assignment reads a value something it skips past defines, so the
            # hoist would rotate it by an iteration (see ``_hoist_hazard_targets``).  Emit the batch
            # statement by statement in SOURCE order instead: computes land in the current state,
            # each symbol assignment rides the interstate edge that opens the next one, and each
            # statement's indirect symbols are defined immediately before it.  Costs extra states --
            # DaCe fuses them back -- and buys the def-before-use the hoist broke.
            sym_rhs = dict(per_sym_assigns)
            pre = loop.add_state(f"pre_{builder.nid()}")
            materialize_indirect_view_sources(builder, pre, indirect_syms)
            cur = pre
            edge = InterstateEdge()
            batch_lhs: set[str] = set()
            emitted_syms: set[str] = set()
            sym_i = compute_i = 0
            for a in child_assigns:
                # This statement's inline indirect symbols, innermost-first.  NEVER a blanket
                # prefix as in the fast path: their RHS may read a symbol an earlier statement
                # assigns (QE ``eigts1(mill(1, iv_d), na)`` right after ``iv_d = igk_exx(ig)``).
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
            # A view_alias read ONLY as an inline indirect index is never touched
            # from a state, so its source->view link would never be installed.
            # Install it here, in ``pre`` -- ahead of the ``sym_*`` states whose
            # interstate edges read it.
            materialize_indirect_view_sources(builder, pre, indirect_syms)
            cur = pre
            # Indirect symbols first (innermost -> outermost).  Each
            # gets a fresh state so its assignment can reference the
            # symbol set on the previous edge.
            for sym, rhs in per_sym_assigns:
                nxt = loop.add_state(f"sym_{sym}_{builder.nid()}")
                loop.add_edge(cur, nxt, InterstateEdge(assignments={sym: rhs}))
                cur = nxt
            # Stage-staged scalar->symbol writes.  Most are independent
            # (``ci0 = icidx(je, jb, 1)``) and share one edge, but some
            # CHAIN (``qvan2_i1 = qvan2_i0 + 1`` right after ``qvan2_i0 =
            # int32(qm) + 1``).  DaCe forbids an interstate assignment
            # whose RHS reads a name written on the SAME edge (no defined
            # order), so a pair whose RHS references a target written
            # EARLIER in the current batch must open a NEW edge (the prior
            # batch then sits on the preceding edge).  Dependency detected
            # via the RHS's SYMBOLIC free-symbols (robust to substrings /
            # the ``int32(...)`` typecast function, which is not a symbol).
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

        if serialise:
            # Array RW hazard among siblings (``_sibling_rw_hazard``):
            # one state per assign so state-edge ordering enforces Fortran
            # order.  (Conservative full serialisation; also subsumes any
            # scalar reuse in the body.)
            prev = body
            for idx, a in enumerate(compute_assigns):
                if idx == 0:
                    _emit_one(prev, a, idx)
                    continue
                nxt = loop.add_state(f"body_{builder.nid()}")
                loop.add_edge(prev, nxt, InterstateEdge())
                _emit_one(nxt, a, idx)
                prev = nxt
        else:
            # No array hazard, but a reused SCALAR temp (``tmp = a; .. ;
            # tmp = b; ..``) still races in one state -- start a new state
            # only at the re-write point so each scalar is written at most
            # once per state.  Granular: most assigns stay fused in ``body``.
            prev = body
            for idx, a in enumerate(compute_assigns):
                if idx > 0 and _scalar_reassign_in_state(prev, a, builder):
                    nxt = loop.add_state(f"body_{builder.nid()}")
                    loop.add_edge(prev, nxt, InterstateEdge())
                    prev = nxt
                _emit_one(prev, a, idx)


def mint_indirect_syms(builder: SDFGBuilder, ctx: Ctx, region: ControlFlowRegion, n: NodeLike) -> dict[str, str]:
    """Mint one symbol per inline indirect index of ``n`` on interstate edges after ``ctx.cur``.

    Without them the memlet subset would carry the bare index array (``ngc[smap_idx[mc] - 1]``, which
    is no valid subset, or a pointer-vs-int multiply in codegen).  Chained one symbol per state so inner
    indirects are available to outer ones.

    :returns: the Fortran-style expression -> symbol map for :func:`emit_tasklet`.
    """
    return materialize_indirect_syms(builder, ctx, region, collect_indirect(builder, [n]))


def materialize_indirect_syms(
    builder: SDFGBuilder, ctx: Ctx, region: ControlFlowRegion, indirect_syms: dict[str, str]
) -> dict[str, str]:
    """Assign each symbol of ``indirect_syms`` (expression -> symbol, innermost first) on an interstate edge after
    ``ctx.cur``, one state per symbol, and leave ``ctx.cur`` on the last one.

    :returns: ``indirect_syms``.
    """
    if not indirect_syms:
        return indirect_syms
    # See ``materialize_indirect_view_sources``: ``ctx.cur`` precedes the
    # ``sym_*`` states minted below, so the view_alias link lands first.
    materialize_indirect_view_sources(builder, ctx.cur, indirect_syms)
    for expr, sym in indirect_syms.items():
        # Scalar-index promotion: ``expr`` is the bare scalar name (no
        # ``[``), read straight into the symbol; the array-indirect case
        # goes through indirect_to_dace.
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
    """Compute an array-dependent control-flow condition into a SCALAR
    transient via a tasklet; return ``(new_pre_state, scalar_name)``.

    Per the codeblock rule the LoopRegion / ConditionalBlock then reads the
    scalar by its BARE name (no ``[0]``).  Internal condition values are
    never length-1 Arrays -- those are reserved for values returned outside
    the SDFG.  Registering ``sym`` in ``builder.scalars`` routes
    ``emit_tasklet``'s scalar-output path (``Memlet(sym, subset='0')``); the
    array reads still wire through per-occurrence ``_in_<arr>_<n>``
    connectors + memlets.
    """
    if sym not in ctx.sdfg.arrays:
        ctx.sdfg.add_scalar(sym, dace.int64, transient=True, find_new_name=False)
    builder.scalars.setdefault(sym, SyntheticVar(fortran_name=sym, dtype="int64", role="scalar"))
    pre = _anchor_views_referenced_in_expr(builder, cond, region, pre, ctx.sdfg)
    synth = SyntheticNode(kind="assign", target=sym, expr=cond, target_is_array=False, accesses=cond_accesses)
    ctx.cur = pre
    indirect_syms = mint_indirect_syms(builder, ctx, region, synth)
    nxt = region.add_state(f"pre_{sym}")
    region.add_edge(ctx.cur, nxt, InterstateEdge())
    ctx.cur = nxt
    emit_tasklet(builder, nxt, synth, builder.nid(), ctx.iter_map, indirect_syms or None)
    return StagedCondition(nxt, sym)


def _dedupe_cond_accesses(accesses: Sequence[AccessLike] | None) -> list[AccessLike]:
    """Deduplicated condition accesses, source order preserved.

    Drops repeat ``(array, subscripts, direction)`` entries so one access
    stages one connector.
    """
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
    """Rewrite ``intent(out/inout)`` scalars as ``name[0]`` in ``cond``.

    Those scalars live in length-1 backing arrays on the SDFG, so the
    interstate condition must read element 0.
    """
    for nm, v in builder.scalars.items():
        if v.intent in ("out", "inout"):
            cond = re.sub(rf"\b{re.escape(nm)}\b", f"{nm}[0]", cond)
    return cond


def _cond_access_counts_match(cond: str, cond_array_reads: Sequence[AccessLike], builder: SDFGBuilder) -> bool:
    """True when every array read in ``cond`` has exactly one access entry.

    Compares textual occurrences of array names against access counts; a
    mismatch means the access list does not cover the expression, so the
    tasklet lift is unsafe.
    """
    text_occ: Counter[str] = Counter()
    for tok in re.findall(r"\b([A-Za-z_]\w*)\b", cond):
        if tok in builder.arrays:
            text_occ[tok] += 1
    access_count: Counter[str] = Counter()
    for ac in cond_array_reads:
        access_count[ac.array_name] += 1
    return not any(text_occ[k] != access_count[k] for k in set(text_occ) | set(access_count))


def emit_while(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Fortran ``DO WHILE``  --  lifted by ``lift-cf-to-scf`` into scf.while
    and extracted as ``kind="while"``.  Emit a DaCe LoopRegion whose
    condition is ``True`` (the bridge's faithful walker folds any
    break-on-false into a ``break`` child node inside the body).
    """
    pre = ctx.flush_and_ensure(builder, region)
    cond = rendered_condition(n)

    # Mirror the ``emit_cond`` cond-rewrite pipeline so a real
    # ``DO WHILE (a(i) > thr)`` doesn't relapse the bugs already
    # fixed for ``IF``.  Today the bridge folds break-on-false into
    # ``break`` nodes and sends ``True`` here -- but the day a real
    # condition lands, every gap below was an emit_cond fix:
    cond = _rewrite_section_aliases_in_expr(builder, cond)

    # When the condition references arrays, lift it through a
    # tasklet-into-scalar-transient (same per-occurrence connector
    # machinery emit_tasklet uses for assigns) so the array reads
    # get proper memlets instead of bare-pointer interstate-edge
    # free symbols.  The scalar-``[0]`` rewrite for inout scalars
    # is skipped on the lift path (would survive past the rewriter
    # and surface as ``_in_<nm>[0]`` against a scalar connector).
    cond_accesses = _dedupe_cond_accesses(n.accesses)
    cond_array_reads = [ac for ac in cond_accesses if ac.is_read and ac.array_name in builder.arrays]
    will_lift = bool(cond_array_reads)
    if will_lift and not _cond_access_counts_match(cond, cond_array_reads, builder):
        will_lift = False
    if not will_lift:
        # Legacy path: rewrite intent(out)/inout scalars to ``nm[0]``
        # so the LoopRegion's condition_expr reads the size-1
        # backing array's element 0.
        cond = _rewrite_out_scalar_refs(builder, cond)

    if will_lift and not _is_trivial_bound(cond, builder):
        # Lift an array-dependent loop condition into a SCALAR transient;
        # the LoopRegion reads it by its bare name (no ``[0]``).
        sym = f"while_cond_{builder.nid()}"
        pre, cond = _stage_cond_scalar(builder, ctx, region, pre, sym, cond, cond_accesses)

    loop = LoopRegion(label=f"while_{builder.nid()}", condition_expr=cond)
    region.add_node(loop)
    if pre is not None:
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
    """Return ``(pre_state, cond_expr)`` for a single ``conditional`` branch.

    Staging for one branch of ``emit_cond``: section-alias rewriting, scalar-output subscripting, tasklet-lifting for
    array-reading conditions, and caching of never-written conditions.
    """
    cond = _rewrite_section_aliases_in_expr(builder, rendered_condition(n))

    accesses = n.accesses
    will_lift = bool(accesses) and any(ac.is_read and ac.array_name in builder.arrays for ac in accesses)
    if not will_lift:
        cond = _rewrite_out_scalar_refs(builder, cond)

    if _is_trivial_bound(cond, builder):
        return StagedCondition(pre, cond)

    cond_accesses = _dedupe_cond_accesses(accesses)
    cond_array_reads = [ac for ac in cond_accesses if ac.is_read and ac.array_name in builder.arrays]
    if cond_array_reads and not _cond_access_counts_match(cond, cond_array_reads, builder):
        cond_array_reads = []
    if cond_array_reads:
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
            pre = _anchor_views_referenced_in_expr(builder, cond, region, pre, ctx.sdfg)
            nxt = region.add_state(f"pre_{sym}")
            region.add_edge(pre, nxt, InterstateEdge(assignments={sym: cond}))
            pre = nxt
            ctx.cur = nxt
            cond = sym
    return StagedCondition(pre, cond)


def is_total(builder: SDFGBuilder, n: NodeLike) -> bool:
    """Whether the condition of ``n`` is safe to evaluate ahead of the branches before it, as flattening stages it.

    A branch before it may be what guards a division, an array read or a by-reference (possibly absent) scalar.
    """
    names = set(re.findall(r"[A-Za-z_]\w*", n.condition))
    return not (
        any(ac.is_read and ac.array_name in builder.arrays for ac in n.accesses)
        or "/" in n.condition
        or names & {"int_floor", "FtnMod", "PyMod", "CMod"}
        or any(builder.scalars[nm].intent in ("out", "inout") for nm in names & builder.scalars.keys())
    )


def emit_cond(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """``if (cond) then ... else ... end if`` -> ``ConditionalBlock`` with
    a ``ControlFlowRegion`` per branch.  Subsequent statements land in a
    fresh successor state wired from the block.

    ``else if`` chains emitted by the bridge as nested ``conditional`` nodes
    are flattened into a single multi-branch ``ConditionalBlock`` while the
    next condition :func:`is_total`; the rest stays nested in the else region.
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
    if pre is not None:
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
    """Handler for ASTNode kind=\"declare_transient\".

    Reads ``n.target`` (name), ``n.expr`` (dtype as string), and shape
    from ``n.accesses[0].index_exprs`` (one string per dim).  Calls
    ``declare_synth_array`` to register the SDFG descriptor.

    Resolves ``<src>_d<N>`` shape placeholders against the source array's
    actual SDFG descriptor: the bridge emits these for synthesised
    transients derived from a known source (e.g. a transpose-of-A
    transient picked up by ``MATMUL(A, TRANSPOSE(B))``) but doesn't
    have access to the source's already-registered symbolic shape.
    Without this rewrite the transient would carry a fresh symbol like
    ``b_d1`` that is symbolically distinct from ``b.shape[1]`` and the
    downstream lib node's same-dim validation rejects the mismatch.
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
