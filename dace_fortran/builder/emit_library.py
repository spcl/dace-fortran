# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Library-node + terminator emitters (CopyLibraryNode/FillLibraryNode/MatMul/Transpose/Dot/Reduce
library nodes; BreakBlock/ReturnBlock terminators). Shared shape: flush pending scalars, ensure a
state, add the node, attach edges -- too small individually to earn their own file.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib
import math
import re
from collections.abc import Callable, Sequence
from enum import Enum
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import dace.symbolic
from dace import InterstateEdge, Memlet, dtypes

from dace_fortran import extended
from dace_fortran.builder.access import acc, collect_indirect_in, iter_view_dim_map
from dace_fortran.builder.records import NodeLike, SyntheticNode
from dace_fortran.dace_types import MapRanges, connectors, input_connector, output_connector
from dace_fortran.external import C_TYPES, Arg, ArgKind, CAbi, Intent

if TYPE_CHECKING:
    from dace.sdfg.nodes import AccessNode, LibraryNode, Node
    from dace.sdfg.sdfg import SDFG
    from dace.sdfg.state import ControlFlowRegion, SDFGState

    from dace_fortran.builder import SDFGBuilder
    from dace_fortran.builder.context import Ctx


def pin_sequential[N: LibraryNode](node: N) -> N:
    """Pin a compute library node to a sequential schedule, and return it.

    Bridge output is single-threaded by contract: OpenMP directives in the Fortran are ignored and
    parallelism is applied later by an explicit optimisation pipeline. A library node left on
    ``ScheduleType.Default`` infers to ``CPU_Multicore`` at top level, and its expansion inherits
    that -- which is where every accidental ``#pragma omp parallel for`` in a freshly-lowered SDFG
    comes from.
    """
    node.schedule = dtypes.ScheduleType.Sequential
    return node


#: ``MATMUL(TRANSPOSE(A), B)`` multiplies two operands.
_MATMUL_OPERANDS = 2

#: Intrinsics the bridge recognises but deliberately does not lower. dispatch.cpp still folds the
#: runtime call into a libcall node, so the reject has to happen here, with the reason attached.
UNSUPPORTED_INTRINSICS = {
    "eoshift": "the end-off shift lib node was removed; no target workload needs it",
}

# callee tag -> (input_conns, output_conn); Copy/Memset/Merge/Count libnodes have dedicated
# emitters and bypass this table.
_LIBCALL_CONNECTORS = {
    "MatMul": (("_a", "_b"), "_c"),
    "Dot": (("_x", "_y"), "_result"),
    "Transpose": (("_inp",), "_out"),
    # names must mirror MergeLibraryNode/CountLibraryNode's *_CONNECTOR_NAME constants.
    "MergeLibraryNode": (("_mrg_t", "_mrg_f", "_mrg_mask"), "_mrg_out"),
    "CountLibraryNode": (("_cnt_in",), "_cnt_out"),
    # MINLOC/MAXLOC -> ArgMin/ArgMax; optional _mask connector added by emit_libcall when the
    # source hlfir op carries a mask operand.
    "ArgMin": (("_x",), "_idx"),
    "ArgMax": (("_x",), "_idx"),
    # Fortran CSHIFT -- single-array input + shift-via-symbol output.
    "CShift": (("_x",), "_out"),
    # Fortran NORM2 -- single-array input, scalar output.
    "Norm2": (("_x",), "_out"),
    # Fortran SPREAD -- single-array source, broadcasted destination.
    "Broadcast": (("_src",), "_dst"),
}


def _sym2c(s: Any) -> str:
    """Render a symbolic shape entry as a C expression for an ``(int)(...)`` cast in an
    external-call body."""
    from dace.codegen.common import sym2cpp

    return str(sym2cpp(s))


def _shape_is_symbolic(shape: Sequence[Any]) -> bool:
    """True iff any shape entry isn't an integer literal -- the
    ``dynamic_extents_abi`` callee then needs a runtime extent per dim
    rather than a baked compile-time literal in its ``c_f_pointer``."""
    if not shape:
        return False
    for s in shape:
        try:
            int(s)
        except (TypeError, ValueError):
            return True
    return False


def _parse_reduce_identity(s: str) -> bool | int | float:
    """Resolve a reduce-accumulator-identity string (from the bridge's kRedTable) to its Python
    value. Raises on an unrecognised non-numeric token rather
    than silently mis-reducing."""
    named = {
        "True": True,
        "False": False,
        "inf": math.inf,
        "-inf": -math.inf,
        "math.inf": math.inf,
        "-math.inf": -math.inf,
    }
    if s in named:
        return named[s]
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        raise NotImplementedError(f"unsupported reduction identity {s!r}") from None


#: Datatypes whose Fortran identity also determines the SDFG element type. Byte and derived datatypes need different
#: count/storage semantics and are rejected instead of being replaced with the buffer descriptor's type.
MPI_ELEMENT_DTYPES: dict[str, type[Any]] = {
    "mpi_double_precision": dace.float64,
    "mpi_real8": dace.float64,
    "mpi_real": dace.float32,
    "mpi_real4": dace.float32,
    "mpi_integer": dace.int32,
    "mpi_integer4": dace.int32,
    "mpi_integer8": dace.int64,
}


def _real_part_kind_bytes(dtype: Any) -> int:
    """Bytes of ONE real component of ``dtype``: ``COMPLEX(k)`` counts as ``REAL(k)``, not as 2*k.

    Fortran promotes a mixed-type pair by its real-part kinds, so ``REAL(8) x COMPLEX(4)`` is ``COMPLEX(8)`` although
    both operands occupy 8 bytes.  ``bytes`` is the element size here: the bridge's DOT_PRODUCT operands are plain
    scalar-element arrays, so the only split needed is complex-vs-real.
    """
    return dtype.bytes // 2 if dtype.is_complex() else dtype.bytes


def dot_promotion_dtype(operand_dtypes: Sequence[Any]) -> Any:
    """The dtype Fortran evaluates ``DOT_PRODUCT`` at, given the operands' dtypes.

    The sum runs at the OPERAND promotion kind: the maximum REAL-part kind over the operands (``REAL(4) x REAL(8)``
    is ``REAL(8)``, ``INTEGER(8) x COMPLEX(4)`` is ``COMPLEX(8)``), and the result is complex iff any operand is
    complex.  Keying on ``dtype.bytes`` instead picks ``COMPLEX(4)`` for ``REAL(8) x COMPLEX(4)`` -- both operands
    are 8 bytes -- and accumulates the ``REAL(8)`` operand as a float32.

    With no complex operand the widest operand's own dtype is returned, so a REAL/REAL or INTEGER/INTEGER pair
    keeps its type (and its integrality).  Mixed integer/real operand pairs are NOT promoted by occurrence here:
    they keep whatever the widest operand is, exactly as before this helper existed.
    """
    kind = max(_real_part_kind_bytes(t) for t in operand_dtypes)
    if not any(t.is_complex() for t in operand_dtypes):
        return max(operand_dtypes, key=_real_part_kind_bytes)
    return dtypes.complex128 if kind > 4 else dtypes.complex64


def element_expr(sdfg: SDFG, name: str, subset: str = "0") -> str:
    """One element of ``name`` in an interstate edge: DaCe declares a ``Scalar`` as a plain C value, which has no
    subscript."""
    return name if isinstance(sdfg.arrays[name], dace.data.Scalar) else f"{name}[{subset}]"


def whole_memlet(ctx: Ctx, name: str) -> Memlet:
    return Memlet.from_array(name, ctx.sdfg.arrays[name])


def section_alias_slab(builder: SDFGBuilder, ctx: Ctx, name: str) -> tuple[str, str] | None:
    """``(source, subset)`` of a ``section_alias`` dummy, which has no descriptor of its own, or ``None``."""
    v = builder.arrays.get(name)
    if v is None or v.role != "section_alias":
        return None
    src_desc = ctx.sdfg.arrays.get(v.view_source)
    if src_desc is None:
        raise NotImplementedError(f"section alias {name!r} chains through {v.view_source!r}, which is itself an alias")
    known = set(ctx.sdfg.symbols) | set(ctx.sdfg.arrays)

    def extent(src_dim: int, dummy_dim: int) -> str:
        """The dummy's extent: a trivial section starts at 1 but may end early (``a(1:m)`` passed to ``x(n)``)."""
        ext = v.shape_symbols[dummy_dim] if dummy_dim < len(v.shape_symbols) else ""
        free = {str(f) for f in dace.symbolic.pystr_to_symbolic(ext).free_symbols} if ext and ext != "?" else None
        return ext if free is not None and free <= known else str(src_desc.shape[src_dim])

    parts = [
        f"0:{extent(src_dim, dummy_dim)}" if dummy_dim is not None else f"({slot}) - offset_{v.view_source}_d{src_dim}"
        for src_dim, slot, dummy_dim in iter_view_dim_map(v.view_dim_map)
    ]
    return v.view_source, ", ".join(parts)


def add_copy_node(builder: SDFGBuilder, ctx: Ctx, state: SDFGState, src_name: str, tgt_name: str) -> None:
    """Add a ``CopyLibraryNode`` copying the whole array ``src_name`` into ``tgt_name`` in ``state``. Connector
    names come from the node class so this stays correct across libnode renames."""
    from dace.libraries.standard.nodes import CopyLibraryNode

    src_slab = section_alias_slab(builder, ctx, src_name)
    tgt_slab = section_alias_slab(builder, ctx, tgt_name)
    if src_slab or tgt_slab:
        cp = CopyLibraryNode(name=f"copy_{tgt_name}_{builder.nid()}")
        state.add_node(cp)
        src_data, src_subset = src_slab or (src_name, None)
        tgt_data, tgt_subset = tgt_slab or (tgt_name, None)
        src_memlet = Memlet(data=src_data, subset=src_subset) if src_subset else whole_memlet(ctx, src_data)
        tgt_memlet = Memlet(data=tgt_data, subset=tgt_subset) if tgt_subset else whole_memlet(ctx, tgt_data)
        state.add_edge(acc(builder, state, src_data), None, cp, input_connector(CopyLibraryNode), src_memlet)
        state.add_edge(cp, output_connector(CopyLibraryNode), acc(builder, state, tgt_data), None, tgt_memlet)
        return

    src_desc = ctx.sdfg.arrays[src_name]
    tgt_desc = ctx.sdfg.arrays[tgt_name]

    cp = CopyLibraryNode(name=f"copy_{tgt_name}_{builder.nid()}")
    state.add_node(cp)

    src_access = acc(builder, state, src_name)
    tgt_access = acc(builder, state, tgt_name)
    # An allocatable transient can carry its own symbolic ALLOCATE extent, distinct from the
    # source's; drive the dest memlet off the source's shape when they differ (same rank) so
    # both subsets align -- conformance keeps the dest subset in bounds.
    same_rank_diff_shape = len(src_desc.shape) == len(tgt_desc.shape) and list(src_desc.shape) != list(tgt_desc.shape)
    tgt_memlet = (
        Memlet.from_array(tgt_name, src_desc) if same_rank_diff_shape else Memlet.from_array(tgt_name, tgt_desc)
    )
    state.add_edge(src_access, None, cp, input_connector(CopyLibraryNode), Memlet.from_array(src_name, src_desc))
    state.add_edge(cp, output_connector(CopyLibraryNode), tgt_access, None, tgt_memlet)


def _state_for_whole_write(builder: SDFGBuilder, ctx: Ctx, region: ControlFlowRegion, data: str) -> SDFGState:
    """Current state, or a fresh successor when it already accesses ``data``: the write would reuse that state's
    cached access node, so an earlier read of ``data`` (``out = psic`` before ``psic = 0``) would read it after the
    write."""
    from dace.sdfg.nodes import AccessNode

    state = ctx.flush_and_ensure(builder, region)
    if any(isinstance(nd, AccessNode) and nd.data == data for nd in state.nodes()):
        state = ctx.new_state(builder, region)
    return state


def emit_copy(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Whole-array ``b = a`` -> ``CopyLibraryNode``."""
    target = (section_alias_slab(builder, ctx, n.target) or (n.target,))[0]
    state = _state_for_whole_write(builder, ctx, region, target)
    add_copy_node(builder, ctx, state, n.reduce_src, n.target)  # buildCopyNode stored the source in reduce_src


def emit_memset(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Scalar-zero fill -> ``FillLibraryNode``. Transitions to a fresh successor state so a
    later element write to the same array doesn't race the array-wide write in one state's DAG."""
    from dace.libraries.standard.nodes import FillLibraryNode

    tgt_name = n.target
    # Section-alias dummies route memset through the source array, writing the slab
    # view_dim_map carves out.
    slab = section_alias_slab(builder, ctx, tgt_name)
    if slab is not None:
        src_name, slab_subset = slab
        state = _state_for_whole_write(builder, ctx, region, src_name)
        ms = FillLibraryNode(name=f"memset_{tgt_name}_{builder.nid()}")
        state.add_node(ms)
        tgt_access = acc(builder, state, tgt_name)  # redirects to src via resolve
        state.add_edge(
            ms, output_connector(FillLibraryNode), tgt_access, None, Memlet(data=src_name, subset=slab_subset)
        )
        ctx.new_state(builder, region)
        return

    state = _state_for_whole_write(builder, ctx, region, tgt_name)
    tgt_desc = ctx.sdfg.arrays[tgt_name]

    ms = FillLibraryNode(name=f"memset_{tgt_name}_{builder.nid()}")
    state.add_node(ms)

    from dace.data import View

    if isinstance(tgt_desc, View):
        # View write needs the view -> source direction, not acc's source -> view read link;
        # use a fresh write node + ensure_view_writeback_link (same as tasklet RMW writes).
        from dace_fortran.builder.emit_tasklet import ensure_view_writeback_link

        view_node = state.add_access(tgt_name)
        state.add_edge(ms, output_connector(FillLibraryNode), view_node, None, Memlet.from_array(tgt_name, tgt_desc))
        ensure_view_writeback_link(builder, state, view_node, tgt_name)
        ctx.new_state(builder, region)
        return

    tgt_access = acc(builder, state, tgt_name)
    state.add_edge(ms, output_connector(FillLibraryNode), tgt_access, None, Memlet.from_array(tgt_name, tgt_desc))

    # Force a state break: two incoming memlets on one access node race in DaCe's dataflow DAG.
    ctx.new_state(builder, region)


def emit_symbol_target_via_transient(
    builder: SDFGBuilder,
    ctx: Ctx,
    n: NodeLike,
    region: ControlFlowRegion,
    emit: Callable[[SDFGBuilder, Ctx, NodeLike, ControlFlowRegion], None],
) -> bool:
    """Emit ``n`` whose target is a SYMBOL (``nct = MAXVAL(index_map)`` / ``nst = COUNT(st > 0)`` where the result
    later bounds a loop): a library node writes data, so ``emit`` fills a one-element transient and the symbol is
    assigned from it on the next interstate edge.

    :returns: ``False`` (nothing emitted) when the target is not a symbol.
    """
    if n.target not in builder.symbols:
        return False
    staged, _ = ctx.sdfg.add_array(
        f"{n.target}_staged", [1], ctx.sdfg.symbols[n.target], transient=True, find_new_name=True
    )
    fields = {f.name: getattr(n, f.name) for f in dataclasses.fields(SyntheticNode)}
    emit(builder, ctx, SyntheticNode(**{**fields, "target": staged, "target_is_array": False}), region)
    ctx.flush(builder, region)
    ctx.ensure(region)
    dst = region.add_state(f"post_{n.target}_{builder.nid()}")
    region.add_edge(ctx.cur, dst, InterstateEdge(assignments={n.target: f"{staged}[0]"}))
    ctx.cur = dst
    return True


def emit_libcall(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """``target = matmul(a, b)`` / ``transpose(a)`` / ``dot_product(x, y)`` -> matching DaCe
    library node. ``MatMul`` specializes to GEMM/GEMV/Dot by operand rank."""
    if not emit_symbol_target_via_transient(builder, ctx, n, region, _emit_libcall):
        _emit_libcall(builder, ctx, n, region)


def symbolize_subset_indices(
    builder: SDFGBuilder, ctx: Ctx, region: ControlFlowRegion, subsets: list[str]
) -> list[str]:
    """``subsets`` with each data-dependent index replaced by a symbol assigned before the call.

    A memlet subset can only name symbols, so an argument section indexed through an array
    (``g(idx(a) + 1, :, :)``, subset ``idx[a] + 1 - 1, 0:n, 0:n``) or through a data scalar
    (``g(k, :, :)``) is no valid subset as written. Each such index is read into a symbol on an
    interstate edge after ``ctx.cur``, as the assignment path does, which leaves ``ctx.cur`` on the
    state the call goes into.
    """
    from dace_fortran.builder.emit_cfg import materialize_indirect_syms

    indirect = collect_indirect_in(builder, subsets)
    if not indirect:
        return subsets
    materialize_indirect_syms(builder, ctx, region, indirect)
    rewritten = []
    for sub in subsets:
        # Outermost indirection first: its text contains the inner ones. A staged scalar is a whole token.
        for expr, sym in reversed(indirect.items()):
            sub = sub.replace(expr, sym) if "[" in expr else re.sub(rf"\b{re.escape(expr)}\b(?!\s*\[)", sym, sub)
        rewritten.append(sub)
    return rewritten


def _emit_libcall(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    from dace import dtypes

    from dace_fortran.intrinsics import libnode_spec

    state = ctx.flush_and_ensure(builder, region)

    # hlfir.matmul_transpose (C = MATMUL(TRANSPOSE(A), B)) -> MatMul(transA=True); transpose
    # folds into the BLAS call, no A^T transient. transB is the symmetric case; the node
    # supports it but the bridge only emits A-side today (Flang's op covers only that shape).
    if n.callee == "matmul_transpose":
        if len(n.call_args) != _MATMUL_OPERANDS:
            raise RuntimeError(f"matmul_transpose: expected {_MATMUL_OPERANDS} operands, got {len(n.call_args)}")
        opts = dict(n.options or {})
        opts["transA"] = True
        m_node = SyntheticNode(
            kind="libcall",
            callee="matmul",
            target=n.target,
            target_is_array=n.target_is_array,
            call_args=list(n.call_args),
            call_arg_subsets=list(n.call_arg_subsets or ["", ""]),
            target_subset=n.target_subset,
            accesses=list(n.accesses),
            reduce_axes=list(n.reduce_axes or []),
            options=opts,
        )
        emit_libcall(builder, ctx, m_node, region)
        return

    # Fortran evaluates the RHS first and these nodes cannot run in place: go through a buffer.
    if n.target in n.call_args:
        if n.target_subset or any(ac.is_write for ac in n.accesses):
            raise NotImplementedError(f"{n.callee.upper()} overwriting an operand section of {n.target} is not lowered")
        tgt_desc = ctx.sdfg.arrays[n.target]
        buffer, _ = ctx.sdfg.add_array(
            f"{n.target}_rhs", tgt_desc.shape, tgt_desc.dtype, transient=True, find_new_name=True
        )
        fields = {f.name: getattr(n, f.name) for f in dataclasses.fields(SyntheticNode)}
        emit_libcall(builder, ctx, SyntheticNode(**{**fields, "target": buffer}), region)
        add_copy_node(builder, ctx, ctx.new_state(builder, region), buffer, n.target)
        return

    *arg_subsets, target_subset = symbolize_subset_indices(
        builder, ctx, region, [*(n.call_arg_subsets or []), n.target_subset or ""]
    )
    state = ctx.cur

    spec = libnode_spec(n.callee)
    if spec is None:
        if n.callee in UNSUPPORTED_INTRINSICS:
            raise NotImplementedError(f"{n.callee.upper()} is not supported: {UNSUPPORTED_INTRINSICS[n.callee]}")
        raise RuntimeError(f"unregistered libnode intrinsic {n.callee!r}")
    mod = importlib.import_module(f"dace.libraries.{spec.module}.nodes")
    cls = getattr(mod, spec.node_cls)
    in_conns, out_conn = _LIBCALL_CONNECTORS[spec.node_cls]

    # Transpose needs an explicit dtype for its expansion; CountLibraryNode wants Fortran
    # 1-based dim from reduce_axes; other libnodes infer types from the attached memlets.
    tgt_desc = ctx.sdfg.arrays[n.target]
    has_mask = False
    if spec.node_cls == "Transpose":
        node = cls(f"{spec.name}_{n.target}_{builder.nid()}", dtype=tgt_desc.dtype)
    elif spec.node_cls == "CountLibraryNode":
        # reduce_axes is 0-based; CountLibraryNode's constructor wants Fortran 1-based.
        dim = (n.reduce_axes[0] + 1) if n.reduce_axes else -1
        node = cls(f"{spec.name}_{n.target}_{builder.nid()}", dim=dim)
    elif spec.node_cls in ("ArgMin", "ArgMax"):
        # dim 0-based in reduce_axes (mirrors the Reduce path); back in options; mask=
        # signalled by an extra call_args entry past the first _x source.
        opt_dim = (n.reduce_axes[0] + 1) if n.reduce_axes else None
        back = (n.options or {}).get("back") == "true"
        has_mask = len(n.call_args) > 1
        node = cls(
            f"{spec.name}_{n.target}_{builder.nid()}",
            one_based=True,
            back=back,
            dim=opt_dim,
            mask=has_mask,
        )
    elif spec.node_cls == "CShift":
        # shift/boundary exprs in options['shift']/['boundary'] (Python-compatible strings);
        # axis 0-based in reduce_axes. Free symbols in shift get promoted to SDFG symbols
        # after node creation.
        opts = n.options or {}
        shift_expr = opts.get("shift", None)
        boundary_expr = opts.get("boundary", None)
        shift = dace.symbolic.pystr_to_symbolic(shift_expr) if shift_expr else None
        boundary = dace.symbolic.pystr_to_symbolic(boundary_expr) if boundary_expr else None
        dim = (n.reduce_axes[0] + 1) if n.reduce_axes else 1
        if spec.node_cls == "CShift":
            node = cls(f"{spec.name}_{n.target}_{builder.nid()}", dim=dim, shift=shift)
        else:
            node = cls(f"{spec.name}_{n.target}_{builder.nid()}", dim=dim, shift=shift, boundary=boundary)
        # Promote shift's free symbols to SDFG symbols: otherwise a scalar INTENT(IN) arg may
        # land as a Scalar array and the libnode's symbolic-property reference won't match at
        # arglist time.
        from dace import dtypes

        if shift is not None:
            for sym in shift.free_symbols:
                name = str(sym)
                if name in ctx.sdfg.symbols:
                    continue
                if name in ctx.sdfg.arrays:
                    sym_name = f"__{name}_sym"
                    if sym_name not in ctx.sdfg.symbols:
                        ctx.sdfg.add_symbol(sym_name, dtypes.int64)
                    nxt = region.add_state(f"pre_{spec.name}_{sym_name}")
                    region.add_edge(ctx.cur, nxt, InterstateEdge(assignments={sym_name: element_expr(ctx.sdfg, name)}))
                    ctx.cur = nxt
                    state = ctx.flush_and_ensure(builder, region)
                    node.shift = node.shift.subs(sym, dace.symbolic.symbol(sym_name))
                else:
                    ctx.sdfg.add_symbol(name, dtypes.int64)
    elif spec.node_cls == "Norm2":
        # optional 1-based dim from reduce_axes (empty = whole-array scalar).
        opt_dim = (n.reduce_axes[0] + 1) if n.reduce_axes else None
        node = cls(f"{spec.name}_{n.target}_{builder.nid()}", dim=opt_dim)
    elif spec.node_cls == "Broadcast":
        # SPREAD's inserted axis: bridge stores it 0-based in reduce_axes[0].
        dim = (n.reduce_axes[0] + 1) if n.reduce_axes else 1
        node = cls(f"{spec.name}_{n.target}_{builder.nid()}", dim=dim)
    elif spec.node_cls == "MatMul":
        # transA comes from the matmul_transpose pre-pass (hlfir.matmul_transpose ->
        # callee="matmul", options["transA"]=True), plumbed so SpecializeMatMul emits
        # Gemm(transA=True).
        # Must set transA/transB as Properties AFTER construction, not __init__ kwargs --
        # DaCe's MatMul ABI varies across builds and some reject transA= as a kwarg.
        opts = n.options or {}
        tA = bool(opts.get("transA", False))
        tB = bool(opts.get("transB", False))
        node = cls(f"{spec.name}_{n.target}_{builder.nid()}")
        if tA or tB:
            if not {"transA", "transB"} <= type(node).__properties__.keys():
                raise RuntimeError(
                    "MATMUL(TRANSPOSE(...)) needs a DaCe MatMul exposing "
                    "transA/transB Properties (the transpose folds into the "
                    f"GEMM/GEMV call); the installed {type(node).__module__}."
                    f"{type(node).__name__} exposes none"
                )
            node.transA = tA
            node.transB = tB
    else:
        node = cls(f"{spec.name}_{n.target}_{builder.nid()}")
    # Fortran DOT_PRODUCT(a, b) for complex a is SUM(CONJG(a)*b) (BLAS ?dotc); blas.Dot defaults
    # to the unconjugated ?dotu. MATMUL stays unconjugated, so key this on Dot only.
    first_arg = n.call_args[0] if n.call_args else ""
    first_arg = (section_alias_slab(builder, ctx, first_arg) or (first_arg,))[0]
    if spec.node_cls == "Dot" and n.call_args and ctx.sdfg.arrays[first_arg].dtype.is_complex():
        node.conjugate = True
    state.add_node(pin_sequential(node))

    # call_arg_subsets parallels call_args: empty = whole array, else a DaCe-0-based subset
    # (e.g. "0:3"). Older bridge builds may leave it unpopulated.
    arg_subsets += [""] * (len(n.call_args) - len(arg_subsets))
    # ArgMin/ArgMax mask=True adds a _mask input connector not listed in _LIBCALL_CONNECTORS
    # (optional); append it here.
    effective_in_conns = list(in_conns)
    if has_mask and spec.node_cls in ("ArgMin", "ArgMax"):
        effective_in_conns.append("_mask")
    effective_args = list(n.call_args)
    # Operand promotion kind of a mixed-kind DOT_PRODUCT (None when no operand staging happened).
    common_dtype: Any = None
    if spec.node_cls == "Dot":
        # DOT_PRODUCT is a two-operand intrinsic: a node with any other arity is a malformed bridge node, and the
        # operand indexing below would silently read the wrong entries.
        if len(n.call_args) != 2:
            raise NotImplementedError("DOT_PRODUCT expects two operands")
        # Section aliases are descriptor-less: resolve them to their source before
        # inspecting dtypes or constructing the type-promotion memlets.  The final
        # connector loop used to be the only place that performed this rewrite.
        for arg_i, src in enumerate(effective_args):
            if slab := section_alias_slab(builder, ctx, src):
                effective_args[arg_i], arg_subsets[arg_i] = slab

        # Fortran evaluates DOT_PRODUCT at the OPERAND promotion kind: the sum is accumulated in
        # max(kind(a), kind(b)) and only converted to the result's kind by the assignment.  Promoting to the
        # destination's dtype instead down-converts the higher operand (``REAL(4) x REAL(8) -> REAL(4)`` fed
        # float64 y as float32 and accumulated in float32: 1e8 + 1 - 1e8 cancels to 0 instead of 1).
        # The promotion is over REAL-part kinds, NOT total bytes, and is complex iff any operand is
        # (real(8) x complex(4) -> complex(8), not complex(4)).  See dot_promotion_dtype.
        common_dtype = dot_promotion_dtype([ctx.sdfg.arrays[src].dtype for src in effective_args])
        # BLAS Dot requires equal operand dtypes; stage every operand whose dtype differs from the common kind.
        # The bridge property returns a fresh list, hence the local effective_args.
        for arg_i in (0, 1):
            src = effective_args[arg_i]
            src_desc = ctx.sdfg.arrays[src]
            if src_desc.dtype == common_dtype:
                continue
            sub = arg_subsets[arg_i]
            source_memlet = Memlet(f"{src}[{sub}]") if sub else Memlet.from_array(src, src_desc)
            if not isinstance(source_memlet.subset, dace.subsets.Range):
                raise NotImplementedError("mixed-kind DOT_PRODUCT requires range-based operands")
            extents = list(source_memlet.subset.size())
            # ``str(dtype)``/``ctype`` are C spellings ("dace::complex128", "double"), unusable in an array name.
            kind_tag = common_dtype.type.__name__
            converted, _ = ctx.sdfg.add_array(
                f"{src}_as_{kind_tag}", extents, common_dtype, transient=True, find_new_name=True
            )
            iters = [f"__i{k}" for k in range(len(extents))]
            ranges: MapRanges = {ivar: f"0:{extent}" for ivar, extent in zip(iters, extents, strict=True)}
            source_indices = ", ".join(
                f"({source_memlet.subset[k][0]}) + ({ivar}) * ({source_memlet.subset[k][2]})"
                for k, ivar in enumerate(iters)
            )
            map_entry, map_exit = state.add_map(f"convert_{converted}", ranges)
            map_entry.add_in_connector("IN_src")
            map_entry.add_out_connector("OUT_src")
            map_exit.add_in_connector("IN_dst")
            map_exit.add_out_connector("OUT_dst")
            tasklet = state.add_tasklet(f"convert_{converted}", {"_in"}, {"_out"}, "_out = _in")
            state.add_edge(acc(builder, state, src), None, map_entry, "IN_src", source_memlet)
            state.add_edge(map_entry, "OUT_src", tasklet, "_in", Memlet(data=src, subset=source_indices))
            state.add_edge(tasklet, "_out", map_exit, "IN_dst", Memlet(data=converted, subset=", ".join(iters)))
            state.add_edge(
                map_exit,
                "OUT_dst",
                acc(builder, state, converted),
                None,
                Memlet.from_array(converted, ctx.sdfg.arrays[converted]),
            )
            effective_args[arg_i] = converted
            arg_subsets[arg_i] = ""

    for conn, src, sub in zip(effective_in_conns, effective_args, arg_subsets, strict=False):
        if slab := section_alias_slab(builder, ctx, src):
            src, sub = slab
        src_desc = ctx.sdfg.arrays[src]
        in_memlet = Memlet(f"{src}[{sub}]") if sub else Memlet.from_array(src, src_desc)
        state.add_edge(acc(builder, state, src), None, node, conn, in_memlet)

    # Element-designate dest (res1(1) = dot_product(...)): narrow the output memlet to one
    # element -- a whole-array memlet would fail validation for scalar-output libcalls.
    write_acc = next((ac for ac in n.accesses if ac.is_write), None)
    if target_subset:
        # ``target_subset`` is composed over the destination's CHAIN ROOT (the name in ``n.target``), which can
        # out-rank the innermost designate.  A rank mismatch means the composition and the target name disagree; a
        # rank-deficient memlet would only fail much later at validation, so name both numbers now.
        from dace.subsets import Range

        subset_rank = len(Range.from_string(target_subset))
        if subset_rank != len(tgt_desc.shape):
            raise NotImplementedError(
                f"{n.callee.upper()} destination subset {target_subset!r} has rank {subset_rank} but "
                f"{n.target!r} has rank {len(tgt_desc.shape)}"
            )
    stage = None
    if common_dtype is not None and common_dtype != tgt_desc.dtype:
        # The accumulation happened at the operand kind, so the result must reach the destination's kind the
        # way Fortran does: one conversion on assignment, after the sum is complete.  A conversion transient
        # between the libnode and the destination memlet keeps the wider accumulator intact (feeding the Dot's
        # output straight into a narrower descriptor would round the answer, not the summands).
        stage, _ = ctx.sdfg.add_scalar(f"{n.target}_dot", common_dtype, transient=True, find_new_name=True)
        out_memlet = Memlet.from_array(stage, ctx.sdfg.arrays[stage])
    elif target_subset:
        out_memlet = Memlet(f"{n.target}[{target_subset}]")
    elif write_acc is not None:
        from dace_fortran.builder.access import build_memlet_index

        ix = build_memlet_index(builder, n.target, write_acc, ctx.iter_map)
        out_memlet = Memlet(f"{n.target}[{ix}]")
    else:
        out_memlet = Memlet.from_array(n.target, tgt_desc)
    state.add_edge(node, out_conn, acc(builder, state, stage or n.target), None, out_memlet)
    if stage is not None:
        # Destination memlet as it would have been without the staging; the tasklet body's ``_out = _in`` is
        # the Fortran assignment's kind conversion.
        if target_subset:
            dst_memlet = Memlet(f"{n.target}[{target_subset}]")
        elif write_acc is not None:
            from dace_fortran.builder.access import build_memlet_index

            dst_memlet = Memlet(f"{n.target}[{build_memlet_index(builder, n.target, write_acc, ctx.iter_map)}]")
        else:
            dst_memlet = Memlet.from_array(n.target, tgt_desc)
        convert = state.add_tasklet(f"convert_{n.target}_dot", {"_in"}, {"_out"}, "_out = _in")
        state.add_edge(
            acc(builder, state, stage), None, convert, "_in", Memlet.from_array(stage, ctx.sdfg.arrays[stage])
        )
        state.add_edge(convert, "_out", acc(builder, state, n.target), None, dst_memlet)


# Fortran MPI reduction-op handle name (``use mpi`` integer handle, lower-cased)
# -> the C ``MPI_Op`` token baked into the generated reduction call.  Keyed on
# the exact handle name so ``mpi_maxloc`` maps to ``MPI_MAXLOC`` (not ``MPI_MAX``
# via a stray substring match) and a non-{max,min} op (``mpi_prod`` / the logical
# and bitwise ops / ...) is never silently coerced to ``MPI_SUM``.
MPI_REDUCE_OPS = {
    "mpi_sum": "MPI_SUM",
    "mpi_prod": "MPI_PROD",
    "mpi_max": "MPI_MAX",
    "mpi_min": "MPI_MIN",
    "mpi_land": "MPI_LAND",
    "mpi_lor": "MPI_LOR",
    "mpi_band": "MPI_BAND",
    "mpi_bor": "MPI_BOR",
    "mpi_lxor": "MPI_LXOR",
    "mpi_bxor": "MPI_BXOR",
    "mpi_maxloc": "MPI_MAXLOC",
    "mpi_minloc": "MPI_MINLOC",
}


def resolve_mpi_op(opname: str) -> str:
    """Map a Fortran MPI reduction-op handle name to its C ``MPI_Op`` token.

    ``opname`` is the name the bridge traced for the reduction op argument -- a
    ``use mpi`` runtime handle (``mpi_sum`` / ``mpi_prod`` / ``mpi_maxloc`` /
    ...) keeps its name; a leading ``MPI_`` upper-case spelling is accepted too.
    Raises rather than silently reducing with the wrong operator (the previous
    ``'max' in name`` heuristic mis-mapped ``mpi_maxloc`` -> ``MPI_MAX`` and
    collapsed every other op onto ``MPI_SUM``).

    :raises NotImplementedError: the op name is not a recognised MPI reduction
        op.  This includes the case where the bridge could not recover the op
        identity -- a Fortran ``parameter`` constant folds to an opaque
        ``f__assoc_scalar_N`` temporary and a bare integer literal op has no
        traceable name at all -- so the reduction operator is genuinely unknown
        (a bridge-side limitation; a ``use mpi`` runtime handle keeps its name).
    """
    key = opname.lower()
    if key in MPI_REDUCE_OPS:
        return MPI_REDUCE_OPS[key]
    raise NotImplementedError(
        f"unrecognised MPI reduction op {opname!r}; supported: {', '.join(sorted(MPI_REDUCE_OPS))}. "
        "If this is a folded Fortran `parameter` handle (opaque `f__assoc_scalar_*` name) or a bare "
        "integer-literal op, the operator identity was lost upstream -- pass a `use mpi` runtime handle "
        "so the name survives to the builder."
    )


class QueryTarget(NamedTuple):
    data: str
    symbol: str | None


def query_target(builder: SDFGBuilder, ctx: Ctx, name: str) -> QueryTarget:
    """Pick the data name an ``MPI_Comm_rank`` / ``_size`` / ``_split`` result writes into.

    Normally the Fortran integer itself.  But when that integer goes on to drive a branch
    condition -- ``IF (nranks <= 1) RETURN``, the opening line of every ICON halo exchange --
    the bridge promotes it to an SDFG symbol, and a symbol has no descriptor for a library
    node to write.  Return a transient in that case; :func:`bind_query_symbol` assigns the
    symbol from it once the node has run.

    Returns ``(target_name, symbol_to_bind)``, where the symbol is ``None`` in the plain case.
    """
    if name in ctx.sdfg.arrays or name not in ctx.sdfg.symbols:
        return QueryTarget(name, None)
    backing = f"__{name}_query_{builder.nid()}"
    ctx.sdfg.add_array(backing, [1], dace.int32, transient=True)
    return QueryTarget(backing, name)


def bind_query_symbol(
    builder: SDFGBuilder,
    ctx: Ctx,
    region: ControlFlowRegion,
    backing: str,
    sym: str | None,
    ierr: str | None = None,
) -> None:
    """Assign a promoted query symbol, optionally preserving its previous value when ``ierr`` is nonzero."""
    if sym is None:
        return
    value = f"{backing}[0] if {ierr} == 0 else {sym}" if ierr is not None else f"{backing}[0]"
    nxt = region.add_state(f"post_mpi_query_{builder.nid()}")
    region.add_edge(ctx.cur, nxt, InterstateEdge(assignments={sym: value}))
    ctx.cur = nxt


def emit_mpi(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Lower an MPI call in states of its own: :func:`emit_mpi_op` opens fresh ones, and the statement after the call
    starts another, so no other statement shares an MPI state before simplification.  After it, the
    ``__mpi_order`` token and the wait's buffer connectors carry the ordering."""
    from dace.sdfg.state import SDFGState

    known = set(region.nodes())
    ierr_target: QueryTarget | None = None
    ierr = n.options.get("mpi_ierr") if n.options else None
    if ierr is not None and ierr not in ctx.sdfg.arrays and ierr in ctx.sdfg.symbols:
        ierr_target = query_target(builder, ctx, ierr)
    emit_mpi_op(builder, ctx, n, region, ierr_target)
    if ierr_target is not None:
        bind_query_symbol(builder, ctx, region, ierr_target.data, ierr_target.symbol)
    for state in region.nodes():
        if state not in known and isinstance(state, SDFGState):
            thread_mpi_token(ctx.sdfg, state)
    ctx.new_state(builder, region)


#: Read and written by every MPI library node, in program order: one dependency chain through all MPI calls, so
#: no transformation reorders them (a fused state or a dataflow schedule keeps MPI program order).
MPI_TOKEN = "__mpi_order"


def thread_mpi_token(sdfg: SDFG, state: SDFGState) -> None:
    """Route ``MPI_TOKEN`` through the comm library nodes of ``state`` in dataflow order, on extra connectors the
    comm expansions ignore (they only order the node).  Pointer connectors: no value is read or copied."""
    import dace
    from dace.libraries.comm.nodes.node import CommNode
    from dace.sdfg.utils import dfs_topological_sort

    comm_nodes = [x for x in dfs_topological_sort(state) if isinstance(x, CommNode)]
    if not comm_nodes:
        return
    ptr = dace.pointer(dace.int32)
    if MPI_TOKEN in sdfg.arrays:
        src = state.add_read(MPI_TOKEN)
    else:
        # The first link has no writer before it: seed it so no read of the token is uninitialised.
        sdfg.add_array(MPI_TOKEN, [1], dace.int32, transient=True)
        seed = state.add_tasklet("_mpi_order_init", {}, connectors(["_o"]), "_o = 0")
        src = state.add_access(MPI_TOKEN)
        state.add_edge(seed, "_o", src, None, Memlet(f"{MPI_TOKEN}[0]"))
    for node in comm_nodes:
        node.add_in_connector("_mpi_order_in", ptr)
        node.add_out_connector("_mpi_order_out", ptr)
        state.add_edge(src, None, node, "_mpi_order_in", Memlet(f"{MPI_TOKEN}[0]"))
        src = state.add_access(MPI_TOKEN)
        state.add_edge(node, "_mpi_order_out", src, None, Memlet(f"{MPI_TOKEN}[0]"))


def emit_mpi_op(
    builder: SDFGBuilder,
    ctx: Ctx,
    n: NodeLike,
    region: ControlFlowRegion,
    ierr_target: QueryTarget | None,
) -> None:
    """Lower a recognised Fortran MPI point-to-point call
    (``kind == 'mpicall'``) to a ``dace.libraries.comm`` library node.

    ``n.callee`` / ``n.call_args``:

    * ``mpi_send`` / ``mpi_recv``  -- ``[buffer, partner, tag]``
    * ``mpi_isend`` / ``mpi_irecv`` -- ``[buffer, partner, tag, request]``
    * ``mpi_wait``                 -- ``[request]``
    * ``mpi_waitall``              -- ``[requests]`` (array of requests; count derived)

    ``partner`` is the dest rank for (i)send, the source rank for
    (i)recv.  The explicit Fortran count determines the buffer memlet's
    extent; collectives with per-peer counts pass them as scalar operands.
    The MPI datatype is checked against the buffer descriptor.  The communicator is
    ``MPI_COMM_WORLD`` unless the C++ bridge appended a runtime/user
    communicator, in which case a ``CommF2c`` node turns the Fortran
    ``integer`` handle into the comm library's integer handle, wired to the
    libnode's ``_comm`` connector.
    A non-blocking request lives where Fortran keeps it: in the program's
    ``INTEGER`` request variable (``MPI_Request_c2f`` after Isend/Irecv,
    ``MPI_Request_f2c`` at Wait/Waitall).  Fortran then moves requests as
    plain integers (ICON copies ``out_request`` into ``p_request(p_irequest)``
    and regrows ``p_request``), and ``MPI_Waitall`` waits on the runtime
    count of them.  Statuses are ignored (``MPI_STATUS_IGNORE``).

    Each MPI call is emitted into its **own fresh state** (chained by
    an interstate edge), so program order between side-effecting MPI
    nodes is enforced by state sequencing -- a state is a dataflow
    graph, so two MPI nodes with no connecting memlet placed in one
    state would be order-unspecified (reorder / deadlock risk).
    ``has_side_effects`` (True for every ``CommNode``) only prevents
    DCE, not reordering; the per-statement state orders them before
    simplification, and the ``MPI_TOKEN`` chain (:func:`emit_mpi`) after it.

    :raises NotImplementedError: for an unsupported MPI op.
    """
    import dace

    # Fresh successor state per MPI call -> interstate-edge ordering.  It always gets an in-edge, which binds the
    # runtime counts and offsets the call's memlets use (``bind_symbol``).
    if ctx.cur is None:
        ctx.new_state(builder, region)
    ctx.new_state(builder, region)
    state = ctx.cur
    assert state is not None

    # Bridge-recovered request slot / Waitall count / element-actual start and count.
    _opts = dict(n.options) if n.options else {}
    if ierr_target is not None:
        _opts["mpi_ierr"] = ierr_target.data
    mpi_env = {"dace.libraries.comm.environments.mpi.MPI"}

    def req_memlet(req: str, slot: str = "1") -> Memlet:
        """The Fortran ``INTEGER`` request handle ``req``, or element ``req(slot)`` of a request array."""
        if isinstance(ctx.sdfg.arrays[req], dace.data.Scalar):
            return Memlet(data=req, subset="0")
        return Memlet(f"{req}[({slot}) - 1]")

    def store_request(node: Node, req: str, slot: str) -> None:
        """Store a successful C request and the actual ``ierr`` through one fan-out-free conversion tasklet."""
        handle, _ = ctx.sdfg.add_array(
            f"__mpireq_{builder.nid()}", [1], dace.dtypes.opaque("MPI_Request"), transient=True, find_new_name=True
        )
        h = state.add_access(handle)
        state.add_edge(node, "_request", h, None, Memlet(f"{handle}[0]"))
        c2f = state.add_tasklet(
            f"_mpi_req_c2f_{builder.nid()}",
            {"_r": dace.dtypes.opaque("MPI_Request"), "_ierr": dace.int32},
            {"_f": dace.pointer(ctx.sdfg.arrays[req].dtype), "_ierr_out": dace.int32},
            "_ierr_out = _ierr; if (_ierr == MPI_SUCCESS) _f[0] = MPI_Request_c2f(_r);",
            language=dace.dtypes.Language.CPP,
        )
        c2f.environments = set(mpi_env)
        state.add_edge(h, None, c2f, "_r", Memlet(f"{handle}[0]"))
        if "_ierr" not in node.out_connectors:
            node.add_out_connector("_ierr", dace.int32)
        ierr_data = f"_mpi_ierr_{builder.nid()}"
        ctx.sdfg.add_scalar(ierr_data, dace.int32, transient=True)
        state.add_edge(node, "_ierr", state.add_write(ierr_data), None, Memlet(data=ierr_data, subset="0"))
        state.add_edge(state.add_read(ierr_data), None, c2f, "_ierr", Memlet(data=ierr_data, subset="0"))
        state.add_edge(c2f, "_f", state.add_write(req), None, req_memlet(req, bind_symbol("__mpi_slot", slot)))
        ierr = _opts.get("mpi_ierr")
        if ierr is None:
            raise RuntimeError(f"MPI {n.callee}: cannot resolve the ierr argument")
        state.add_edge(
            c2f,
            "_ierr_out",
            state.add_write(ierr),
            None,
            Memlet(data=ierr, subset=_opts.get("mpi_ierr_subset", "0")),
        )

    def bind_symbol(prefix: str, expr: str) -> str:
        """``expr`` as a memlet bound: itself when an integer literal, else a fresh symbol assigned on the edge into
        this state (it may read data, which a memlet cannot)."""
        if "?" in expr:
            raise RuntimeError(f"MPI {n.callee}: unlowered '?' in bound expression {expr!r} (bridge gave up upstream)")
        value = dace.symbolic.pystr_to_symbolic(expr)
        if value.is_Integer:
            return str(int(str(value)))
        sym = f"{prefix}_{builder.nid()}"
        (edge,) = region.in_edges(state)
        edge.data.assignments[sym] = expr
        return sym

    def inflight_buffers() -> list[str]:
        """Buffers of every ``Isend`` / ``Irecv`` emitted before this wait: MPI may own them until it completes.
        The request flows through wrapper out-arguments and copies (ICON ``p_isend`` -> ``p_request(i)``), so
        matching it is unreliable; holding every earlier post only extends lifetimes.  Later posts stay out: a
        hold before a buffer's first access would move its allocation ahead of its size symbols."""
        from dace.libraries.comm.nodes.irecv import Irecv
        from dace.libraries.comm.nodes.isend import Isend

        buffers: list[str] = []
        # ``SDFG.states()`` already recurses through loop and conditional regions.
        for st in ctx.sdfg.states():
            for post in st.nodes():
                if isinstance(post, Isend):
                    edges = list(st.in_edges_by_connector(post, "_buffer"))
                elif isinstance(post, Irecv):
                    edges = list(st.out_edges_by_connector(post, "_buffer"))
                else:
                    continue
                for e in edges:
                    data = e.data.data
                    if isinstance(data, str) and data not in buffers:
                        buffers.append(data)
        return buffers

    def hold_buffers(wait: Node, buffers: list[str]) -> None:
        """Route ``buffers`` through ``wait`` on ordering connectors (ignored by its expansion): their allocation
        outlives the wait, and a reader of a received buffer follows it even when states are fused."""
        for k, b in enumerate(buffers):
            ptr = dace.pointer(ctx.sdfg.arrays[b].dtype)
            wait.add_in_connector(f"_in_buffer{k}", ptr)
            wait.add_out_connector(f"_out_buffer{k}", ptr)
            whole = Memlet.from_array(b, ctx.sdfg.arrays[b])
            state.add_edge(state.add_read(b), None, wait, f"_in_buffer{k}", copy.deepcopy(whole))
            state.add_edge(wait, f"_out_buffer{k}", state.add_write(b), None, whole)

    def status_memlet(status: str) -> Memlet:
        from dace.libraries.comm.utils import is_access_contiguous

        subset = _opts.get("mpi_status_subset", "")
        descriptor = ctx.sdfg.arrays[status]
        element = _opts.get("mpi_status_element", "")
        if element:
            coordinates = [coordinate.strip() for coordinate in element.split(",")]
            if len(coordinates) != len(descriptor.shape):
                raise NotImplementedError("MPI status element rank differs from its array descriptor")
            if len(coordinates) == 1:
                subset = f"{coordinates[0]}:{descriptor.shape[0]}"
            elif len(coordinates) == 2:
                first = dace.symbolic.pystr_to_symbolic(coordinates[0])
                if first != 0:
                    raise NotImplementedError("MPI status element sections crossing array columns are unsupported")
                subset = f"0:{descriptor.shape[0]}, {coordinates[1]}:{descriptor.shape[1]}"
            else:
                raise NotImplementedError("MPI statuses must be a vector or a two-dimensional array")
        memlet = Memlet(f"{status}[{subset}]") if subset else whole_memlet(ctx, status)
        if descriptor.dtype != dace.int32:
            raise NotImplementedError("MPI status arrays must use default 32-bit INTEGER elements")
        if not is_access_contiguous(memlet, descriptor):
            raise NotImplementedError("MPI status sections must be contiguous")
        if not isinstance(memlet.subset, dace.subsets.Range) or not isinstance(descriptor, dace.data.Array):
            raise NotImplementedError(
                f"MPI {n.callee} status {status!r} must be an ordinary INTEGER array with a range section; "
                f"got {type(descriptor).__name__}, subset={subset!r}, element={element!r}"
            )
        first = dace.subsets.Range([memlet.subset[0]])
        rows = descriptor.shape[0]
        if len(descriptor.shape) > 1 and (
            first.min_element()[0] != 0
            or first[0][2] != 1
            or dace.symbolic.simplify(cast(Any, first.num_elements_exact()) - rows) != 0
        ):
            raise NotImplementedError("MPI status sections must contain every row of a status")
        if len(descriptor.shape) > 2:
            raise NotImplementedError("MPI statuses must be a vector or a two-dimensional array")
        return memlet

    def wait_on(req: str, first: str, count: str, waitall: bool) -> None:
        """Complete ``count`` handles in ``req[first : first + count]`` and copy MPI's resulting handles back."""
        from dace_fortran.libraries.mpi import FortranWait, FortranWaitall

        if "?" in first or "?" in count:
            raise RuntimeError(f"MPI wait: unlowered '?' in request range [{first}:{first} + {count}]")
        if waitall and count == "0":
            zero = state.add_tasklet(
                "_mpi_waitall_success",
                {},
                {"_ierr": dace.int32},
                "_ierr = MPI_SUCCESS;",
                language=dace.dtypes.Language.CPP,
            )
            zero.environments = set(mpi_env)
            wire_ierr(zero)
            return
        dtype = ctx.sdfg.arrays[req].dtype
        scalar = isinstance(ctx.sdfg.arrays[req], dace.data.Scalar)
        handles = Memlet(data=req, subset="0") if scalar else Memlet(f"{req}[{first}:{first} + {count}]")
        staged, _ = ctx.sdfg.add_array(
            f"_mpireq_{req}",
            [dace.symbolic.pystr_to_symbolic(f"Max(0, {count})")],
            dace.dtypes.opaque("MPI_Request"),
            transient=True,
            find_new_name=True,
            lifetime=dace.dtypes.AllocationLifetime.SDFG,
        )
        f2c = state.add_tasklet(
            f"_mpi_req_f2c_{builder.nid()}",
            {"_f": dace.pointer(dtype)},
            {"_r": dace.pointer(dace.dtypes.opaque("MPI_Request"))},
            f"for (int __i = 0; __i < int({count}); ++__i) _r[__i] = MPI_Request_f2c(_f[__i]);",
            language=dace.dtypes.Language.CPP,
        )
        f2c.environments = set(mpi_env)
        state.add_edge(state.add_read(req), None, f2c, "_f", handles)
        staged_node = state.add_access(staged)
        state.add_edge(f2c, "_r", staged_node, None, Memlet.from_array(staged, ctx.sdfg.arrays[staged]))
        node = FortranWaitall(f"_mpi_waitall_{builder.nid()}") if waitall else FortranWait(f"_mpi_wait_{builder.nid()}")
        node.in_connectors = {
            c: (dace.pointer(dace.dtypes.opaque("MPI_Request")) if c == "_request" else t)
            for c, t in node.in_connectors.items()
        }
        state.add_node(node)
        state.add_edge(staged_node, None, node, "_request", Memlet.from_array(staged, ctx.sdfg.arrays[staged]))
        if waitall:
            count_data = mpi_count_operand("mpi_req_count", "nreq")
            state.add_edge(
                acc(builder, state, count_data),
                None,
                node,
                "_count",
                Memlet.from_array(count_data, ctx.sdfg.arrays[count_data]),
            )
        hold_buffers(node, inflight_buffers())
        wire_ierr(node)
        status = _opts.get("mpi_status")
        if status is not None:
            node.add_out_connector("_status", dace.pointer(dace.int32))
            state.add_edge(node, "_status", state.add_write(status), None, status_memlet(status))
        if not waitall:
            # status ignored (MPI_STATUS_IGNORE) -> write-only scratch.
            for conn in ("_stat_tag", "_stat_source"):
                sname = f"_mpistat{conn}_{builder.nid()}"
                ctx.sdfg.add_array(sname, [1], dace.int32, transient=True)
                state.add_memlet_path(
                    node, acc(builder, state, sname), src_conn=conn, memlet=Memlet.simple(sname, "0:1", num_accesses=1)
                )
        # MPI leaves handles untouched on call-setup errors and updates completed handles even when the operation
        # itself returns an error. Round-tripping their post-call values therefore preserves both cases.
        done = ctx.new_state(builder, region)
        assert done is not None
        c_handles: dict[str, dtypes.typeclass] = {"_r": dace.pointer(dace.dtypes.opaque("MPI_Request"))}
        fortran_handles: dict[str, dtypes.typeclass] = {"_f": dace.pointer(dtype)}
        c2f = done.add_tasklet(
            f"_mpi_req_c2f_{builder.nid()}",
            c_handles,
            fortran_handles,
            f"for (int __i = 0; __i < int({count}); ++__i) _f[__i] = MPI_Request_c2f(_r[__i]);",
            language=dace.dtypes.Language.CPP,
        )
        c2f.environments = set(mpi_env)
        done.add_edge(done.add_read(staged), None, c2f, "_r", Memlet.from_array(staged, ctx.sdfg.arrays[staged]))
        done.add_edge(c2f, "_f", done.add_write(req), None, copy.deepcopy(handles))

    # ``call_arg_subsets`` is parallel to ``call_args`` (same convention as
    # ``emit_libcall``): an empty entry marshals the whole array; a non-empty
    # DaCe-0-based subset (e.g. ``"3:7"`` for a Fortran ``buf(4:7)`` section, or
    # ``"0:4"`` for an explicit ``count=4``) marshals only that slice.  A sliced
    # / offset collective buffer then starts at the right element and the
    # library node derives the true ``count`` from the memlet
    # (``subset.size_exact()``) instead of collapsing onto element 0.  The
    # ``buildMpiCallNode`` preserves explicit counts and section starts; an
    # empty entry is valid only for operands whose whole descriptor is the actual.
    _subsets = list(n.call_arg_subsets) if n.call_arg_subsets else []
    output_subset = _subsets[0] if _subsets and _subsets[0] else "0"

    pending_guards: list[tuple[str, str, str]] = []

    def queue_guard(condition: str, data: str, message: str) -> None:
        pending_guards.append((condition, data, message))

    def mpi_count_expr(option: str) -> str:
        """The explicit count expression, including selection from an integer-array actual."""
        value = _opts[option]
        subset = _opts.get(option + "_subset", "")
        return f"{value}[{subset}]" if subset else value

    def _buf_memlet(name: str, idx: int, count_option: str = "") -> Memlet:
        """Memlet for an MPI operand, with section starts and explicit counts kept distinct."""
        sub = _subsets[idx] if idx < len(_subsets) else ""
        if idx == 0 and "mpi_buf_start" in _opts:
            return Memlet(f"{name}[{element_actual_subset(name)}]")
        if sub:
            memlet = Memlet(f"{name}[{sub}]")
            # DaCe parses both scalar indices and one-element sections as Range. Only the former omits ':' in the
            # bridge subset; expanding an explicit one-element section by count would incorrectly admit overflow.
            if ":" not in sub:
                return Memlet(f"{name}[{element_actual_subset(name, sub, count_option)}]")
            if count_option:
                count = mpi_count_expr(count_option)
                bound = bind_symbol("__mpi_count", count)
                subset = cast(dace.subsets.Range, memlet.subset)
                if len(ctx.sdfg.arrays[name].shape) == 1:
                    begin = subset.min_element()[0]
                    stride = subset[0][2]
                    stop = f"{begin} + ({bound}) * ({stride})"
                    return Memlet(data=name, subset=f"{begin}:{stop}:{stride}")
                extent = math.prod(subset.size())
                difference = dace.symbolic.simplify(cast(Any, extent) - dace.symbolic.pystr_to_symbolic(bound))
                if difference != 0:
                    if cast(Any, difference).is_Number:
                        raise NotImplementedError(
                            f"MPI {n.callee}: explicit count {count} differs from section extent {extent}"
                        )
                    # The pack/unpack transient spans the whole section, so MPI may move at most that many
                    # elements; a smaller explicit count (including zero) is legal and just limits the transfer.
                    queue_guard(
                        f"({{value}}) >= 0 && ({{value}}) <= ({extent})",
                        bound,
                        f"MPI {n.callee}: explicit count exceeds the buffer section extent",
                    )
            return memlet
        descriptor = ctx.sdfg.arrays[name]
        if count_option:
            count = mpi_count_expr(count_option)
            bound = bind_symbol("__mpi_count", count)
            if isinstance(descriptor, dace.data.Scalar) or descriptor.shape == (1,):
                bound_sym = cast(Any, dace.symbolic.pystr_to_symbolic(bound))
                difference = dace.symbolic.simplify(bound_sym * (bound_sym - 1))
                if difference != 0:
                    if cast(Any, difference).is_Number:
                        raise NotImplementedError(f"MPI {n.callee}: a scalar buffer has count 0 or 1")
                    # A negative count is an MPI error (MPI_ERR_COUNT via ierr), not a guard failure:
                    # only a count above the scalar extent can overrun the buffer.
                    queue_guard(
                        "({value}) <= 1",
                        bound,
                        f"MPI {n.callee}: explicit count exceeds the scalar buffer extent",
                    )
                if not isinstance(descriptor, dace.data.Scalar):
                    return Memlet(data=name, subset="0:1" if bound_sym == 0 else f"0:{bound}")
            elif len(descriptor.shape) == 1:
                return Memlet(data=name, subset=f"0:{bound}")
            else:
                extent = math.prod(descriptor.shape)
                difference = dace.symbolic.simplify(
                    cast(Any, dace.symbolic.pystr_to_symbolic(extent)) - dace.symbolic.pystr_to_symbolic(bound)
                )
                if difference != 0:
                    if cast(Any, difference).is_Number:
                        raise NotImplementedError(
                            f"MPI {n.callee}: partial multidimensional buffers require an explicit representable section"
                        )
                    queue_guard(
                        f"({{value}}) >= 0 && ({{value}}) <= ({extent})",
                        bound,
                        f"MPI {n.callee}: explicit count exceeds the buffer extent",
                    )
        return Memlet.from_array(name, descriptor)

    def element_actual_subset(name: str, coordinates: str | None = None, count_option: str = "mpi_count") -> str:
        """The subset an element actual ``buf(i, j)`` passes by sequence association from that element on.

        With an explicit element count, the start must sit at the lower bound of every dimension but the last and the
        count must comprise whole leading slabs (enough for ICON's ``recv_buf(1, irs)``). Collective calls whose count
        is per peer, or whose receive count applies only at the root, keep the remaining last-dimension storage instead
        of mistaking a per-peer count for the total buffer extent.
        """
        starts = [x.strip() for x in (coordinates or _opts["mpi_buf_start"]).split(",")]
        shape = ctx.sdfg.arrays[name].shape
        if len(starts) != len(shape):
            raise NotImplementedError(f"MPI buffer {name}: {len(starts)} indices for a rank-{len(shape)} array")
        for dim, start in enumerate(starts[:-1]):
            if dace.symbolic.pystr_to_symbolic(start) != 0:
                raise NotImplementedError(f"MPI buffer {name}: element actual starts at {start} in dimension {dim}")
        start_sym = bind_symbol("__mpi_start", starts[-1])
        slab = " * ".join(f"({d})" for d in shape[:-1]) or "1"
        leading = [f"0:{d}" for d in shape[:-1]]
        if not count_option:
            return ", ".join([*leading, f"{start_sym}:{shape[-1]}"])
        count_sym = bind_symbol("__mpi_count", mpi_count_expr(count_option))
        # Max: an empty slab (``ndim2tot = 0``) has count 0, and int_ceil(0, 0) would be NaN.
        count_expr = dace.symbolic.pystr_to_symbolic(mpi_count_expr(count_option))
        slab_expr = dace.symbolic.pystr_to_symbolic(slab)
        remainder = dace.symbolic.simplify(cast(Any, count_expr) % slab_expr) if slab_expr != 0 else count_expr
        if remainder != 0:
            if cast(Any, remainder).is_Number:
                raise NotImplementedError(
                    f"MPI {n.callee}: count {_opts[count_option]} is not a whole number of leading slabs of size {slab}"
                )
            queue_guard(
                f"({{value}}) % Max(1, ({slab})) == 0",
                count_sym,
                f"MPI {n.callee}: sequence-association count is not a whole number of leading slabs",
            )
        return ", ".join([*leading, f"{start_sym}:{start_sym} + int_ceil({count_sym}, Max(1, {slab}))"])

    def mpi_literal_scalar(value: str, prefix: str) -> str:
        """Materialise an integer-literal MPI operand (tag, partner, root) as a scalar, like the abort-code path."""
        if "?" in value:
            raise RuntimeError(f"MPI {n.callee}: unlowered '?' literal {value!r}")
        try:
            lit_value = int(value)
        except ValueError:
            raise RuntimeError(f"MPI {n.callee}: non-integer literal operand {value!r}") from None
        ename = f"_mpi_{prefix}_{builder.nid()}"
        ctx.sdfg.add_scalar(ename, dace.int32, transient=True)
        seed = state.add_tasklet(f"_mpi_{prefix}_t_{builder.nid()}", {}, {"_c": None}, f"_c = {lit_value}")
        ew = acc(builder, state, ename)
        state.add_edge(seed, "_c", ew, None, Memlet(f"{ename}[0]"))
        return ename

    def mpi_c_constant_scalar(constant: str, prefix: str) -> str:
        ename = f"_mpi_{prefix}_{builder.nid()}"
        ctx.sdfg.add_scalar(ename, dace.int32, transient=True)
        seed = state.add_tasklet(
            f"_mpi_{prefix}_t_{builder.nid()}",
            {},
            {"_c": None},
            f"_c = {constant};",
            language=dace.dtypes.Language.CPP,
        )
        seed.environments = set(mpi_env)
        state.add_edge(seed, "_c", acc(builder, state, ename), None, Memlet(f"{ename}[0]"))
        return ename

    def convert_runtime_int(name: str, what: str) -> str:
        source = rank_operand(name)
        idx = 1 if what in ("src", "dest") else 2
        if what == "root":
            idx = {"mpi_bcast": 1, "mpi_gather": 2, "mpi_reduce": 3}[n.callee]
        check_scalar_memlet(source, idx, what)
        desc = ctx.sdfg.arrays[source]
        converted = f"_mpi_{what}_c_{builder.nid()}"
        ctx.sdfg.add_scalar(converted, dace.int32, transient=True)
        if what == "src":
            code = """
#ifdef OPEN_MPI
                if (_f == -1) _c = MPI_ANY_SOURCE;
                else if (_f == -2) _c = MPI_PROC_NULL;
                else if (_f < 0) throw std::runtime_error("MPI: invalid source rank");
                else _c = _f;
#elif defined(MPICH)
                if (_f == -2) _c = MPI_ANY_SOURCE;
                else if (_f == -1) _c = MPI_PROC_NULL;
                else if (_f < 0) throw std::runtime_error("MPI: invalid source rank");
                else _c = _f;
#else
                if (_f < 0) throw std::runtime_error("MPI: unsupported negative Fortran source rank");
                else _c = _f;
#endif
                """
        elif what == "dest":
            code = """
#ifdef OPEN_MPI
                if (_f == -2) _c = MPI_PROC_NULL;
                else if (_f < 0) throw std::runtime_error("MPI: invalid destination rank");
                else _c = _f;
#elif defined(MPICH)
                if (_f == -1) _c = MPI_PROC_NULL;
                else if (_f < 0) throw std::runtime_error("MPI: invalid destination rank");
                else _c = _f;
#else
                if (_f < 0) throw std::runtime_error("MPI: unsupported negative Fortran destination rank");
                else _c = _f;
#endif
                """
        elif what == "root":
            code = """
#ifdef OPEN_MPI
                if (_f == -4) _c = MPI_ROOT;
                else if (_f == -2) _c = MPI_PROC_NULL;
                else if (_f < 0) throw std::runtime_error("MPI: invalid root");
                else _c = _f;
#elif defined(MPICH)
                if (_f == -3) _c = MPI_ROOT;
                else if (_f == -1) _c = MPI_PROC_NULL;
                else if (_f < 0) throw std::runtime_error("MPI: invalid root");
                else _c = _f;
#else
                if (_f < 0) throw std::runtime_error("MPI: unsupported negative Fortran root");
                else _c = _f;
#endif
                """
        else:
            wildcard = (
                "if (_f == -1) _c = MPI_ANY_TAG;\n                else "
                if n.callee in ("mpi_recv", "mpi_irecv")
                else ""
            )
            code = f"""
                {wildcard}if (_f < 0) throw std::runtime_error("MPI: invalid tag");
                else _c = _f;
                """
        convert = state.add_tasklet(
            f"_mpi_{what}_c2c_{builder.nid()}",
            {"_f": desc.dtype},
            {"_c": None},
            code,
            language=dace.dtypes.Language.CPP,
        )
        convert.environments = set(mpi_env)
        state.add_edge(acc(builder, state, source), None, convert, "_f", _buf_memlet(source, idx))
        state.add_edge(convert, "_c", acc(builder, state, converted), None, Memlet(f"{converted}[0]"))
        _subsets[idx] = ""
        return converted

    def mpi_int_operand(name: str, lit: str, what: str) -> str:
        """Data name for an MPI integer operand, including runtime Fortran wildcard conversion."""
        if name:
            key = name.lower()
            constants = {
                "mpi_any_source": "MPI_ANY_SOURCE",
                "mpi_proc_null": "MPI_PROC_NULL",
                "mpi_any_tag": "MPI_ANY_TAG",
                "mpi_root": "MPI_ROOT",
            }
            if key in constants:
                valid = (
                    (key == "mpi_any_source" and what == "src")
                    or (key == "mpi_proc_null" and what in ("src", "dest", "root"))
                    or (key == "mpi_root" and what == "root")
                    or (key == "mpi_any_tag" and what == "tag" and n.callee in ("mpi_recv", "mpi_irecv"))
                )
                if not valid:
                    raise NotImplementedError(f"MPI {n.callee}: {key} is not a valid {what} argument")
                return mpi_c_constant_scalar(constants[key], what)
            if what in ("src", "dest", "tag", "root"):
                return convert_runtime_int(name, what)
            return rank_operand(name)
        if lit:
            try:
                lit_int = int(lit)
            except ValueError:
                raise NotImplementedError(
                    f"MPI {n.callee} {what}: symbolic expression {lit!r} has no scalar to stage; "
                    "pass a variable or integer literal"
                ) from None
            if lit_int < 0 and what != "errorcode":
                valid_wildcard = what == "tag" and lit_int == -1 and n.callee in ("mpi_recv", "mpi_irecv")
                if (
                    (what == "tag" and not valid_wildcard)
                    or (what in ("src", "dest") and lit_int < -2)
                    or (what == "root" and lit_int < -4)
                ):
                    raise NotImplementedError(f"MPI {n.callee}: invalid literal {what} {lit_int}")
                operand = mpi_literal_scalar(str(lit_int), what)
                return convert_runtime_int(operand, what)
            return mpi_literal_scalar(str(lit_int), what)
        raise RuntimeError(f"MPI {n.callee}: cannot resolve the {what} argument (no name or literal)")

    def rank_operand(name: str) -> str:
        """Stage a symbolic scalar so a library node can read it through a data connector."""
        if name in ctx.sdfg.arrays:
            return name
        staged, _ = ctx.sdfg.add_array(f"__{name}_stage", [1], dace.int32, transient=True, find_new_name=True)
        stage = state.add_tasklet(f"stage_{staged}", {}, {"_o_out": None}, f"_o_out = {name}")
        state.add_edge(stage, "_o_out", acc(builder, state, staged), None, Memlet(f"{staged}[0]"))
        return staged

    def mpi_count_operand(option: str, prefix: str) -> str:
        """A literal, scalar data container, or computed runtime count as a scalar data container."""
        value = mpi_count_expr(option)
        if value in ctx.sdfg.arrays:
            return value
        bound = bind_symbol(f"__mpi_{prefix}", value)
        try:
            int(bound)
        except ValueError:
            return rank_operand(bound)
        return mpi_literal_scalar(bound, prefix)

    def scalar_buffer_count(*buffers: str) -> str | None:
        if not any(
            isinstance(ctx.sdfg.arrays[buffer], dace.data.Scalar) or ctx.sdfg.arrays[buffer].shape == (1,)
            for buffer in buffers
        ):
            return None
        return mpi_count_operand("mpi_count", "count")

    def wire_count(node: Node, count: str) -> None:
        node.add_in_connector("_count", dace.int32)
        state.add_edge(acc(builder, state, count), None, node, "_count", whole_memlet(ctx, count))

    def apply_guards(node: Node) -> None:
        """Make runtime semantic checks dependencies of the MPI operation they protect."""
        for condition, data, message in pending_guards:
            if "?" in data:
                raise NotImplementedError(f"MPI {n.callee}: unresolved runtime operand {data!r}")
            source = rank_operand(data)
            desc = ctx.sdfg.arrays[source]
            try:
                total = int(cast(Any, desc.total_size))
            except (TypeError, ValueError) as exc:
                raise NotImplementedError(f"MPI {n.callee}: non-scalar runtime operand {data!r}") from exc
            if total != 1:
                raise NotImplementedError(f"MPI {n.callee}: non-scalar runtime operand {data!r}")
            guard = state.add_tasklet(
                f"_mpi_guard_{builder.nid()}",
                {"_value": desc.dtype},
                {"_ok": dace.int32},
                f'if (!({condition.replace("{value}", "_value")})) throw std::runtime_error("{message}");\n_ok = 0;',
                language=dace.dtypes.Language.CPP,
            )
            state.add_edge(acc(builder, state, source), None, guard, "_value", whole_memlet(ctx, source))
            guard.environments = set(mpi_env)
            checked = f"_mpi_guard_value_{builder.nid()}"
            ctx.sdfg.add_scalar(checked, dace.int32, transient=True)
            state.add_edge(guard, "_ok", state.add_write(checked), None, Memlet(data=checked, subset="0"))
            connector = f"_guard{len(node.in_connectors)}_{builder.nid()}"
            node.add_in_connector(connector, dace.int32)
            state.add_edge(state.add_read(checked), None, node, connector, Memlet(data=checked, subset="0"))

    def validate_datatype(node: Node, option: str, buffer: str) -> None:
        """Prove the explicit Fortran datatype matches the element type used by the library expansion."""
        name = _opts.get(option, "")
        if not name:
            return
        key = name.lower()
        dtype = ctx.sdfg.arrays[buffer].dtype
        if key in MPI_ELEMENT_DTYPES:
            expected_dtype = MPI_ELEMENT_DTYPES[key]
            if dtype != expected_dtype:
                raise NotImplementedError(f"MPI {n.callee}: {key} does not match the {dtype} buffer descriptor")
            return
        if key in {"mpi_byte", "mpi_packed", "mpi_lb", "mpi_ub"} or key.startswith("mpi_type"):
            raise NotImplementedError(f"MPI {n.callee}: {key.upper()} datatypes are unsupported")
        if name not in ctx.sdfg.arrays:
            raise NotImplementedError(f"MPI {n.callee}: cannot resolve datatype operand {name!r}")
        from dace.libraries.comm.utils import MPI_DDT

        # C/Fortran spellings and MPI_Type_match_size results can be distinct handles for one elementary type.
        equivalent_types = {
            dace.float64: ("MPI_DOUBLE", "MPI_DOUBLE_PRECISION", "MPI_REAL8"),
            dace.float32: ("MPI_FLOAT", "MPI_REAL", "MPI_REAL4"),
            dace.int32: ("MPI_INT", "MPI_INTEGER", "MPI_INTEGER4"),
            dace.int64: ("MPI_LONG_LONG", "MPI_INTEGER8"),
        }
        candidates = equivalent_types.get(dtype.base_type, (MPI_DDT(dtype.base_type),))
        actual = "MPI_Type_f2c((MPI_Fint){value})"
        comparison = " || ".join(f"{actual} == {candidate}" for candidate in candidates)
        queue_guard(
            comparison,
            name,
            f"MPI {n.callee}: datatype does not match buffer element type {dtype}",
        )

    def check_scalar_memlet(name: str, idx: int, what: str) -> None:
        """Refuse a whole-array fallback for a scalar MPI operand (partner/tag/root): it would read the whole array
        instead of one element."""
        sub = _subsets[idx] if idx < len(_subsets) else ""
        if sub:
            return
        desc = ctx.sdfg.arrays[name]
        if isinstance(desc, dace.data.Scalar):
            return
        try:
            total = int(cast(Any, desc.total_size))
        except (TypeError, ValueError):
            total = -1
        if total == 1:
            return
        raise NotImplementedError(f"MPI {n.callee} {what}: cannot render element of {name!r}; pass a scalar")

    def _trailing_comm(operands: int) -> str | None:
        """The user communicator the bridge appends after the call's ``operands`` fixed arguments, or ``None`` for
        the default ``MPI_COMM_WORLD``."""
        return n.call_args[operands] if len(n.call_args) > operands else None

    def _wire_user_comm(node: Node, comm: str | None) -> None:
        """Thread an optional user communicator into an MPI node via its ``_comm``
        input connector, which takes the communicator's integer handle.

        The Fortran ``INTEGER`` communicator handle ``comm`` is converted by a
        ``CommF2c`` dataflow node (``MPI_Comm_f2c``) into the handle (``_handle``)
        DaCe's comm library passes around; it is WRITTEN into an int64 transient
        and READ by ``node``'s ``_comm`` connector.  The communicator is thus a
        first-class value that flows through the graph -- no Cartesian
        ``MPI_Cart_create``, no dropped scalar, and multiple distinct communicators
        are supported naturally.  Comm nodes resolve ``_comm`` ahead of ``_grid``
        (see ``mpi_communicator``).  No-op for the default ``MPI_COMM_WORLD``
        (``comm`` is ``None``)."""
        if comm is None:
            return
        from dace.libraries.comm.nodes.comm_f2c import CommF2c

        sd = ctx.sdfg
        cname = f"__mpicomm_{builder.nid()}"
        sd.add_scalar(cname, dace.int64, transient=True)
        f2c = CommF2c(f"_mpi_commf2c_{builder.nid()}")
        state.add_node(f2c)
        comm_subset = _opts.get("mpi_comm_subset", "0")
        state.add_edge(acc(builder, state, comm), None, f2c, "_fcomm", Memlet(data=comm, subset=comm_subset))
        cw = state.add_access(cname)
        state.add_edge(f2c, "_handle", cw, None, Memlet(data=cname, subset="0"))
        node.add_in_connector("_comm", dace.int64)
        state.add_edge(cw, None, node, "_comm", Memlet(data=cname, subset="0"))

    def wire_ierr(node: Node) -> None:
        """Connect the C return code to the trailing Fortran error actual."""
        ierr = _opts.get("mpi_ierr")
        if ierr is None:
            raise RuntimeError(f"MPI {n.callee}: cannot resolve the ierr argument")
        if "_ierr" not in node.out_connectors:
            node.add_out_connector("_ierr", dace.int32)
        subset = _opts.get("mpi_ierr_subset", "0")
        state.add_edge(node, "_ierr", state.add_write(ierr), None, Memlet(data=ierr, subset=subset))

    node: LibraryNode  # each MPI branch below binds its own library-node class
    if n.callee == "mpi_wait":
        (req,) = n.call_args
        wait_on(req, f"({bind_symbol('__mpi_slot', _opts.get('mpi_req_slot', '1'))}) - 1", "1", waitall=False)
        return

    if n.callee == "mpi_waitall":
        (req,) = n.call_args
        count = bind_symbol("__mpi_nreq", mpi_count_expr("mpi_req_count"))
        wait_on(req, _opts.get("mpi_req_first", "0"), count, waitall=True)
        return

    if n.callee == "mpi_alltoall":
        sendbuf = n.call_args[0]
        recvbuf = n.call_args[1]
        if "mpi_sendcount" in _opts:
            # Counts are per peer, not inferred by dividing the total buffer extents.
            from dace_fortran.libraries.mpi import FortranAlltoall

            sendcount = mpi_count_operand("mpi_sendcount", "sendcount")
            recvcount = mpi_count_operand("mpi_recvcount", "recvcount")
            node = FortranAlltoall(f"_mpi_alltoall_{builder.nid()}")
            state.add_node(node)
            state.add_edge(state.add_read(sendbuf), None, node, "_inbuffer", _buf_memlet(sendbuf, 0))
            state.add_edge(node, "_outbuffer", state.add_write(recvbuf), None, _buf_memlet(recvbuf, 1))
            for connector, count in (("_sendcount", sendcount), ("_recvcount", recvcount)):
                state.add_edge(
                    acc(builder, state, count), None, node, connector, Memlet.from_array(count, ctx.sdfg.arrays[count])
                )
            validate_datatype(node, "mpi_sendtype", sendbuf)
            validate_datatype(node, "mpi_recvtype", recvbuf)
            apply_guards(node)
            wire_ierr(node)
        else:
            # A synthesised QE pencil scatter carries no explicit counts or ierr; the plain node
            # derives the per-peer count from the buffer memlets, as before.
            from dace.libraries.comm.nodes.alltoall import Alltoall

            node = Alltoall(f"_mpi_alltoall_{builder.nid()}")
            state.add_node(node)
            state.add_edge(state.add_read(sendbuf), None, node, "_inbuffer", _buf_memlet(sendbuf, 0))
            state.add_edge(node, "_outbuffer", state.add_write(recvbuf), None, _buf_memlet(recvbuf, 1))
        _wire_user_comm(node, _trailing_comm(operands=2))
        return

    if n.callee == "mpi_barrier":
        # ``call_args``: [] or [comm].  Pure synchronisation, no data buffers --
        # the node carries side effects so it is not pruned.
        from dace_fortran.libraries.mpi import FortranBarrier

        node = FortranBarrier(f"_mpi_barrier_{builder.nid()}")
        state.add_node(node)
        wire_ierr(node)
        _wire_user_comm(node, n.call_args[0] if n.call_args else None)
        return

    if n.callee == "mpi_allreduce":
        # ``call_args``: [sendbuf, recvbuf, op] + optional comm.  ``op`` is the
        # Fortran reduction-op handle name (``mpi_sum`` / ``mpi_prod`` /
        # ``mpi_maxloc`` / ...); ``resolve_mpi_op`` maps it to the exact
        # ``MPI_Op`` and raises on an unrecognised / identity-lost op instead of
        # silently reducing with ``MPI_SUM``.
        from dace_fortran.libraries.mpi import FortranAllreduce

        sendbuf, recvbuf, opname = n.call_args[0], n.call_args[1], n.call_args[2]
        op = resolve_mpi_op(opname)
        if op in ("MPI_MAXLOC", "MPI_MINLOC"):
            raise NotImplementedError(
                f"MPI {n.callee}: {op} requires an MPI pair datatype and layout, which is unsupported"
            )
        node = FortranAllreduce(f"_mpi_allreduce_{builder.nid()}", op=op)
        state.add_node(node)
        scalar_count = scalar_buffer_count(sendbuf, recvbuf)
        if scalar_count is not None:
            wire_count(node, scalar_count)
        state.add_edge(state.add_read(sendbuf), None, node, "_inbuffer", _buf_memlet(sendbuf, 0, "mpi_count"))
        state.add_edge(node, "_outbuffer", state.add_write(recvbuf), None, _buf_memlet(recvbuf, 1, "mpi_count"))
        validate_datatype(node, "mpi_datatype", sendbuf)
        validate_datatype(node, "mpi_datatype", recvbuf)
        apply_guards(node)
        wire_ierr(node)
        _wire_user_comm(node, _trailing_comm(operands=3))
        return

    if n.callee == "mpi_bcast":
        # ``call_args``: [buffer, root] + optional comm.  Broadcast in place
        # (the same buffer is read on root and written on the others).
        from dace_fortran.libraries.mpi import FortranBcast

        buffer, root = n.call_args[0], mpi_int_operand(n.call_args[1], _opts.get("mpi_root_lit", ""), "root")
        check_scalar_memlet(root, 1, "root")
        node = FortranBcast(f"_mpi_bcast_{builder.nid()}")
        state.add_node(node)
        scalar_count = scalar_buffer_count(buffer)
        if scalar_count is not None:
            wire_count(node, scalar_count)
        state.add_edge(state.add_read(buffer), None, node, "_inbuffer", _buf_memlet(buffer, 0, "mpi_count"))
        state.add_edge(acc(builder, state, root), None, node, "_root", _buf_memlet(root, 1))
        state.add_edge(node, "_outbuffer", state.add_write(buffer), None, _buf_memlet(buffer, 0, "mpi_count"))
        validate_datatype(node, "mpi_datatype", buffer)
        apply_guards(node)
        wire_ierr(node)
        _wire_user_comm(node, _trailing_comm(operands=2))
        return

    if n.callee == "mpi_comm_rank":
        # ``call_args``: [rank] + optional comm.  Query-only: writes this
        # process's rank to the Fortran integer scalar via ``_rank`` (no data
        # inputs -- the communicator threads in through ``_comm``).
        from dace_fortran.libraries.mpi import FortranCommRank

        rank, rank_sym = query_target(builder, ctx, n.call_args[0])
        node = FortranCommRank(f"_mpi_comm_rank_{builder.nid()}")
        state.add_node(node)
        rank_subset = output_subset
        state.add_memlet_path(
            node, acc(builder, state, rank), src_conn="_rank", memlet=Memlet(data=rank, subset=rank_subset)
        )
        wire_ierr(node)
        _wire_user_comm(node, _trailing_comm(operands=1))
        bind_query_symbol(
            builder,
            ctx,
            region,
            rank,
            rank_sym,
            element_expr(ctx.sdfg, _opts["mpi_ierr"], _opts.get("mpi_ierr_subset", "0")),
        )
        return

    if n.callee == "mpi_comm_size":
        # ``call_args``: [size] + optional comm.  Query-only: writes the
        # communicator's rank count to the Fortran integer scalar via ``_size``.
        from dace_fortran.libraries.mpi import FortranCommSize

        size, size_sym = query_target(builder, ctx, n.call_args[0])
        node = FortranCommSize(f"_mpi_comm_size_{builder.nid()}")
        state.add_node(node)
        size_subset = output_subset
        state.add_memlet_path(
            node, acc(builder, state, size), src_conn="_size", memlet=Memlet(data=size, subset=size_subset)
        )
        wire_ierr(node)
        _wire_user_comm(node, _trailing_comm(operands=1))
        bind_query_symbol(
            builder,
            ctx,
            region,
            size,
            size_sym,
            element_expr(ctx.sdfg, _opts["mpi_ierr"], _opts.get("mpi_ierr_subset", "0")),
        )
        return

    if n.callee == "mpi_comm_split":
        # ``call_args``: [color, key, newcomm] + optional comm.  CommSplit writes a C handle; convert it back to the
        # Fortran integer handle that subsequent calls pass through ``_wire_user_comm``.
        from dace_fortran.libraries.mpi import FortranCommSplit

        color, key, newcomm = n.call_args[0], n.call_args[1], n.call_args[2]
        check_scalar_memlet(color, 0, "color")
        check_scalar_memlet(key, 1, "key")
        node = FortranCommSplit(f"_mpi_comm_split_{builder.nid()}")
        state.add_node(node)
        state.add_edge(state.add_read(color), None, node, "_color", _buf_memlet(color, 0))
        state.add_edge(state.add_read(key), None, node, "_key", _buf_memlet(key, 1))
        cname = f"__newcomm_{newcomm}_{builder.nid()}"
        ctx.sdfg.add_scalar(cname, dace.int64, transient=True)
        c_handle = state.add_access(cname)
        state.add_edge(node, "_newcomm", c_handle, None, Memlet(data=cname, subset="0"))
        fortran_comm = query_target(builder, ctx, newcomm)
        newcomm_subset = _subsets[2] if fortran_comm.symbol is None and len(_subsets) > 2 and _subsets[2] else "0"
        converted_state = ctx.new_state(builder, region)
        c2f = converted_state.add_tasklet(
            f"_mpi_comm_c2f_{builder.nid()}",
            cast(dict[str, dtypes.typeclass], {"_c": dace.int64, "_ierr": dace.int32}),
            cast(dict[str, dtypes.typeclass], {"_f": dace.pointer(ctx.sdfg.arrays[fortran_comm.data].dtype)}),
            "if (_ierr == MPI_SUCCESS) _f[0] = MPI_Comm_c2f((MPI_Comm)_c);",
            language=dace.dtypes.Language.CPP,
        )
        c2f.environments = set(mpi_env)
        converted_state.add_edge(converted_state.add_read(cname), None, c2f, "_c", Memlet(data=cname, subset="0"))
        converted_state.add_edge(
            converted_state.add_read(_opts["mpi_ierr"]),
            None,
            c2f,
            "_ierr",
            Memlet(data=_opts["mpi_ierr"], subset=_opts.get("mpi_ierr_subset", "0")),
        )
        converted_state.add_edge(
            c2f,
            "_f",
            converted_state.add_write(fortran_comm.data),
            None,
            Memlet(data=fortran_comm.data, subset=newcomm_subset),
        )
        wire_ierr(node)
        _wire_user_comm(node, _trailing_comm(operands=3))
        bind_query_symbol(
            builder,
            ctx,
            region,
            fortran_comm.data,
            fortran_comm.symbol,
            element_expr(ctx.sdfg, _opts["mpi_ierr"], _opts.get("mpi_ierr_subset", "0")),
        )
        return

    if n.callee == "mpi_abort":
        # ``call_args``: [errorcode] + optional comm.  Side-effecting terminate;
        # no data outputs.  A literal errorcode (``mpi_abort(0, 1, ierr)``) has
        # no name -> the bridge stashed its value in ``mpi_errorcode`` and the
        # emitter materialises a scalar to feed ``_errorcode``.
        from dace_fortran.libraries.mpi import FortranAbort

        errorcode = mpi_int_operand(n.call_args[0], _opts.get("mpi_errorcode", ""), "errorcode")
        node = FortranAbort(f"_mpi_abort_{builder.nid()}")
        state.add_node(node)
        state.add_edge(
            acc(builder, state, errorcode),
            None,
            node,
            "_errorcode",
            Memlet.from_array(errorcode, ctx.sdfg.arrays[errorcode]),
        )
        wire_ierr(node)
        _wire_user_comm(node, _trailing_comm(operands=1))
        return

    if n.callee == "mpi_gatherv":
        raise NotImplementedError(
            "MPI_Gatherv with runtime counts/displacements is unsupported: DaCe's Gatherv expansion requires "
            "static per-rank symbolic lists"
        )

    if n.callee == "mpi_gather":
        # Counts are the values passed by Fortran, not total buffer sizes divided by the runtime comm size.
        from dace_fortran.libraries.mpi import FortranGather

        sendbuf, recvbuf, root = (
            n.call_args[0],
            n.call_args[1],
            mpi_int_operand(n.call_args[2], _opts.get("mpi_root_lit", ""), "root"),
        )
        check_scalar_memlet(root, 2, "root")
        sendcount = mpi_count_operand("mpi_sendcount", "sendcount")
        recvcount = mpi_count_operand("mpi_recvcount", "recvcount")
        node = FortranGather(f"_mpi_gather_{builder.nid()}")
        state.add_node(node)
        state.add_edge(state.add_read(sendbuf), None, node, "_inbuffer", _buf_memlet(sendbuf, 0, "mpi_sendcount"))
        state.add_edge(state.add_read(root), None, node, "_root", _buf_memlet(root, 2))
        state.add_edge(node, "_outbuffer", state.add_write(recvbuf), None, _buf_memlet(recvbuf, 1))
        for connector, count in (("_sendcount", sendcount), ("_recvcount", recvcount)):
            state.add_edge(
                acc(builder, state, count), None, node, connector, Memlet.from_array(count, ctx.sdfg.arrays[count])
            )
        validate_datatype(node, "mpi_sendtype", sendbuf)
        validate_datatype(node, "mpi_recvtype", recvbuf)
        apply_guards(node)
        wire_ierr(node)
        _wire_user_comm(node, _trailing_comm(operands=3))
        return

    if n.callee == "mpi_reduce":
        # ``call_args``: [sendbuf, recvbuf, op, root] + optional comm.  Reduce to
        # ``root`` only (cf. allreduce's all-ranks result); ``op`` maps through
        # the exact ``resolve_mpi_op`` (raises on an identity-lost handle).
        from dace_fortran.libraries.mpi import FortranReduce

        sendbuf, recvbuf, opname, root = (
            n.call_args[0],
            n.call_args[1],
            n.call_args[2],
            mpi_int_operand(n.call_args[3], _opts.get("mpi_root_lit", ""), "root"),
        )
        check_scalar_memlet(root, 3, "root")
        op = resolve_mpi_op(opname)
        if op in ("MPI_MAXLOC", "MPI_MINLOC"):
            raise NotImplementedError(
                f"MPI {n.callee}: {op} requires an MPI pair datatype and layout, which is unsupported"
            )
        node = FortranReduce(f"_mpi_reduce_{builder.nid()}", op=op)
        state.add_node(node)
        scalar_count = scalar_buffer_count(sendbuf, recvbuf)
        if scalar_count is not None:
            wire_count(node, scalar_count)
        state.add_edge(state.add_read(sendbuf), None, node, "_inbuffer", _buf_memlet(sendbuf, 0, "mpi_count"))
        state.add_edge(acc(builder, state, root), None, node, "_root", _buf_memlet(root, 3))
        state.add_edge(node, "_outbuffer", state.add_write(recvbuf), None, _buf_memlet(recvbuf, 1, "mpi_count"))
        validate_datatype(node, "mpi_datatype", sendbuf)
        validate_datatype(node, "mpi_datatype", recvbuf)
        apply_guards(node)
        wire_ierr(node)
        _wire_user_comm(node, _trailing_comm(operands=4))
        return

    buffer, partner, tag = (
        n.call_args[0],
        mpi_int_operand(
            n.call_args[1],
            _opts.get("mpi_partner_lit", ""),
            "dest" if n.callee in ("mpi_send", "mpi_isend") else "src",
        ),
        mpi_int_operand(n.call_args[2], _opts.get("mpi_tag_lit", ""), "tag"),
    )
    check_scalar_memlet(partner, 1, "partner")
    check_scalar_memlet(tag, 2, "tag")
    # An inlined dummy bound to a trivial section (``sbuf(:, k)``) has no descriptor: a whole-buffer use is its
    # source slab.
    slab = section_alias_slab(builder, ctx, buffer)
    if slab is not None:
        if (n.call_arg_subsets and n.call_arg_subsets[0]) or "mpi_buf_start" in _opts:
            raise NotImplementedError(f"indexed use of the section-alias dummy {buffer!r} as an MPI buffer")
        buffer = slab[0]
    bdesc = ctx.sdfg.arrays[buffer]
    # ``_dest`` / ``_src`` / ``_tag`` route through the subset-aware ``_buf_memlet``
    # so an indexed operand (``mpi_send(buf, n, dt, neighbors(i), tag, comm)``)
    # reads element ``neighbors[i-1]`` -- the bridge stamps its element subset in
    # ``call_arg_subsets[1]`` / ``[2]``; an empty subset keeps the whole scalar.
    partner_memlet = _buf_memlet(partner, 1)
    tag_memlet = _buf_memlet(tag, 2)
    if slab is None:
        buf_memlet = _buf_memlet(buffer, 0, "mpi_count")
    else:
        # An explicit-shape dummy sequence-associates from the first element of the actual section. Preserve that
        # section's coordinates, but limit its contiguous leading dimension to the explicit MPI count, not its extent.
        buf_memlet = Memlet(data=buffer, subset=slab[1])
        alias = cast(dace.subsets.Range, buf_memlet.subset)
        alias_sizes = alias.size_exact()
        for dim in range(1, len(alias)):
            if alias_sizes[dim] != 1:
                raise NotImplementedError(f"MPI {n.callee}: a counted section alias must select one source slab")
        count = bind_symbol("__mpi_count", mpi_count_expr("mpi_count"))
        count_sym = cast(Any, dace.symbolic.pystr_to_symbolic(count))
        buf_memlet = Memlet(
            data=buffer,
            subset=dace.subsets.Range([(0, count_sym - 1, 1), *alias[1:]]),
        )
    # Fortran copy-in/copy-out: a non-contiguous section goes through a contiguous temporary,
    # so DaCe never needs an MPI derived datatype (MPI_Type_vector).
    from dace.libraries.comm.utils import is_access_contiguous

    dest, section = buffer, buf_memlet.subset
    if not isinstance(section, dace.subsets.Range):
        raise NotImplementedError(f"MPI {n.callee}: non-range buffer subset {section} is unsupported")
    contiguous = (
        not isinstance(bdesc, dace.data.Array)
        or (section.num_elements_exact() == 0) == True  # noqa: E712 (symbolic comparison)
        or is_access_contiguous(buf_memlet, bdesc)
    )
    copy_packed: Callable[[bool], None] | None = None
    packed_count: str | None = None
    received_count: str | None = None
    if not contiguous:
        if n.callee in ("mpi_isend", "mpi_irecv"):
            raise NotImplementedError(
                f"{n.callee} on non-contiguous buffer {buffer}[{section}]: the copy-in/copy-out temporary "
                "is freed before the request completes (Fortran passes such a temporary; MPI-3 needs "
                "MPI_SUBARRAYS_SUPPORTED for it)"
            )
        # Range.size_exact assumes positive steps; packing a reverse section needs its sign-aware extents.
        # MPI still receives the original signed count so invalid counts return an error instead of becoming zero.
        packed_count = mpi_count_operand("mpi_count", "count")
        sizes = section.size()
        allocated_sizes = [dace.symbolic.pystr_to_symbolic(f"({size}) * (({size}) > 0)") for size in sizes]
        buffer = ctx.sdfg.add_array(
            f"__mpi_pack_{builder.nid()}",
            allocated_sizes,
            bdesc.dtype,
            transient=True,
            find_new_name=True,
            strides=[
                math.prod(cast(Any, allocated_sizes[:k])) for k in range(len(sizes))
            ],  # column-major: Fortran order
        )[0]
        bdesc = ctx.sdfg.arrays[buffer]
        full = ", ".join(f"0:{size}" for size in allocated_sizes)
        buf_memlet = Memlet(data=buffer, subset=full)
        params = [f"__mpi_pack_i{dim}" for dim in range(len(sizes))]
        ranges = {param: f"0:{size}" for param, size in zip(params, allocated_sizes, strict=True)}
        packed_indices = ", ".join(params)
        original_indices = ", ".join(
            f"({section[dim][0]}) + ({param}) * ({section[dim][2]})" for dim, param in enumerate(params)
        )

        def copy_packed_elements(into_pack: bool) -> None:
            inputs = {
                "_in": Memlet(
                    data=dest if into_pack else buffer, subset=original_indices if into_pack else packed_indices
                )
            }
            outputs = {
                "_out": Memlet(
                    data=buffer if into_pack else dest, subset=packed_indices if into_pack else original_indices
                )
            }
            code = "_out = _in;"
            if not into_pack:
                ierr = _opts.get("mpi_ierr")
                if ierr is None:
                    raise RuntimeError(f"MPI {n.callee}: cannot resolve the ierr argument")
                assert received_count is not None
                linear_index = " + ".join(
                    f"({param}) * ({stride})" for param, stride in zip(params, bdesc.strides, strict=True)
                )
                inputs["_ierr"] = Memlet(data=ierr, subset=_opts.get("mpi_ierr_subset", "0"))
                inputs["_received"] = Memlet(data=received_count, subset="0")
                code = (
                    "if ((_ierr == MPI_SUCCESS || _ierr == MPI_ERR_TRUNCATE) && "
                    f"({linear_index}) < _received) _out[0] = _in;"
                )
            tasklet = state.add_mapped_tasklet(
                f"_mpi_{'pack' if into_pack else 'unpack'}",
                ranges,
                inputs,
                code,
                outputs,
                language=dace.dtypes.Language.CPP,
                external_edges=True,
            )[0]
            if not into_pack:
                # A conditional write goes through a pointer: DaCe copies a value connector back even when unwritten
                tasklet.out_connectors = {"_out": dace.pointer(ctx.sdfg.arrays[dest].dtype)}
                tasklet.environments = set(mpi_env)

        copy_packed = copy_packed_elements
        if n.callee == "mpi_send":
            copy_packed_elements(True)
    explicit_count = packed_count if packed_count is not None else scalar_buffer_count(buffer)
    bptr = dace.pointer(bdesc.dtype)

    # Optional trailing user communicator (the C++ bridge appends it only
    # when non-default; default ``MPI_COMM_WORLD`` adds nothing).  Base
    # ``call_args`` length is 3 for send/recv, 4 for isend/irecv (the
    # request); one extra entry is the comm.
    _comm_base = 4 if n.callee in ("mpi_isend", "mpi_irecv") else 3
    comm = n.call_args[_comm_base] if len(n.call_args) > _comm_base else None

    def _wire_grid(node: Node, wire_error: bool = True) -> None:
        """Wire the optional user communicator into the point-to-point node via a
        ``_comm`` connector (the integer handle ``CommF2c`` derives from the Fortran
        handle); shares ``_wire_user_comm`` with the collectives.  No-op for the
        default ``MPI_COMM_WORLD`` (``comm`` is ``None``)."""
        if wire_error:
            wire_ierr(node)
        _wire_user_comm(node, comm)

    if n.callee == "mpi_send":
        from dace_fortran.libraries.mpi import FortranSend

        node = FortranSend(f"_mpi_send_{builder.nid()}")
        node.in_connectors = {c: (bptr if c == "_buffer" else t) for c, t in node.in_connectors.items()}
        state.add_node(node)
        if explicit_count is not None:
            wire_count(node, explicit_count)
        state.add_memlet_path(acc(builder, state, buffer), node, dst_conn="_buffer", memlet=buf_memlet)
        state.add_memlet_path(acc(builder, state, partner), node, dst_conn="_dest", memlet=partner_memlet)
        state.add_memlet_path(acc(builder, state, tag), node, dst_conn="_tag", memlet=tag_memlet)
        _wire_grid(node)
    elif n.callee == "mpi_recv":
        from dace_fortran.libraries.mpi import FortranRecv

        status = _opts.get("mpi_status")
        node = FortranRecv(f"_mpi_recv_{builder.nid()}")
        if status is None:
            del node.out_connectors["_status"]
        if contiguous:
            del node.out_connectors["_received"]
        node.out_connectors = {c: (bptr if c == "_buffer" else t) for c, t in node.out_connectors.items()}
        state.add_node(node)
        if explicit_count is not None:
            wire_count(node, explicit_count)
        if not contiguous:
            received_count = f"_mpi_received_{builder.nid()}"
            ctx.sdfg.add_scalar(received_count, dace.int32, transient=True)
            state.add_edge(
                node, "_received", state.add_write(received_count), None, Memlet(data=received_count, subset="0")
            )
        state.add_memlet_path(acc(builder, state, partner), node, dst_conn="_src", memlet=partner_memlet)
        state.add_memlet_path(acc(builder, state, tag), node, dst_conn="_tag", memlet=tag_memlet)
        state.add_memlet_path(node, acc(builder, state, buffer), src_conn="_buffer", memlet=buf_memlet)
        if status is not None:
            state.add_edge(node, "_status", state.add_write(status), None, status_memlet(status))
        _wire_grid(node)
    elif n.callee == "mpi_isend":
        from dace_fortran.libraries.mpi import FortranIsend

        node = FortranIsend(f"_mpi_isend_{builder.nid()}")
        node.in_connectors = {c: (bptr if c == "_buffer" else t) for c, t in node.in_connectors.items()}
        node.out_connectors = {
            c: (dace.pointer(dace.dtypes.opaque("MPI_Request")) if c == "_request" else t)
            for c, t in node.out_connectors.items()
        }
        state.add_node(node)
        if explicit_count is not None:
            wire_count(node, explicit_count)
        state.add_memlet_path(acc(builder, state, buffer), node, dst_conn="_buffer", memlet=buf_memlet)
        state.add_memlet_path(acc(builder, state, partner), node, dst_conn="_dest", memlet=partner_memlet)
        state.add_memlet_path(acc(builder, state, tag), node, dst_conn="_tag", memlet=tag_memlet)
        store_request(node, n.call_args[3], _opts.get("mpi_req_slot", "1"))
        _wire_grid(node, wire_error=False)
    elif n.callee == "mpi_irecv":
        from dace_fortran.libraries.mpi import FortranIrecv

        node = FortranIrecv(f"_mpi_irecv_{builder.nid()}")
        node.out_connectors = {
            c: (bptr if c == "_buffer" else dace.pointer(dace.dtypes.opaque("MPI_Request")) if c == "_request" else t)
            for c, t in node.out_connectors.items()
        }
        state.add_node(node)
        if explicit_count is not None:
            wire_count(node, explicit_count)
        state.add_memlet_path(acc(builder, state, partner), node, dst_conn="_src", memlet=partner_memlet)
        state.add_memlet_path(acc(builder, state, tag), node, dst_conn="_tag", memlet=tag_memlet)
        state.add_memlet_path(node, acc(builder, state, buffer), src_conn="_buffer", memlet=buf_memlet)
        store_request(node, n.call_args[3], _opts.get("mpi_req_slot", "1"))
        _wire_grid(node, wire_error=False)
    else:
        raise NotImplementedError(f"MPI op {n.callee!r} not supported")
    validate_datatype(node, "mpi_datatype", buffer)
    apply_guards(node)
    if not contiguous and n.callee == "mpi_recv":
        assert copy_packed is not None
        copy_packed(False)


def emit_io(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Lower a recognised Fortran I/O statement (``kind == 'iocall'``) to a
    ``dace_fortran.libraries.fortran_io`` node.

    The C++ recognizer folds an ``open`` / ``read`` / ``write`` / ``close``
    region into one node: ``n.callee`` is ``'read'`` / ``'write'`` /
    ``'namelist_read'``, ``n.target`` is the literal filename (baked into the
    node -- DaCe cannot pass a string at runtime), ``n.expr`` is the namelist
    group name (namelist only), and ``n.call_args`` are the transferred
    array / scalar names (a namelist member's name is its variable's name).  A
    READ writes each item (output connectors ``_out_i``); a WRITE reads each
    item (input connectors ``_in_i``).  Whole-array memlets -- the Fortran
    statement transfers each item in full.
    """
    nodes_mod = importlib.import_module("dace_fortran.libraries.fortran_io.nodes")
    # Each I/O statement gets its own SDFG state so the side-effecting
    # statements run in program order.  Nodes within one state have no mutual
    # dependency, so DaCe is free to reorder them -- which would corrupt
    # ordered I/O (e.g. a write then a read of the same file).  Sequential
    # states are a strict order, giving each I/O call its own state.
    ctx.flush_and_ensure(builder, region)
    state = ctx.new_state(builder, region)
    items = list(n.call_args)

    if n.callee == "namelist_read":
        node = nodes_mod.NamelistRead(f"namelist_{builder.nid()}", filename=n.target, group=n.expr, members=items)
        state.add_node(node)
        for i, name in enumerate(items):
            state.add_edge(
                node, f"_out_{i}", acc(builder, state, name), None, Memlet.from_array(name, ctx.sdfg.arrays[name])
            )
        return

    is_read = n.callee == "read"
    cls = nodes_mod.Read if is_read else nodes_mod.Write
    node = cls(f"{n.callee}_{builder.nid()}", filename=n.target, num_items=len(items))
    state.add_node(node)
    for i, name in enumerate(items):
        memlet = Memlet.from_array(name, ctx.sdfg.arrays[name])
        if is_read:
            state.add_edge(node, f"_out_{i}", acc(builder, state, name), None, memlet)
        else:
            state.add_edge(acc(builder, state, name), None, node, f"_in_{i}", memlet)


def emit_fft_interpolate(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Lower a recognised QE ``fft_interpolate_*`` call to an
    :class:`dace_fortran.libraries.fft.nodes.FFTInterpolate` lib node.

    ``n.callee`` is ``"real"`` or ``"complex"`` (the variant suffix).
    ``n.call_args`` is ``[v_in, v_out]`` -- the value arrays on the
    source and target grids.  The descriptor arguments (``dfft_in`` /
    ``dfft_out``) are ignored at recognition time and the lib node
    derives the rank / extents from the memlets at expansion.
    """
    import importlib

    fft_nodes = importlib.import_module("dace_fortran.libraries.fft.nodes")
    ctx.flush_and_ensure(builder, region)
    state = ctx.new_state(builder, region)

    vin, vout = n.call_args[0], n.call_args[1]
    node = fft_nodes.FFTInterpolate(f"fft_interpolate_{builder.nid()}", dtype_kind=n.callee)
    state.add_node(node)
    in_desc = ctx.sdfg.arrays[vin]
    out_desc = ctx.sdfg.arrays[vout]
    state.add_edge(state.add_read(vin), None, node, "_inp", Memlet.from_array(vin, in_desc))
    state.add_edge(node, "_out", state.add_write(vout), None, Memlet.from_array(vout, out_desc))


def emit_unsupported_libcall(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Raise a clear ``NotImplementedError`` for a Fortran call site that
    matches a recognised library's call convention (MPI / FFTW3 / BLAS /
    LAPACK) but isn't in the bridge's supported subset yet.

    The C++ side's near-miss detector emits this ASTNode in place of the
    generic ``call`` fallback so the failure surfaces with the library
    family name + the canonical routine name instead of degrading to a
    silently-invalid ``_out = ?`` tasklet body.
    """
    family_help = {
        "mpi": "extend ``mpiCalleeTag`` in dispatch.cpp and add a handler in ``emit_mpi``",
        "fftw3": "extend ``fftw3CalleeTag`` and ``buildFftw3CallNode`` in dispatch.cpp",
        "blas": "extend ``blasCalleeTag`` and ``buildBlasCallNode`` in dispatch.cpp + add a handler to ``emit_blas``",
        "lapack": "extend ``lapackCalleeTag`` and ``buildLapackCallNode`` + extend ``emit_lapack``",
    }
    hint = family_help.get(n.expr, "extend the bridge's library recognition")
    raise NotImplementedError(
        f"Fortran call to {n.callee!r} matches the {n.expr.upper()} library convention "
        f"but is not in the bridge's supported subset.  To add support: {hint}."
    )


def refuse_literal_window(routine: str, name: str, shape: Sequence[Any], sizes: Sequence[str]) -> None:
    """For routines with no view lowering: a literal size that selects part of ``name``."""
    for extent, size in zip(shape, sizes, strict=False):
        if str(size).isdigit() and str(extent).isdigit() and str(size) != str(extent):
            raise NotImplementedError(f"{routine}: size {size} selects part of {name!r} of extent {extent}")


def emit_blas(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Lower a recognised Fortran BLAS call (``kind == 'blascall'``) to a
    :mod:`dace.libraries.blas` library node.

    Currently supported routines (real32 / real64; complex twins out of
    scope for the first wave):

    * ``daxpy`` / ``saxpy``     -- ``y := alpha*x + y``
    * ``dscal`` / ``sscal``     -- ``x := alpha*x``
    * ``dgemv`` / ``sgemv``     -- ``y := alpha*op(A)*x + beta*y``
    * ``dgemm`` / ``sgemm``     -- ``C := alpha*op(A)*op(B) + beta*C``
    * ``dger`` / ``dsymv`` / ``dsymm`` / ``dsyrk`` and their ``s`` twins
    * ``dcopy`` / ``scopy``     -- a standard copy node (no BLAS node: it only wrapped that)
    * ``dswap`` / ``sswap``     -- a sequential map exchanging the two vectors

    The triangular routines (``trsv``/``trmv``/``trsm``/``trmm``) have no library node and are
    rejected as unsupported library calls.

    ``ddot`` is special-cased on the C++ side and threads through the
    matching ``hlfir.assign`` site (not via this emitter).

    ``n.expr`` carries the character flag literals (TRANSA/TRANSB / etc.)
    when the routine has them; ``n.call_args`` carries the resolved
    operand decl-names in the order documented in
    :func:`buildBlasCallNode` (dispatch.cpp).
    """
    import importlib

    import dace
    import dace.symbolic as _ds

    blas_nodes = importlib.import_module("dace.libraries.blas.nodes")
    ctx.flush_and_ensure(builder, region)
    state = ctx.new_state(builder, region)
    routine = n.callee.lower()

    # Collect scalar promotions (e.g. alpha, beta arriving as ``REAL :: alpha``
    # length-1 arrays).  Stage them on the inbound interstate edge of the
    # BLAS state so the symbol is bound BEFORE the lib node executes.
    promotions: dict[str, str] = {}  # sym -> "array_name[0]"

    def _literal_scale(name: str) -> float | complex | None:
        """A literal scale as a number, real when its imaginary part is zero; None for any other argument."""
        try:
            return float(name)
        except (TypeError, ValueError):
            pass
        if not name.startswith("complex("):
            return None
        re_part, im_part = (float(part) for part in name[len("complex(") : -1].split(","))
        return complex(re_part, im_part) if im_part else re_part

    def _scalar(name: str) -> float | complex | dace.symbolic.symbol:
        """Resolve a scalar literal / dummy to a value usable as a
        :class:`SymbolicProperty` on the BLAS lib node.
        """
        if (literal := _literal_scale(name)) is not None:
            return literal
        if name in ctx.sdfg.symbols:
            return _ds.symbol(name)
        if (expr := _element(name)) is not None:
            data = _split(name)[0]
            sym = f"__blas_{data}_{builder.nid()}"
            ctx.sdfg.add_symbol(sym, ctx.sdfg.arrays[data].dtype)
            promotions[sym] = expr
            return _ds.symbol(sym)
        raise NotImplementedError(f"{routine}: scalar argument {name!r} names no symbol or scalar")

    def _apply_promotions() -> None:
        """Stage any pending scalar promotions on the BLAS state's inbound edge."""
        if not promotions:
            return
        # The BLAS state lives in ``region`` (possibly a nested if/loop branch), NOT
        # necessarily in the top-level SDFG graph -- query the parent region or a
        # nested BLAS call KeyErrors on the missing state (QE h_psi's dgemv).
        for in_edge in region.in_edges(state):
            for sym, expr in promotions.items():
                in_edge.data.assignments[sym] = expr
            break

    real_type = {"d": dace.float64, "z": dace.complex128, "c": dace.complex64}.get(routine[0], dace.float32)

    def _size(name: str) -> int | dace.symbolic.symbol:
        """A BLAS size, leading dimension or increment argument as an integer or a symbol (a data scalar is staged
        into a fresh symbol on the BLAS state's inbound edge)."""
        try:
            return int(name)
        except (TypeError, ValueError):
            pass
        if name in ctx.sdfg.symbols:
            return _ds.symbol(name)
        if (expr := _element(name)) is not None:
            data = _split(name)[0]
            sym = f"__blas_{data}_{builder.nid()}"
            ctx.sdfg.add_symbol(sym, ctx.sdfg.arrays[data].dtype)
            promotions[sym] = expr
            return _ds.symbol(sym)
        raise NotImplementedError(f"{routine}: size argument {name!r} names no symbol or scalar")

    class _Operand(NamedTuple):
        """A BLAS array operand: the array whose storage it addresses and the subset its first element sits at (the
        whole array when the actual is the array itself)."""

        name: str
        start: str | None

    def _split(arg: str) -> tuple[str, list[str]]:
        """The bridge's ``name`` / ``name[i1, i2]`` (1-based element) form as the name and its index expressions."""
        name, _, rest = arg.partition("[")
        if not rest:
            return name, []
        indices, depth, cur = [], 0, ""
        for ch in rest[:-1]:
            depth += ch in "(["
            depth -= ch in ")]"
            if ch == "," and depth == 0:
                indices.append(cur.strip())
                cur = ""
            else:
                cur += ch
        indices.append(cur.strip())
        return name, indices

    def _element(arg: str) -> str | None:
        """An interstate-edge read of a data scalar or array element argument, or None when ``arg`` names no data."""
        name, indices = _split(arg)
        if name not in ctx.sdfg.arrays:
            return None
        # A length-1 LOCAL array is scalar-ised by the descriptor path (plain ``double beta;``): read it bare.
        if isinstance(ctx.sdfg.arrays[name], dace.data.Scalar):
            return name
        return f"{name}[{', '.join(f'({i}) - 1' for i in indices) or 0}]"

    def _operand(arg: str) -> _Operand:
        """Split the bridge's ``name`` / ``name[i1, i2]`` (1-based start element) form; a non-literal start index is
        staged into a fresh symbol on the BLAS state's inbound edge."""
        name, indices = _split(arg)
        if not indices:
            return _Operand(name, None)
        zero_based = []
        for idx in indices:
            try:
                zero_based.append(str(int(idx) - 1))
            except ValueError:
                sym = f"__blas_start_{builder.nid()}"
                ctx.sdfg.add_symbol(sym, dace.int64)
                promotions[sym] = f"({idx}) - 1"
                zero_based.append(sym)
        return _Operand(name, ", ".join(zero_based))

    def _runtime_complex(arg: str) -> bool:
        name = _split(arg)[0]
        return name in ctx.sdfg.arrays and ctx.sdfg.arrays[name].dtype in (dace.complex64, dace.complex128)

    def _prepared(op: _Operand, conjugate: bool, scale: str | None) -> _Operand:
        """``op`` copied into a transient read by a state that follows: conjugated for a conjugate transpose
        (``'C'``, the library nodes only transpose) and scaled by a run-time COMPLEX ``alpha`` (the nodes take a
        complex ``alpha`` only as a constant)."""
        nonlocal state
        desc = ctx.sdfg.arrays[op.name]
        name = ctx.sdfg.add_datadesc(f"_op_{op.name}_{builder.nid()}", copy.deepcopy(desc), find_new_name=True)
        ctx.sdfg.arrays[name].transient = True
        index = ", ".join(f"__c{d}" for d in range(len(desc.shape)))
        inputs = {"_in": Memlet(f"{op.name}[{index}]")}
        outer = {array: Memlet.from_array(array, ctx.sdfg.arrays[array]) for array in (op.name, name)}
        value = "std::conj(_in)" if conjugate else "_in"
        if scale is not None and scale.startswith("complex("):
            value = f"std::decay_t<decltype(_in)>{{{scale[len('complex(') : -1]}}} * {value}"
        elif scale is not None:
            # An element ``alpha``'s start symbols are read by this state, so bind them on its inbound edge
            alpha = _operand(scale)
            _apply_promotions()
            inputs["_alpha"] = Memlet(f"{alpha.name}[{alpha.start or 0}]")
            outer[alpha.name] = Memlet(f"{alpha.name}[{alpha.start or 0}]")
            value = f"_alpha * {value}"
        # The map covers both arrays whole and ``alpha`` is one element: the outer memlets are known, so they are set
        # rather than propagated (propagation solves symbolic facts per memlet, the bulk of h_psi's build time).
        _, entry, exit_node = state.add_mapped_tasklet(
            "prepare",
            {f"__c{d}": f"0:{extent}" for d, extent in enumerate(desc.shape)},
            inputs,
            f"_out = {value};",
            {"_out": Memlet(f"{name}[{index}]")},
            language=dtypes.Language.CPP,
            external_edges=True,
            propagate=False,
        )
        for edge in [*state.in_edges(entry), *state.out_edges(exit_node)]:
            edge.data = outer[str(edge.data.data)]
        state = ctx.new_state(builder, region)
        return _Operand(name, op.start)

    def _by_sequence_association(operands: Sequence[tuple[_Operand, int]]) -> bool:
        """True when an actual is an element, or its type or rank differs from the dummy's (``COMPLEX psi(:, :)``
        passed to ``x(*)``): Fortran sequence association, so each operand is viewed through the routine's own
        shapes."""
        for op, rank in operands:
            desc = ctx.sdfg.arrays[op.name]
            if op.start is not None or desc.dtype != real_type or len(desc.shape) != rank:
                return True
        return False

    def blas_flag(text: str) -> str:
        letter = text.strip().strip("'\"").upper()[:1]
        if not letter:
            raise NotImplementedError(f"{routine}: a CHARACTER flag known only at run time has no lowering")
        return letter

    def whole(name: str, *sizes: str) -> bool:
        """Whether the sizes of a call spell the declared shape of ``name``, so the call reads all of it."""
        return [str(extent) for extent in ctx.sdfg.arrays[name].shape] == list(sizes)

    def refuse_window(name: str, *sizes: str) -> None:
        refuse_literal_window(routine, name, ctx.sdfg.arrays[name].shape, sizes)

    def _view(op: _Operand, shape: Sequence[Any], strides: Sequence[Any]) -> str:
        """A ``real_type`` view of ``op``'s storage in the column-major shape the routine addresses it by."""
        if any(isinstance(stride, int) and stride < 0 for stride in strides):
            raise NotImplementedError(f"{routine}: a negative increment on {op.name!r} has no lowering")
        view = f"{op.name}_{routine}_{builder.nid()}"
        ctx.sdfg.add_view(view, list(shape), real_type, strides=list(strides))
        return view

    def _link(op: _Operand) -> Memlet:
        """The viewed storage, from the operand's first element on."""
        if op.start is None:
            return Memlet.from_array(op.name, ctx.sdfg.arrays[op.name])
        return Memlet(data=op.name, subset=op.start)

    def _read_view(node: LibraryNode, conn: str, op: _Operand, view: str, subset: str) -> None:
        view_node = state.add_access(view)
        state.add_edge(state.add_read(op.name), None, view_node, "views", _link(op))
        state.add_edge(view_node, None, node, conn, Memlet(data=view, subset=subset))

    def _write_view(node: LibraryNode, conn: str, op: _Operand, view: str, subset: str) -> None:
        view_node = state.add_access(view)
        state.add_edge(node, conn, view_node, None, Memlet(data=view, subset=subset))
        state.add_edge(view_node, "views", state.add_write(op.name), None, _link(op))

    if routine in ("daxpy", "saxpy"):
        alpha, x_arg, y_arg, length, inc_x, inc_y = n.call_args
        op_x, op_y = _operand(x_arg), _operand(y_arg)
        size = _size(length)
        node = blas_nodes.Axpy(f"axpy_{builder.nid()}", a=_scalar(alpha), n=size)
        if (inc_x, inc_y) != ("1", "1") or _by_sequence_association(((op_x, 1), (op_y, 1))):
            incx_stride, incy_stride = _size(inc_x), _size(inc_y)
            _apply_promotions()
            state.add_node(node)
            _read_view(node, "_x", op_x, _view(op_x, (size,), (incx_stride,)), f"0:{size}")
            y_view = _view(op_y, (size,), (incy_stride,))
            _read_view(node, "_y", op_y, y_view, f"0:{size}")
            _write_view(node, "_res", op_y, y_view, f"0:{size}")
            return
        _apply_promotions()
        state.add_node(node)
        x, y = op_x.name, op_y.name
        x_desc = ctx.sdfg.arrays[x]
        y_desc = ctx.sdfg.arrays[y]
        state.add_edge(state.add_read(x), None, node, "_x", Memlet.from_array(x, x_desc))
        state.add_edge(state.add_read(y), None, node, "_y", Memlet.from_array(y, y_desc))
        state.add_edge(node, "_res", state.add_write(y), None, Memlet.from_array(y, y_desc))
        return

    if routine in ("dscal", "sscal"):
        alpha, x_arg, length, inc_x = n.call_args
        op_x = _operand(x_arg)
        node = blas_nodes.Scal(f"scal_{builder.nid()}", a=_scalar(alpha))
        if inc_x != "1" or not whole(op_x.name, length) or _by_sequence_association(((op_x, 1),)):
            size, incx_stride = _size(length), _size(inc_x)
            _apply_promotions()
            state.add_node(node)
            x_view = _view(op_x, (size,), (incx_stride,))
            _read_view(node, "_x", op_x, x_view, f"0:{size}")
            _write_view(node, "_res", op_x, x_view, f"0:{size}")
            return
        _apply_promotions()
        state.add_node(node)
        x = op_x.name
        x_desc = ctx.sdfg.arrays[x]
        state.add_edge(state.add_read(x), None, node, "_x", Memlet.from_array(x, x_desc))
        state.add_edge(node, "_res", state.add_write(x), None, Memlet.from_array(x, x_desc))
        return

    if routine in ("dgemv", "sgemv", "zgemv", "cgemv"):
        trans = blas_flag(n.expr)
        alpha, beta = n.call_args[0], n.call_args[3]
        op_a, op_x, op_y = (_operand(n.call_args[i]) for i in (1, 2, 4))
        # For real data a conjugate transpose (``'C'``) is the transpose.
        transposed = trans in ("T", "C")
        # Gemv's alpha is a symbolic property, which holds no complex value: scale the matrix copy instead.
        scale = alpha if _runtime_complex(alpha) or isinstance(_literal_scale(alpha), complex) else None
        if scale or (trans == "C" and routine[0] in "zc"):
            op_a, alpha = _prepared(op_a, trans == "C", scale), "1" if scale else alpha
        node = blas_nodes.Gemv(f"gemv_{builder.nid()}", transA=transposed, alpha=_scalar(alpha), beta=_scalar(beta))
        m_arg, n_arg, lda_arg = n.call_args[5:8]
        x_arg, y_arg = (m_arg, n_arg) if transposed else (n_arg, m_arg)
        full = (
            m_arg == lda_arg
            and whole(op_a.name, lda_arg, n_arg)
            and whole(op_x.name, x_arg)
            and whole(op_y.name, y_arg)
            and n.call_args[8:10] == ["1", "1"]
        )
        if not full or _by_sequence_association(((op_a, 2), (op_x, 1), (op_y, 1))):
            rows, cols, lda, incx, incy = (_size(a) for a in n.call_args[5:10])
            x_len, y_len = (rows, cols) if transposed else (cols, rows)
            _apply_promotions()
            state.add_node(node)
            _read_view(node, "_A", op_a, _view(op_a, (lda, cols), (1, lda)), f"0:{rows}, 0:{cols}")
            _read_view(node, "_x", op_x, _view(op_x, (x_len,), (incx,)), f"0:{x_len}")
            # The in/out connector reads and writes one window, so both sides go through one view
            y_view = _view(op_y, (y_len,), (incy,))
            if "_y" in node.in_connectors:  # beta == 0 reads no y
                _read_view(node, "_y", op_y, y_view, f"0:{y_len}")
            _write_view(node, "_y", op_y, y_view, f"0:{y_len}")
            return
        _apply_promotions()
        state.add_node(node)
        for op, conn in ((op_a, "_A"), (op_x, "_x"), (op_y, "_y")):
            if conn in node.in_connectors:
                state.add_edge(state.add_read(op.name), None, node, conn, _link(op))
        state.add_edge(node, "_y", state.add_write(op_y.name), None, _link(op_y))
        return

    if routine in ("dgemm", "sgemm", "zgemm", "cgemm"):
        tA, tB = (blas_flag(s) in ("T", "C") for s in n.expr.split(","))
        alpha, beta = n.call_args[0], n.call_args[3]
        op_a, op_b, op_c = (_operand(n.call_args[i]) for i in (1, 2, 4))
        if routine[0] in "zc":
            flag_a, flag_b = (blas_flag(s) for s in n.expr.split(","))
            scale = alpha if _runtime_complex(alpha) else None
            if scale or flag_a == "C":
                op_a, alpha = _prepared(op_a, flag_a == "C", scale), "1" if scale else alpha
            op_b = _prepared(op_b, True, None) if flag_b == "C" else op_b
        node = blas_nodes.Gemm(f"gemm_{builder.nid()}", transA=tA, transB=tB, alpha=_scalar(alpha), beta=_scalar(beta))
        m_arg, n_arg, k_arg, lda_arg, ldb_arg, ldc_arg = n.call_args[5:11]
        a_cols_arg = m_arg if tA else k_arg
        b_cols_arg = k_arg if tB else n_arg
        full = (
            whole(op_a.name, lda_arg, a_cols_arg)
            and whole(op_b.name, ldb_arg, b_cols_arg)
            and whole(op_c.name, ldc_arg, n_arg)
            and lda_arg == (k_arg if tA else m_arg)
            and ldb_arg == (n_arg if tB else k_arg)
            and ldc_arg == m_arg
        )
        if not full or _by_sequence_association(((op_a, 2), (op_b, 2), (op_c, 2))):
            rows, cols, inner, lda, ldb, ldc = (_size(a) for a in n.call_args[5:11])
            a_rows, a_cols = (inner, rows) if tA else (rows, inner)
            b_rows, b_cols = (cols, inner) if tB else (inner, cols)
            _apply_promotions()
            state.add_node(node)
            _read_view(node, "_a", op_a, _view(op_a, (lda, a_cols), (1, lda)), f"0:{a_rows}, 0:{a_cols}")
            _read_view(node, "_b", op_b, _view(op_b, (ldb, b_cols), (1, ldb)), f"0:{b_rows}, 0:{b_cols}")
            # The in/out connector reads and writes one window, so both sides go through one view
            c_view = _view(op_c, (ldc, cols), (1, ldc))
            if "_c" in node.in_connectors:  # beta == 0 reads no C
                _read_view(node, "_c", op_c, c_view, f"0:{rows}, 0:{cols}")
            _write_view(node, "_c", op_c, c_view, f"0:{rows}, 0:{cols}")
            return
        _apply_promotions()
        state.add_node(node)
        for op, conn in ((op_a, "_a"), (op_b, "_b"), (op_c, "_c")):
            if conn in node.in_connectors:
                state.add_edge(state.add_read(op.name), None, node, conn, _link(op))
        state.add_edge(node, "_c", state.add_write(op_c.name), None, _link(op_c))
        return

    # ----- new-extension BLAS L1/L2/L3 lib nodes -------------------------------

    if routine in ("dcopy", "scopy"):
        # A BLAS copy is an element move; the standard copy node picks the lowering from the descriptors.
        x, y, length, inc_x, inc_y = n.call_args
        if (inc_x, inc_y) != ("1", "1"):
            raise NotImplementedError(f"{routine}: increments {inc_x}, {inc_y} have no lowering")
        refuse_window(x, length)
        refuse_window(y, length)
        add_copy_node(builder, ctx, state, x, y)
        return

    if routine in ("dswap", "sswap"):
        # No vendor kernel gains anything on an element exchange: one sequential map over the vector.
        x, y, length, inc_x, inc_y = n.call_args
        x_desc, y_desc = ctx.sdfg.arrays[x], ctx.sdfg.arrays[y]
        if len(x_desc.shape) != 1 or len(y_desc.shape) != 1 or (inc_x, inc_y) != ("1", "1"):
            raise NotImplementedError(f"{routine} on {x!r}/{y!r}: only rank-1 operands at unit increment are lowered")
        extent = _size(length)
        _apply_promotions()
        state.add_mapped_tasklet(
            f"swap_{builder.nid()}",
            {"__i": f"0:{extent}"},
            {"__x": Memlet(f"{x}[__i]"), "__y": Memlet(f"{y}[__i]")},
            "__xo = __y\n__yo = __x",
            {"__xo": Memlet(f"{x}[__i]"), "__yo": Memlet(f"{y}[__i]")},
            schedule=dtypes.ScheduleType.Sequential,
            external_edges=True,
        )
        return

    if routine in ("dger", "sger"):
        alpha = n.call_args[0]
        op_x, op_y, op_a = (_operand(n.call_args[i]) for i in (1, 2, 3))
        m_arg, n_arg, incx_arg, incy_arg, lda_arg = n.call_args[4:9]
        full = (
            m_arg == lda_arg
            and whole(op_a.name, lda_arg, n_arg)
            and whole(op_x.name, m_arg)
            and whole(op_y.name, n_arg)
            and (incx_arg, incy_arg) == ("1", "1")
        )
        if not full or _by_sequence_association(((op_x, 1), (op_y, 1), (op_a, 2))):
            rows, cols, incx, incy, lda = (_size(a) for a in n.call_args[4:9])
            node = blas_nodes.Ger(f"ger_{builder.nid()}", m=rows, n=cols, alpha=_scalar(alpha))
            _apply_promotions()
            state.add_node(node)
            _read_view(node, "_x", op_x, _view(op_x, (rows,), (incx,)), f"0:{rows}")
            _read_view(node, "_y", op_y, _view(op_y, (cols,), (incy,)), f"0:{cols}")
            _read_view(node, "_A", op_a, _view(op_a, (lda, cols), (1, lda)), f"0:{rows}, 0:{cols}")
            _write_view(node, "_res", op_a, _view(op_a, (lda, cols), (1, lda)), f"0:{rows}, 0:{cols}")
            return
        rows, cols = ctx.sdfg.arrays[op_a.name].shape
        node = blas_nodes.Ger(f"ger_{builder.nid()}", m=rows, n=cols, alpha=_scalar(alpha))
        _apply_promotions()
        state.add_node(node)
        for op, conn in ((op_a, "_A"), (op_x, "_x"), (op_y, "_y")):
            state.add_edge(state.add_read(op.name), None, node, conn, _link(op))
        state.add_edge(node, "_res", state.add_write(op_a.name), None, _link(op_a))
        return

    if routine in ("dsymv", "ssymv"):
        uplo_l = blas_flag(n.expr)
        alpha, A, x, beta, y, n_arg, lda_arg, inc_x, inc_y = n.call_args
        if (inc_x, inc_y) != ("1", "1"):
            raise NotImplementedError(f"{routine}: increments {inc_x}, {inc_y} have no lowering")
        refuse_window(A, lda_arg, n_arg)
        refuse_window(x, n_arg)
        refuse_window(y, n_arg)
        node = blas_nodes.Symv(f"symv_{builder.nid()}", uplo=(uplo_l == "U"), alpha=_scalar(alpha), beta=_scalar(beta))
        _apply_promotions()
        state.add_node(node)
        for arr, conn in ((A, "_A"), (x, "_x"), (y, "_yin")):
            desc = ctx.sdfg.arrays[arr]
            state.add_edge(state.add_read(arr), None, node, conn, Memlet.from_array(arr, desc))
        y_desc = ctx.sdfg.arrays[y]
        state.add_edge(node, "_yout", state.add_write(y), None, Memlet.from_array(y, y_desc))
        return

    if routine in ("dsymm", "ssymm"):
        flags = n.expr.split(",")
        side_l, uplo_l = blas_flag(flags[0]), blas_flag(flags[1])
        alpha, A, B, beta, C, m_arg, n_arg, lda_arg, ldb_arg, ldc_arg = n.call_args
        refuse_window(A, lda_arg, m_arg if side_l == "L" else n_arg)
        refuse_window(B, ldb_arg, n_arg)
        refuse_window(C, ldc_arg, n_arg)
        node = blas_nodes.Symm(
            f"symm_{builder.nid()}",
            side=(side_l == "R"),
            uplo=(uplo_l == "U"),
            alpha=_scalar(alpha),
            beta=_scalar(beta),
        )
        _apply_promotions()
        state.add_node(node)
        for arr, conn in ((A, "_A"), (B, "_B"), (C, "_Cin")):
            desc = ctx.sdfg.arrays[arr]
            state.add_edge(state.add_read(arr), None, node, conn, Memlet.from_array(arr, desc))
        c_desc = ctx.sdfg.arrays[C]
        state.add_edge(node, "_Cout", state.add_write(C), None, Memlet.from_array(C, c_desc))
        return

    if routine in ("dsyrk", "ssyrk"):
        flags = n.expr.split(",")
        uplo_l, trans_l = blas_flag(flags[0]), blas_flag(flags[1])
        alpha, A, beta, C, n_arg, k_arg, lda_arg, ldc_arg = n.call_args
        refuse_window(A, lda_arg, n_arg if trans_l in ("T", "C") else k_arg)
        refuse_window(C, ldc_arg, n_arg)
        node = blas_nodes.Syrk(
            f"syrk_{builder.nid()}",
            uplo=(uplo_l == "U"),
            transA=(trans_l in ("T", "C")),
            alpha=_scalar(alpha),
            beta=_scalar(beta),
        )
        _apply_promotions()
        state.add_node(node)
        for arr, conn in ((A, "_A"), (C, "_Cin")):
            desc = ctx.sdfg.arrays[arr]
            state.add_edge(state.add_read(arr), None, node, conn, Memlet.from_array(arr, desc))
        c_desc = ctx.sdfg.arrays[C]
        state.add_edge(node, "_Cout", state.add_write(C), None, Memlet.from_array(C, c_desc))
        return


def wire_info(
    builder: SDFGBuilder, ctx: Ctx, region: ControlFlowRegion, state: SDFGState, node: Node, info: str
) -> None:
    """Connect a LAPACK node's ``_res`` output to ``info``, which a branch on it may have promoted to a symbol."""
    target, sym = query_target(builder, ctx, info)
    if target in ctx.sdfg.arrays:
        state.add_edge(node, "_res", state.add_write(target), None, whole_memlet(ctx, target))
    bind_query_symbol(builder, ctx, region, target, sym)


def emit_lapack(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Lower a recognised Fortran LAPACK call (``kind == 'lapackcall'``)
    to a :mod:`dace.libraries.lapack` library node.

    Supported routines:

    * ``dgetrf`` / ``sgetrf``  -- LU factorisation
    * ``dpotrf`` / ``spotrf``  -- Cholesky factorisation

    ``potrs``, ``geqrf`` and ``orgqr`` have no library node and are rejected as unsupported library calls.
    """
    import importlib

    lapack_nodes = importlib.import_module("dace.libraries.lapack.nodes")
    ctx.flush_and_ensure(builder, region)
    state = ctx.new_state(builder, region)
    routine = n.callee.lower()

    if routine in ("dgetrf", "sgetrf"):
        A, ipiv, info, rows, cols, lda = n.call_args
        refuse_literal_window(routine, A, ctx.sdfg.arrays[A].shape, (lda, cols))
        refuse_literal_window(routine, A, ctx.sdfg.arrays[A].shape, (rows,))
        node = lapack_nodes.Getrf(f"getrf_{builder.nid()}")
        state.add_node(node)
        a_desc = ctx.sdfg.arrays[A]
        state.add_edge(state.add_read(A), None, node, "_xin", Memlet.from_array(A, a_desc))
        state.add_edge(node, "_xout", state.add_write(A), None, Memlet.from_array(A, a_desc))
        if ipiv in ctx.sdfg.arrays:
            ipiv_desc = ctx.sdfg.arrays[ipiv]
            state.add_edge(node, "_ipiv", state.add_write(ipiv), None, Memlet.from_array(ipiv, ipiv_desc))
        wire_info(builder, ctx, region, state, node, info)
        return

    if routine in ("dpotrf", "spotrf"):
        uplo_literal = n.expr.strip().strip("'\"").upper()[:1]
        if not uplo_literal:
            raise NotImplementedError(f"{routine}: a CHARACTER flag known only at run time has no lowering")
        A, info, order, lda = n.call_args
        refuse_literal_window(routine, A, ctx.sdfg.arrays[A].shape, (lda, order))
        node = lapack_nodes.Potrf(f"potrf_{builder.nid()}", lower=(uplo_literal == "L"))
        state.add_node(node)
        a_desc = ctx.sdfg.arrays[A]
        state.add_edge(state.add_read(A), None, node, "_xin", Memlet.from_array(A, a_desc))
        state.add_edge(node, "_xout", state.add_write(A), None, Memlet.from_array(A, a_desc))
        wire_info(builder, ctx, region, state, node, info)
        return


def emit_fft(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Lower a recognised FFTW3 ``fftw_execute_dft`` call site
    (``kind == 'fftcall'``) to a :class:`dace.libraries.fft.nodes.FFT`
    (forward) or :class:`dace.libraries.fft.nodes.IFFT` (backward)
    library node.

    The C++ side absorbs the matching ``fftw_plan_dft_*`` and
    ``fftw_destroy_plan`` calls and only emits an ``fftcall`` ASTNode
    for the executing call.  The plan's ``rank`` / ``dims`` /
    ``direction`` are looked up at recognition time and carried on the
    ``ASTNode``:

    * ``n.expr`` -- ``"forward"`` (CUFFT_FORWARD / FFTW_FORWARD) or
      ``"backward"``.
    * ``n.call_args`` -- ``[in_array, out_array, dim0, dim1[, dim2]]``.

    A fresh successor state is opened so the side-effecting FFT runs
    in program order with respect to any other library calls
    (mirroring the MPI / I/O patterns).
    """
    import importlib

    fft_nodes = importlib.import_module("dace_fortran.libraries.fft.nodes")
    ctx.flush_and_ensure(builder, region)
    sections = symbolize_subset_indices(builder, ctx, region, list(n.call_arg_subsets or ["", ""]))
    state = ctx.new_state(builder, region)

    in_arr, out_arr = n.call_args[0], n.call_args[1]
    # A section buffer (QE ``invfft('Wave', temppsic_d(:, ii), dfftt)``) transforms only that section: the node reads
    # and writes a View of it, so its expansion sees the section's extent and not the whole array.
    in_section = fft_section_view(builder, ctx, state, in_arr, sections[0], is_read=True) if sections[0] else None
    # An in-place call on one section reads and writes one View, so the transform stays in place on that section.
    in_place = (out_arr, sections[1]) == (n.call_args[0], sections[0])
    reuse = in_section.data if in_section is not None and in_place else None
    out_section = (
        fft_section_view(builder, ctx, state, out_arr, sections[1], is_read=False, view=reuse) if sections[1] else None
    )
    if in_section:
        in_arr = in_section.data
    if out_section:
        out_arr = out_section.data
    is_inverse = n.expr == "backward"
    cls = fft_nodes.IFFT if is_inverse else fft_nodes.FFT
    node = cls(f"{'i' if is_inverse else ''}fft_{builder.nid()}")
    state.add_node(node)

    in_desc = ctx.sdfg.arrays[in_arr]
    out_desc = ctx.sdfg.arrays[out_arr]
    # Only an FFTW plan carries extents, after the two buffers; QE's calls have no third entry or an axis tag.
    plan_dims = n.call_args[2:] if len(n.call_args) > 3 else []
    # FFTW plans row-major extents, so they read against the column-major shape in reverse
    if plan_dims and [str(dim) for dim in reversed(plan_dims)] != [str(extent) for extent in in_desc.shape]:
        literal = all(
            str(dim).isdigit() and str(extent).isdigit() for dim, extent in zip(plan_dims, in_desc.shape, strict=False)
        )
        if literal or len(plan_dims) != len(in_desc.shape):
            raise NotImplementedError(
                f"FFTW plan of extents {plan_dims} on {in_arr} of shape {in_desc.shape}: the FFT node transforms "
                "every axis of its whole buffer"
            )
    # QE convention: ``fwfft`` is the UN-normalized forward transform
    # (factor 1), ``invfft`` the inverse with a 1/N normalization. The FFT lib
    # node's pure DFT expansion applies ``factor`` as the output coefficient and
    # otherwise leaves it at 1.0, so the inverse MUST set 1/N here -- without it
    # ``invfft(fwfft(x))`` is off by N per inverse transform (the vexx exchange
    # chain has two inverse FFTs -> the emitted result was off by exactly
    # N^2 = nrxxs^2). N is the transform length (the flat DFT size over nnr).
    # FFTW's backward transform stays unnormalized.
    if is_inverse and not plan_dims:
        node.factor = 1 / cast(Any, in_desc.num_elements())  # dace types num_elements as a sympy Basic; Expr divides
    # Use ``add_read`` / ``add_write`` (fresh nodes) rather than the cached
    # ``acc`` helper: when the Fortran source is in-place (the same array
    # for ``in`` and ``out``) the cache returns one shared access node and
    # the resulting in+out edge on a single node forms a self-cycle that
    # SDFG validation rejects.  A fresh read + write pair binds to the same
    # underlying array but lets the dataflow stay acyclic.
    from dace.data import View

    from dace_fortran.builder.emit_tasklet import ensure_view_read_link, ensure_view_writeback_link

    in_node = in_section or state.add_read(in_arr)
    state.add_edge(in_node, None, node, "_inp", Memlet.from_array(in_arr, in_desc))
    out_node = out_section or state.add_write(out_arr)
    state.add_edge(node, "_out", out_node, None, Memlet.from_array(out_arr, out_desc))
    # A View input / output (e.g. the ``bounds_remap_view`` ``prhoc_d`` flattening
    # ``rhoc_d(:, col_range)`` for an in-place FFT) needs its source linking
    # memlet on these fresh nodes -- source -> view for the read, view -> source
    # for the write -- or ``get_view_edge`` returns None at validation.  Fresh
    # (un-cached) source nodes on each side keep the in-place dataflow acyclic.
    # A section's View is linked where it is made.
    if in_section is None and isinstance(in_desc, View):
        ensure_view_read_link(builder, state, in_node, in_arr)
    if out_section is None and isinstance(out_desc, View):
        ensure_view_writeback_link(builder, state, out_node, out_arr)


#: Calls to flang's runtime and LLVM intrinsics without a data effect the SDFG needs: storage it allocates itself,
#: program termination, and the FP environment.
RUNTIME_CALLS_WITHOUT_DATA = frozenset(
    {
        *(
            f"_FortranA{kind}{call}"
            for kind in ("Allocatable", "Pointer")
            for call in (
                "SetBounds",
                "SetDerivedLength",
                "Allocate",
                "Deallocate",
                "DeallocatePolymorphic",
                "NullifyCharacter",
                "NullifyDerived",
                "NullifyIntrinsic",
            )
        ),
        "_FortranAAllocatableDeallocateNoFinal",
        "_FortranAAllocatableInitCharacterForAllocate",
        "_FortranAAllocatableInitDerivedForAllocate",
        "_FortranAAllocatableInitIntrinsicForAllocate",
        "_FortranAAbort",
        "_FortranADestroy",
        "_FortranADestroyWithoutFinalization",
        "_FortranAExit",
        "_FortranAFailImageStatement",
        "_FortranAInitialize",  # component defaults, which FlattenStructs seeds into the flattened members
        "_FortranAPauseStatement",
        "_FortranAPauseStatementInt",
        "_FortranAPauseStatementText",
        "_FortranAProgramEndStatement",
        "_FortranAProgramStart",
        "_FortranAReportFatalUserError",
        "_FortranAStopStatement",
        "_FortranAStopStatementText",
        "_FortranAfeclearexcept",
        "_FortranAfedisableexcept",
        "_FortranAfeenableexcept",
        "_FortranAferaiseexcept",
        "llvm.lifetime.end.p0",
        "llvm.lifetime.start.p0",
        "llvm.set.rounding",
        "llvm.stackrestore.p0",
        "llvm.stacksave.p0",
    }
)


def fft_section_view(
    builder: SDFGBuilder,
    ctx: Ctx,
    state: SDFGState,
    base: str,
    subset: str,
    is_read: bool,
    view: str | None = None,
) -> AccessNode:
    """An access node of a View of ``base[subset]`` linked to a fresh ``base`` access node (base -> view for a read,
    view -> base for a write); the dims the subset indexes with a scalar drop out of the view's shape. ``view`` names
    an existing View of the same section to reuse; without it a fresh View is added. A ``base`` that is itself a View
    (QE ``prhoc_d(:, ii)`` of a remapped pointer) is linked to its own source too."""
    from dace import subsets
    from dace.data import View

    from dace_fortran.builder.emit_tasklet import ensure_view_read_link, ensure_view_writeback_link

    desc = ctx.sdfg.arrays[base]
    # The bridge renders a whole dim whose bounds it cannot resolve as a bare ``:``.
    parts = [part.strip() for part in re.split(r",(?![^\[(]*[\])])", subset)]
    parts = [f"0:{desc.shape[dim]}" if part == ":" else part for dim, part in enumerate(parts)]
    subset = ", ".join(parts)
    section = subsets.Range.from_string(subset)
    kept = [dim for dim, part in enumerate(parts) if ":" in part]
    if view is None:
        view, _ = ctx.sdfg.add_view(
            f"{base}_section",
            [section.size()[dim] for dim in kept],
            desc.dtype,
            storage=desc.storage,
            strides=[cast(Any, desc.strides[dim]) * section.ranges[dim][2] for dim in kept],
            find_new_name=True,
        )
    view_node = state.add_access(view)
    if is_read:
        base_node = state.add_read(base)
        state.add_edge(base_node, None, view_node, "views", Memlet(f"{base}[{subset}]"))
        if isinstance(desc, View):
            ensure_view_read_link(builder, state, base_node, base)
    else:
        base_node = state.add_write(base)
        state.add_edge(view_node, "views", base_node, None, Memlet(f"{base}[{subset}]"))
        if isinstance(desc, View):
            ensure_view_writeback_link(builder, state, base_node, base)
    return view_node


class PlannedArg(NamedTuple):
    """One call argument of an external call; ``group`` is the marshalled struct an AOS member belongs to."""

    kind: ArgKind
    dtype: str
    intent: Intent
    group: int | None


class MemberSlot(NamedTuple):
    """One leaf member of a marshalled struct argument; ``elements == 0`` marks a dynamic shape."""

    ctype: str
    elements: int
    in_conn: str | None
    out_conn: str | None
    shape: tuple
    by_value_symbol: str | None
    # Value-record AoR companion (``pnc_v1``): the callee shim reconstructs it
    # extent-only, so the marshal forwards no ``_lb`` slot for it even though
    # its SDFG offset stays a free symbol for direct calls.
    extent_only: bool = False


def _value_record_companion_names(builder) -> frozenset:
    """Flat names of value-record AoR companions in ``builder``'s flatten plan.

    Split-AoR recipes read ``<aor>($i1, ..., $iN)%<field>`` -- placeholder
    record indices followed by the field component.  Genuine dynamic members
    end at ``)`` (``edge_idx($i1, ...)``) and double-buffer lanes carry a
    literal time-level index (``prog(nnow)%w(...)``), so neither matches.
    ``aos_alloc`` recipes (a ragged allocatable AoR member) match the same
    shape but are rebuilt with real lower bounds, so they are not extent-only.
    """
    mod = getattr(builder, "module", None)
    if mod is None:
        return frozenset()
    plan = mod.get_flatten_plan() or {}
    out: set[str] = set()
    for entry in plan.get("entries") or []:
        recipe = entry.get("recipe") or {}
        if recipe.get("aos_alloc"):
            continue
        # ``read_exprs`` is parallel to ``flat_names``: classify the flat by its own expr.
        for flat, read in zip(recipe.get("flat_names") or [], recipe.get("read_exprs") or [], strict=False):
            if re.search(r"\(\$i1(?:, \$i[0-9]+)*\)%", read):
                out.add(flat)
    return frozenset(out)


class CallEdge(NamedTuple):
    data: str
    connector: str
    writes: bool


class TermKind(Enum):
    """A C call argument: one rendered expression, or a whole marshalled struct group."""

    LITERAL = "literal"
    STRUCT_GROUP = "struct_group"


class CallTerm(NamedTuple):
    kind: TermKind
    value: Any


def emit_call(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Lower a *registered* external ``bind(c)`` call to an
    :class:`dace_fortran.external.ExternalCall` library node.

    The callee is matched against
    ``dace_fortran.external.lookup_external``.  An unregistered callee
    is refused: dropping it would lose its effects.

    For a registered callee the signature drives the library node's
    connectors and call body: array args are pointer connectors
    (read / written per ``intent``), scalar args by-value connectors,
    shape-only free symbols are referenced inline in the call body.
    The library node carries the ``extern "C"`` declaration; its
    expansion at code-gen time produces the side-effecting CPP
    tasklet.  Linking the separately-compiled ``.so`` happens via the
    scoped ``compiler.linker.args`` set by ``register_external``.

    :raises ValueError: registered arg count disagrees with the call.
    """
    import dace

    from dace_fortran.external import ExternalCall, lookup_external

    # Normalise the bridge's callee name to the registry key the user
    # registered.  The C++ side may hand us an MLIR symbol (leading
    # ``@``) and flang's free-procedure mangling (``_QP<name>``) or
    # module-procedure mangling (``_QM<mod>P<name>``); strip both so
    # ``register_external("foo", ...)`` matches both a free-procedure
    # ``CALL foo`` and a ``CALL <module>::foo``.  We first try the bare
    # name; if no registration matches, fall through and try the
    # untouched mangled form so a caller can still register module-
    # qualified if they want to disambiguate two same-named callees.
    callee_raw = n.callee.lstrip("@")
    callee = callee_raw
    if callee.startswith("_QP"):
        callee = callee[3:]
    elif callee.startswith("_QM"):
        # ``_QM<mod>P<name>`` -- the bare proc name is everything after
        # the *last* ``P`` (handles module names that contain a ``P``).
        p_idx = callee.rfind("P")
        if p_idx >= len("_QM"):
            callee = callee[p_idx + 1 :]
    sig = lookup_external(callee)
    if sig is None and callee != callee_raw:
        sig = lookup_external(callee_raw)
    if sig is None:
        # A value call renders in its expression.
        if callee in RUNTIME_CALLS_WITHOUT_DATA or (n.options or {}).get("renders_inline"):
            return
        if callee.startswith(("_Fortran", "llvm.")):
            raise NotImplementedError(
                f"runtime call {callee} has no lowering. The bridge drops only the calls in RUNTIME_CALLS_WITHOUT_DATA; "
                "a call that moves data needs a pass in dace_fortran/passes, one that does not belongs in that list."
            )
        raise NotImplementedError(f"call to {callee}: no body in the source and no registered external")
    if sig.stub:
        return  # stubbed external -> body already stripped; drop the call

    from collections import defaultdict
    from math import prod

    names = list(n.call_args)
    groups = list(n.aos_marshal_groups)  # flat [start, count, ...]
    group_pairs = [(groups[i], groups[i + 1]) for i in range(0, len(groups), 2)]

    # A minimal ``ExternalFunction(name, c_function, library)`` registers
    # ``args=()`` (via ``apply_external_functions`` / ``keep_external``): the
    # call's argument order and identity already live in the HLFIR
    # (``n.call_args``), so the only thing missing is each operand's C-ABI
    # shape.  Synthesise a conservative authored signature from the call site
    # and let the normal path below build the node from it -- so the derived
    # case shares the SAME plan / connector / body / decl-types code as a
    # hand-authored ``ExternalSignature``.  Each SDFG array crosses as an
    # ``inout`` pointer (an external is opaque -> assume it both reads and
    # writes: a missed write is a correctness bug, an over-declared one only
    # costs optimisation -- see ``Arg.intent``); a scalar / free symbol crosses
    # by value (read-only).  AoS-struct marshalling has no single natural ABI,
    # so it still needs an authored ``Arg(kind=AOS)``.
    if not sig.args and names:
        from dataclasses import replace

        from dace.data import Scalar

        if group_pairs:
            raise ValueError(
                f"external {callee!r}: the call site marshalled a derived-type "
                f"argument (aos), which has no default C ABI.  Register an "
                f"authored signature -- e.g. keep_external({callee!r}, "
                f"args=[..., Arg(kind=ArgKind.AOS, c_abi=...)]) -- instead of a bare "
                f"ExternalFunction."
            )
        derived: list = []
        for name in names:
            desc = ctx.sdfg.arrays.get(name)
            if desc is not None and not isinstance(desc, Scalar):
                derived.append(Arg(kind=ArgKind.ARRAY, dtype=desc.dtype.to_string(), intent=Intent.INOUT))
            else:
                dt = desc.dtype if desc is not None else ctx.sdfg.symbols.get(name)
                derived.append(
                    Arg(kind=ArgKind.SCALAR, dtype=dt.to_string() if dt is not None else "int32", intent=Intent.IN)
                )
        sig = replace(sig, args=tuple(derived))

    # Expand ``sig.args`` to a per-call-arg plan.  An ``aos`` signature arg was
    # split by ``hlfir-marshal-external-structs`` into the struct's member
    # call-args (the i-th ``aos`` arg <-> the i-th ``[start, count]`` group);
    # every other arg maps to one call-arg.  ``plan[i]`` = ``(kind, dtype,
    # intent, gid)`` parallel to ``names`` (``gid`` is the group index for an
    # aos member, else ``None``).  ``group_c_abi[gid]`` records each aos
    # group's :meth:`Arg.resolved_c_abi` so the body-generation step
    # picks between the AoS-struct pack/unpack path
    # (``'aos_struct_ptr'``) and the per-member SoA pass-through
    # (``'per_member_soa'``); decoupling Arg's Fortran-side ``kind``
    # from its C-ABI shape this way is what lets a sibling-SDFG callee
    # receive the same SoA flats the marshal expansion already produces,
    # with no intermediate AoS round-trip.
    plan: list[PlannedArg] = []
    group_c_abi: dict[int, CAbi] = {}
    gi = 0
    for a in sig.args:
        if a.kind is ArgKind.AOS:
            if gi >= len(group_pairs):
                # ``hlfir-marshal-external-structs`` only tags structs whose
                # every member is inline-flat (scalar or static-shape array
                # of scalar) -- the strict v1 ``isInlineFlatMember`` check
                # (see ``MarshalExternalStructs.cpp``).  Box-typed
                # (``allocatable`` / ``pointer``) members, nested derived
                # types, and dynamic-shape members are the v2 boundary and
                # the marshal pass silently skips them.  When that happens
                # the call site keeps the whole-struct operand; the
                # ``[start,count,...]`` tag the bridge would copy is absent;
                # and this lookup fails.  Two ways forward for such a
                # callee: (a) drop ``keep_external`` and use
                # :func:`dace_fortran.external.inline_external` (the SDFG
                # inlines callee's body, bypassing AoS marshalling
                # entirely); (b) wait for the v2 marshal expansion that
                # supports non-inline-flat members.
                raise ValueError(
                    f"external {callee!r}: 'aos' arg #{gi} has no "
                    f"marshalling group.  Most likely "
                    f"hlfir-marshal-external-structs skipped this callee "
                    f"because its struct has non-inline-flat members "
                    f"(allocatable / pointer arrays, nested derived types, "
                    f"dynamic shape).  Workarounds: (1) use "
                    f"dace_fortran.external.inline_external to fold the "
                    f"callee's SDFG into the caller (no marshalling "
                    f"needed); (2) restructure the callee to take only "
                    f"inline-flat members; (3) wait for the v2 permissive "
                    f"marshal expansion (Phase 2.3.E)."
                )
            _, count = group_pairs[gi]
            group_c_abi[gi] = a.resolved_c_abi()
            for _ in range(count):
                plan.append(PlannedArg(ArgKind.AOS, a.dtype, a.intent, gi))
            gi += 1
        else:
            plan.append(PlannedArg(a.kind, a.dtype, a.intent, None))
    if len(plan) != len(names):
        raise ValueError(
            f"external {callee!r}: expanded signature expects "
            f"{len(plan)} argument(s) but the call site passed "
            f"{len(names)}"
        )

    state = ctx.flush_and_ensure(builder, region)

    # Build the library-node connectors per call-arg.  array / aos-member =
    # pointer (distinct ``_aI`` / ``_aI_o`` names; both memlet the same array
    # so codegen aliases them); scalar = by-value ``_aI``; MPI communicator =
    # by-value ``opaque(MPI_Comm)``; a shape-only free symbol has no container
    # and is referenced by name.  ``logical_terms`` is one entry per *signature*
    # arg ((``'lit'``, term) or (``'aos'``, gid)); an aos group becomes one
    # ``(void*)&buffer`` C argument.
    in_conns: list = []
    out_conns: list = []
    ptr_of: dict = {}
    comm_conns: set = set()
    edges: list[CallEdge] = []
    logical_terms: list[CallTerm] = []
    # gid -> [(ctype, n_elems, in_conn|None, out_conn|None, shape)]; n_elems
    # == 1 for a scalar member, else the member array's total element count.
    # ``shape`` is the SDFG-array shape tuple (sympy expressions), used
    # when ``sig.dynamic_extents_abi`` and ``n_elems == 0`` to prepend
    # one ``int`` extent per dim before the leaf pointer.
    group_members: dict[int, list[MemberSlot]] = defaultdict(list)
    # Per-``logical_terms``-position record for ``kind=ARRAY`` args
    # whose connected SDFG array carries a symbolic shape; consumed by
    # the body / decl-types builders when ``sig.dynamic_extents_abi`` is
    # true so each such pointer arg gets one ``int`` extent per dim
    # prepended (the C ABI :func:`emit_bind_c_shim` exports).  Maps the
    # logical-term position to ``(shape_tuple,)``.
    array_shape_at_term: dict = {}
    extent_only_leaves = _value_record_companion_names(builder)
    prev_gid = None
    for i, (kind, _dtype, intent, gid) in enumerate(plan):
        name = names[i]
        if gid is not None:
            desc = ctx.sdfg.arrays.get(name)
            if desc is None:
                # A marshalled struct member the caller reads only as a SCALAR
                # SYMBOL (an array extent / loop bound), so the bridge promoted
                # it to ``sdfg.symbols`` rather than minting an SDFG array
                # (ICON's ``t_patch%nlev`` / ``%nblks_e`` / ``%id`` -- used by
                # the callee, but never as data on the caller side).  It crosses
                # the C ABI BY VALUE, exactly as the inner ``bind_c_shim``
                # declares a scalar struct member that is also an extent
                # (``<type>, value :: <flat>``) and as a non-aos free-symbol arg
                # already rides below.  Record a by-value leaf: no connector, no
                # memlet, the symbol rendered in-scope at emit time.
                if name in ctx.sdfg.symbols:
                    sym_dt = ctx.sdfg.symbols[name]
                    if group_c_abi.get(gid) is not CAbi.PER_MEMBER_SOA:
                        raise ValueError(
                            f"external {callee!r}: aos member {name!r} is a scalar "
                            f"symbol (extent / loop bound), which only the "
                            f"per_member_soa C ABI can forward by value; the "
                            f"aos_struct_ptr path needs a materialised array. "
                            f"Register this arg with c_abi=CAbi.PER_MEMBER_SOA."
                        )
                    group_members[gid].append(MemberSlot(sym_dt.ctype, 1, None, None, (), name))
                    if gid != prev_gid:
                        logical_terms.append(CallTerm(TermKind.STRUCT_GROUP, gid))
                    prev_gid = gid
                    continue
                raise ValueError(f"external {callee!r}: aos member {name!r} is not an SDFG array")
            dt = desc.dtype
            ctype = dt.ctype  # the member's concrete C scalar type (e.g. "double")
            # ``int(prod(shape))`` fails for symbolic shapes -- ICON's
            # dynamic-extent box members render their shape as symbol
            # products (``s_w_d0 * s_w_d1 * s_w_d2``).  The AoS pack/unpack
            # body for such a member is not statically computable; the
            # node is destined for ``inline_external`` rewrite before
            # codegen so the body is never emitted, but ``emit_call``
            # still needs a syntactically valid placeholder.  ``nel == 0``
            # signals "skip pack/unpack" -- handled by the body lines
            # below.
            shape = desc.shape
            if shape:
                try:
                    nel = int(prod(shape))
                except TypeError:
                    nel = 0
            else:
                nel = 1
            reads, writes = intent.reads, intent.writes
            cin, cout = f"_a{i}", f"_a{i}_o"
            if reads:
                in_conns.append(cin)
                ptr_of[cin] = dt
                edges.append(CallEdge(name, cin, False))
            if writes:
                out_conns.append(cout)
                ptr_of[cout] = dt
                edges.append(CallEdge(name, cout, True))
            group_members[gid].append(
                MemberSlot(
                    ctype,
                    nel,
                    cin if reads else None,
                    cout if writes else None,
                    tuple(shape) if shape else (),
                    None,
                    extent_only=name in extent_only_leaves,
                )
            )
            if gid != prev_gid:
                logical_terms.append(CallTerm(TermKind.STRUCT_GROUP, gid))
            prev_gid = gid
            continue
        prev_gid = None
        if name not in ctx.sdfg.arrays:
            logical_terms.append(CallTerm(TermKind.LITERAL, name))  # free symbol -- in scope
            continue
        if kind is ArgKind.COMM:
            ctx.sdfg.arrays[name].dtype = dace.dtypes.opaque("MPI_Comm")
            cin = f"_a{i}"
            in_conns.append(cin)
            comm_conns.add(cin)
            edges.append(CallEdge(name, cin, False))
            logical_terms.append(CallTerm(TermKind.LITERAL, cin))
            continue
        dt = ctx.sdfg.arrays[name].dtype
        if kind is ArgKind.ARRAY:
            reads, writes = intent.reads, intent.writes
            cin, cout = f"_a{i}", f"_a{i}_o"
            if reads:
                in_conns.append(cin)
                ptr_of[cin] = dt
                edges.append(CallEdge(name, cin, False))
            if writes:
                out_conns.append(cout)
                ptr_of[cout] = dt
                edges.append(CallEdge(name, cout, True))
            arr_shape = tuple(ctx.sdfg.arrays[name].shape)
            if sig.dynamic_extents_abi and _shape_is_symbolic(arr_shape):
                array_shape_at_term[len(logical_terms)] = arr_shape
            logical_terms.append(CallTerm(TermKind.LITERAL, cout if writes else cin))
        else:  # SCALAR
            cin = f"_a{i}"
            in_conns.append(cin)
            edges.append(CallEdge(name, cin, False))
            logical_terms.append(CallTerm(TermKind.LITERAL, cin))

    # Assemble the C body.  Per aos group, ``group_c_abi[gid]`` picks
    # the route:
    #   * ``aos_struct_ptr`` -- declare a local AoS buffer, pack its
    #     pointer members in (in/inout), pass ``&buffer``, then unpack
    #     out (out/inout) -- the SoA<->AoS cast lives entirely in this
    #     tasklet.  Today's default; the opaque-C-library shape.
    #   * ``per_member_soa`` -- forward each leaf member's connector
    #     directly to the external in marshal-expansion order; no AoS
    #     buffer, no pack/unpack copy.  Used for sibling-SDFG callees
    #     that already speak SoA (their ``bind_c_shim`` receives the
    #     per-member slots the marshal pass produced).
    body_lines: list = []
    call_args_c: list = []
    bufname: dict = {}
    for term_index, (term_kind, val) in enumerate(logical_terms):
        if term_kind is TermKind.LITERAL:
            shape = array_shape_at_term.get(term_index)
            if shape:
                for s in shape:
                    call_args_c.append(f"(int)({_sym2c(s)})")
            call_args_c.append(val)
            continue
        gid = val
        mems = group_members[gid]
        abi = group_c_abi.get(gid, CAbi.AOS_STRUCT_PTR)
        if abi is CAbi.PER_MEMBER_SOA:
            # Per-leaf pass-through: every leaf forwards its writable
            # connector when present (so codegen sees the write
            # dependency), else its readable one.  No struct buffer,
            # no copy in or out.  When the callee's ABI is
            # ``dynamic_extents_abi`` (a bind_c_shim'd sibling SDFG),
            # each dynamic-shape leaf (``nel == 0``) gets one ``int``
            # extent per dim prepended to feed the shim's
            # ``c_f_pointer`` shape constructor.
            for ct, nel, slot_in, slot_out, shape, by_value_sym, extent_only in mems:
                # A by-value symbol member (an extent / loop bound the caller
                # never materialised as an array) rides its in-scope value,
                # matching the inner shim's ``<type>, value`` slot -- no
                # connector, no extent prefix.  EXCEPT when the callee shim
                # takes this member as a ``type(c_ptr), value`` POINTER (it
                # reads the member as struct data via ``c_f_pointer``, e.g. a
                # grid dim the caller promoted to a symbol but the callee did
                # not): then materialise the value in a scratch cell and pass
                # its ADDRESS, so the callee dereferences a real int rather than
                # the value reinterpreted as an address.  The marshal conforms
                # to the callee shim's per-member ABI (``scalar_pointer_members``).
                if by_value_sym is not None:
                    if by_value_sym in sig.callee_ptr_scalar_members:
                        scratch = f"_pv_{by_value_sym}"
                        body_lines.append(f"{ct} {scratch} = ({ct})({_sym2c(by_value_sym)});")
                        call_args_c.append(f"&{scratch}")
                    else:
                        call_args_c.append(f"({ct})({_sym2c(by_value_sym)})")
                    continue
                tok = slot_out if slot_out is not None else slot_in
                if sig.dynamic_extents_abi and nel == 0 and shape:
                    # The inner bind_c_shim takes a ``<flat>_lb<i>`` lower-bound
                    # slot ahead of each dynamic member's extent (bind_c_shim
                    # ``_emit_struct_members_recursive``), so the marshal forwards
                    # the leaf's lower bound then its extent, per dim.  The lower
                    # bound IS the outer SDFG's ``offset_<extent-sym>`` symbol.  It
                    # must be forwarded exactly when it is a genuinely FREE symbol
                    # -- a caller-supplied bound the outer never resolved to a
                    # constant (``builder.offset_values[...] is None``): that is a
                    # real dynamic array member whose bound only the caller knows,
                    # and the inner shim mints an ``_lb`` slot for it.
                    # ``offset_<s>`` is transiently in ``sdfg.symbols`` for EVERY
                    # array before pruning, so the free-value test -- not mere
                    # symbol membership -- is the exact outer<->inner discriminator.
                    #
                    # Forward the ``_lb`` slot for a free offset (unknown caller
                    # bound, bound via ``lbound`` at call time) or an
                    # authoritative non-1 constant (e.g. an in-TU
                    # ``allocate(arr(-13:7))`` bound). Folded literals no
                    # longer occur (the bridge never folds them since issue
                    # #26), so a non-1 constant here is always authoritative.
                    #
                    # EXCEPT a value-record AoR companion (``pnc_v1``,
                    # ``extent_only``): ``bind_c_shim`` reconstructs it
                    # extent-only at 1-based bounds, so forwarding its (free)
                    # offset would desync the slot count by one per record
                    # dim per field.  Its SDFG offset stays free for direct
                    # calls; only the callback marshal suppresses it.
                    for s in shape:
                        off = f"offset_{s}"
                        if off in builder.offset_values and not extent_only:
                            ov = builder.offset_values[off]
                            if ov is None or (isinstance(ov, int) and ov != 1):
                                call_args_c.append(f"(int)({off if ov is None else ov})")
                        call_args_c.append(f"(int)({_sym2c(s)})")
                call_args_c.append(tok)
            continue
        # ``aos_struct_ptr`` path (today's default).
        buf = f"_aosbuf{gid}"
        bufname[gid] = buf
        # One struct field per member: ``T mK;`` (scalar) or ``T mK[N];``
        # (array).  The field layout mirrors the Fortran derived type, so the
        # external's AoS pointer addresses the same contiguous bytes.
        # ``nel == 0`` is the dynamic-shape sentinel: AoS pack/unpack for
        # that member is statically unrenderable and the node is destined
        # for ``inline_external`` rewrite before codegen.  Render the field
        # as a pointer placeholder so the surrounding struct stays well-
        # formed and skip the pack/unpack lines below.
        fields = " ".join(
            (f"{ct} m{k};" if nel == 1 else f"{ct}* m{k};" if nel == 0 else f"{ct} m{k}[{nel}];")
            for k, (ct, nel, _, _, _, _, _) in enumerate(mems)
        )
        body_lines.append(f"struct {{ {fields} }} {buf};")
        for k, (_ct, nel, slot_in, _slot_out, _shape, _sym, _eo) in enumerate(mems):
            if slot_in is None or nel == 0:
                continue
            if nel == 1:
                body_lines.append(f"{buf}.m{k} = (*{slot_in});")
            else:
                body_lines.append(f"for (int _i = 0; _i < {nel}; ++_i) {buf}.m{k}[_i] = {slot_in}[_i];")
        call_args_c.append(f"(void*)(&{buf})")
    # Forward Fortran module globals across the C ABI: read each
    # ``__<module>_MOD_<member>`` symbol directly from the OUTER
    # library's BSS (where the outer's wrapper has already written
    # it from the caller's args via the existing ``use ...`` import
    # path) and append the value to the call.  The matching
    # ``bind_c_shim`` slot writes the INNER library's copy so the
    # callee sees the same value.  See ``ExternalSignature.
    # module_symbol_forward`` for the rationale (per-library
    # Fortran-module-globals issue).  Pulled into a separate prefix
    # list so the ``extern`` declarations for each ``__<mod>_MOD_<mem>``
    # symbol get rendered once just before the call.
    module_extern_decls: list = []
    for module, member, dtype, rank in sig.module_symbol_forward:
        sym = f"__{module}_MOD_{member}"
        fwd_ct = C_TYPES.get(dtype)
        if fwd_ct is None:
            raise ValueError(
                f"external {callee!r}: unsupported module_symbol_forward dtype {dtype!r} for ``{module}::{member}``"
            )
        if rank == 0:
            # gfortran emits the scalar BSS as a ``<ctype>``.  Pass the
            # value by value.  ``extern`` (no language linkage --
            # the body declarations are inside a function scope where
            # ``extern "C"`` is illegal; the symbol's ABI is fixed by
            # gfortran's mangling regardless).
            module_extern_decls.append(f"extern {fwd_ct} {sym};")
            call_args_c.append(sym)
        else:
            # Rank-N module array: gfortran emits a flat BSS region;
            # the symbol decays to a pointer, which the C ABI takes
            # directly.
            module_extern_decls.append(f"extern {fwd_ct} {sym}[];")
            call_args_c.append(sym)
    body_lines = module_extern_decls + body_lines
    body_lines.append(f"{sig.c_name}({', '.join(call_args_c)});")
    # AoS-struct-ptr copy-out (per_member_soa needs no unpack: writes
    # land in the connector directly via the call).
    for gid, mems in group_members.items():
        if group_c_abi.get(gid, CAbi.AOS_STRUCT_PTR) is not CAbi.AOS_STRUCT_PTR:
            continue
        for k, (_ct, nel, _slot_in, slot_out, _shape, _sym, _eo) in enumerate(mems):
            if slot_out is None or nel == 0:
                continue
            if nel == 1:
                body_lines.append(f"(*{slot_out}) = {bufname[gid]}.m{k};")
            else:
                body_lines.append(f"for (int _i = 0; _i < {nel}; ++_i) {slot_out}[_i] = {bufname[gid]}.m{k}[_i];")

    # Build the ``extern "C"`` declaration at the call site so an
    # ``Arg(kind=AOS, c_abi=PER_MEMBER_SOA)`` arg expands to its
    # actual leaf signature (one ``<ctype>*`` per leaf member, in
    # marshal-expansion order).  An ``aos_struct_ptr`` group keeps the
    # single ``void*`` shape; any non-aos arg lifts its
    # ``Arg.c_decl_type()`` verbatim.  When the callee's ABI is
    # ``dynamic_extents_abi``, each dynamic-shape leaf (per_member_soa
    # member with ``nel == 0`` or ``kind=ARRAY`` with symbolic
    # shape) is prefixed with one ``int`` per dim -- matching the
    # extents the body emission prepends.
    decl_types: list = []
    sig_arg_iter = iter(sig.args)
    cur_sig_arg: Arg | None = next(sig_arg_iter, None)
    last_gid_seen = None
    last_member_idx = -1
    plan_term_index = -1  # mirrors ``logical_terms`` indexing for non-aos
    for _kind, _dtype, _intent, gid in plan:
        if gid is None:
            plan_term_index += 1
            term_shape = array_shape_at_term.get(plan_term_index)
            if term_shape:
                decl_types.extend(["int"] * len(term_shape))
            assert cur_sig_arg is not None
            decl_types.append(cur_sig_arg.c_decl_type())
            cur_sig_arg = next(sig_arg_iter, None)
            last_gid_seen = None
            last_member_idx = -1
            continue
        if gid != last_gid_seen:
            plan_term_index += 1
            last_gid_seen = gid
            last_member_idx = -1
            cur_sig_arg = next(sig_arg_iter, None)  # consume the aos sig arg
        last_member_idx += 1
        if group_c_abi.get(gid) is CAbi.PER_MEMBER_SOA:
            ct, nel, _cin, _cout, shape, by_value_sym, extent_only = group_members[gid][last_member_idx]
            # A by-value symbol member is a scalar C arg (no ``*``, no
            # extent prefix) -- matches the inner shim's ``value`` slot -- UNLESS
            # the callee shim takes it as a ``type(c_ptr), value`` POINTER, where
            # the body passes ``&scratch`` (mirror the body's materialisation).
            if by_value_sym is not None:
                decl_types.append(f"{ct}*" if by_value_sym in sig.callee_ptr_scalar_members else ct)
                continue
            if sig.dynamic_extents_abi and nel == 0 and shape:
                # One ``int`` per dim for the extent, plus one more ahead of it
                # for the lower bound whenever the leaf is a genuine dynamic
                # member: a FREE offset (caller-supplied true bound) or an
                # authoritative non-1 constant (e.g. in-TU allocation). A
                # value-record AoR companion (``extent_only``) gets extent
                # only -- mirror of the body marshal, so the decl arg count
                # matches the inner shim's slot sequence.
                for s in shape:
                    off = f"offset_{s}"
                    if off in builder.offset_values and not extent_only:
                        ov = builder.offset_values[off]
                        if ov is None or (isinstance(ov, int) and ov != 1):
                            decl_types.append("int")
                    decl_types.append("int")
            decl_types.append(f"{ct}*")
        elif last_member_idx == 0:  # aos_struct_ptr: emit once per group
            decl_types.append("void *")
    # ``module_symbol_forward`` values append AFTER every other arg
    # in the same order ``bind_c_shim`` declares them, so the inner
    # shim's signature lines up with what we pass here.  Scalars
    # ride by value (``int`` / ``double`` / ...); rank-N module
    # arrays decay to the matching pointer (``<ct>*``) on the C ABI.
    for module, member, dtype, rank in sig.module_symbol_forward:
        fwd_ct = C_TYPES.get(dtype)
        if fwd_ct is None:
            raise ValueError(
                f"external {callee!r}: unsupported module_symbol_forward dtype {dtype!r} for ``{module}::{member}``"
            )
        decl_types.append(f"{fwd_ct}*" if rank > 0 else fwd_ct)
    c_decl = f'extern "C" void {sig.c_name}({", ".join(decl_types) or "void"});'

    body_text = "\n".join(body_lines)
    # Symbols the call string forwards (dynamic-member extents + lower bounds).
    # A PASS-THROUGH array member (never indexed in this SDFG, only handed to the
    # callee) contributes an ``offset_<arr>_d<i>`` that appears ONLY here, so
    # record it as a node dependency; otherwise the unused-symbol prune drops it
    # and the emitted call references an undeclared symbol.  Intersect with the
    # SDFG's known symbols / registered offsets so C keywords, connectors and the
    # callee name never leak in.
    ext_syms = sorted(
        s for s in set(re.findall(r"[A-Za-z_]\w*", body_text)) if s in ctx.sdfg.symbols or s in builder.offset_values
    )
    node = ExternalCall(
        name=f"_ext_{callee}_{builder.nid()}",
        c_name=sig.c_name,
        c_decl=c_decl,
        body=body_text,
        symbol_deps=ext_syms,
        inputs=in_conns,
        outputs=out_conns,
    )
    state.add_node(node)

    import dace.data as _dd

    from dace_fortran.builder.access import acc as _acc
    from dace_fortran.builder.emit_tasklet import ensure_view_writeback_link

    for name, conn, writes in edges:
        # Comm: by-value opaque scalar (subset '0', single element).
        mem = Memlet(data=name, subset="0") if conn in comm_conns else Memlet.from_array(name, ctx.sdfg.arrays[name])
        # A whole-array POINTER rebind (``fld => tgt``) reaches an external
        # as a View of its target (the velocity-binding shallow-pass pattern).
        # A View access node needs the canonical source <-> view linking edge
        # or ``get_view_edge`` rejects it; reuse the same read-side (``acc``)
        # and write-back (``ensure_view_writeback_link``) helpers the tasklet
        # emitter uses so the external reads / writes the target in place.
        is_view = isinstance(ctx.sdfg.arrays.get(name), _dd.View)
        if not writes:
            rnode = _acc(builder, state, name) if is_view else state.add_read(name)
            state.add_memlet_path(rnode, node, dst_conn=conn, memlet=mem)
        else:
            wnode = state.add_write(name)
            state.add_memlet_path(node, wnode, src_conn=conn, memlet=mem)
            if is_view:
                ensure_view_writeback_link(builder, state, wnode, name)

    # Array connectors carry a pointer; data scalars stay by-value;
    # ``comm`` connectors carry ``opaque(MPI_Comm)`` by value (matches
    # the C ``MPI_Comm`` parameter type the shim declares).
    def _retype_in(c: str, d: dtypes.typeclass | None) -> dtypes.typeclass | None:
        if c in ptr_of:
            return dace.pointer(ptr_of[c])
        if c in comm_conns:
            return dace.dtypes.opaque("MPI_Comm")
        return d

    node.in_connectors = {c: _retype_in(c, d) for c, d in node.in_connectors.items()}
    node.out_connectors = {c: dace.pointer(ptr_of[c]) for c, d in node.out_connectors.items()}


def emit_reduce(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """``target = sum(src)`` (and product / minval / maxval) lowered as a
    DaCe ``standard.Reduce`` library node via
    ``state.add_reduce(wcr, axes, identity)``.

    ``axes=None`` reduces all dimensions (whole-array scalar result); a
    non-empty ``reduce_axes`` list reduces along those dims only.

    When ``n.target_is_array`` is true and ``n.accesses[0]`` carries a
    write AccessInfo (LHS was ``res(i) = MINVAL(...)``), the output
    memlet covers only that element  --  otherwise multiple reductions
    in the same routine all write through the whole destination and
    the last one wins.
    """
    if not emit_symbol_target_via_transient(builder, ctx, n, region, _emit_reduce):
        _emit_reduce(builder, ctx, n, region)


def _emit_reduce(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    from dace_fortran.builder.access import build_memlet_index

    state = ctx.flush_and_ensure(builder, region)

    slab = section_alias_slab(builder, ctx, n.reduce_src)
    src_name = slab[0] if slab else n.reduce_src
    src_desc = ctx.sdfg.arrays.get(src_name)
    if src_desc is None:
        raise RuntimeError(f"reduction source {src_name!r} not registered as SDFG data")
    axes = list(n.reduce_axes) if n.reduce_axes else None

    # DaCe's Reduce expects a value (or None) for ``identity``.  The
    # bridge emits the float-extreme identities as bare ``inf`` /
    # ``-inf`` (so the section-reduce init tasklet renders to a valid
    # ``INFINITY`` C++ literal); patch the eval namespace so this
    # whole-array path resolves them too.
    #
    # Fortran spec: ``MINVAL`` / ``MAXVAL`` on an empty array returns
    # ``HUGE(x)`` / ``-HUGE(x)`` (the dtype's representable extreme),
    # not ``+/-inf``.  Substitute the identity per destination dtype so
    # the empty-array case matches gfortran exactly and the integer
    # path doesn't truncate ``inf`` to a garbage int.
    import numpy as np

    tgt_desc = ctx.sdfg.arrays[n.target]
    identity_val = None
    if n.reduce_identity:
        identity_val = _parse_reduce_identity(n.reduce_identity)
        if identity_val in (math.inf, -math.inf):
            np_dt: np.dtype[Any] = tgt_desc.dtype.as_numpy_dtype()
            if np.issubdtype(np_dt, np.integer):
                iinfo = np.iinfo(cast("np.dtype[np.integer[Any]]", np_dt))
                identity_val = iinfo.max if identity_val == math.inf else iinfo.min
            elif np.issubdtype(np_dt, np.floating):
                finfo = np.finfo(np_dt)
                identity_val = float(finfo.max if identity_val == math.inf else finfo.min)

    src_access = acc(builder, state, src_name)
    tgt_access = acc(builder, state, n.target)

    write_acc = next((ac for ac in n.accesses if ac.is_write), None) if n.accesses else None
    if n.target_is_array and write_acc is not None and write_acc.index_exprs:
        subset = build_memlet_index(builder, n.target, write_acc, iter_map={})
        out_memlet = Memlet(f"{n.target}[{subset}]")
    else:
        out_memlet = Memlet.from_array(n.target, tgt_desc)

    # Section source (``MINVAL(kmin(iv, :))`` row / ``m(:, j)`` column): reduce a
    # VIEW of the section instead of the whole parent.  The bridge passes the
    # section's 0-based per-dim subset in ``options['src_subset']``; build a View
    # whose shape = the ranged dims' extents and whose strides = the PARENT's
    # strides for those dims (so a row keeps its column-major stride, a column
    # stays contiguous), link ``parent[subset] -> view``, and reduce the view.
    opts = dict(n.options) if n.options else {}
    src_subset = opts.get("src_subset", slab[1] if slab else "")
    input_node, input_memlet = src_access, Memlet.from_array(src_name, src_desc)
    if src_subset:
        import dace

        from dace_fortran.builder.access import resolve_full_dim_markers

        parts = resolve_full_dim_markers([p.strip() for p in src_subset.split(",")], [str(s) for s in src_desc.shape])
        view_shape, view_strides = [], []
        for d, s in enumerate(parts):
            if ":" in s:
                if s.count(":") > 1:
                    raise NotImplementedError(f"reduction over the strided section {src_name}[{src_subset}]")
                lo, hi = s.split(":")[0], s.split(":")[1]
                view_shape.append(dace.symbolic.pystr_to_symbolic(f"({hi}) - ({lo})"))
                view_strides.append(src_desc.strides[d])
        view_name = f"{src_name}_redview_{builder.nid()}"
        ctx.sdfg.add_view(view_name, view_shape, src_desc.dtype, strides=view_strides or [1])
        view_desc = ctx.sdfg.arrays[view_name]
        input_node = state.add_access(view_name)
        input_memlet = Memlet.from_array(view_name, view_desc)
        view_full = ", ".join(f"0:{s}" for s in view_shape)
        state.add_edge(
            src_access,
            None,
            input_node,
            "views",
            Memlet(data=src_name, subset=", ".join(parts), other_subset=view_full),
        )

    # Fortran logical reductions ALL / ANY get their own library nodes
    # (``AllNode`` / ``AnyNode``) instead of a bare ``Reduce`` -- they own
    # the Fortran identity (true / false) and offer a short-circuit
    # expansion alongside the parallel reduction.  Detected from the wcr
    # lambda body the bridge's ``kRedTable`` emits (``a and b`` / ``a or
    # b``); every other reduction (sum / product / minval / maxval) stays
    # on ``state.add_reduce``.
    _body = n.reduce_wcr.split(":", 1)[-1].strip() if ":" in n.reduce_wcr else ""
    _logical_op = "all" if _body == "a and b" else "any" if _body == "a or b" else None
    if _logical_op is not None:
        from dace.libraries.standard.nodes import AllNode, AnyNode

        cls = AllNode if _logical_op == "all" else AnyNode
        # ``reduce_axes`` is 0-based; AllNode/AnyNode want the Fortran
        # 1-based ``dim`` (-1 = whole-array collapse to a scalar).
        dim = (n.reduce_axes[0] + 1) if n.reduce_axes else -1
        node = cls(f"{_logical_op}_{n.target}_{builder.nid()}", dim=dim)
        state.add_node(pin_sequential(node))
        state.add_edge(input_node, None, node, input_connector(cls), input_memlet)
        state.add_edge(node, output_connector(cls), tgt_access, None, out_memlet)
        return

    reduce_in, reduce_out = extended.reduce_connectors()
    red = pin_sequential(state.add_reduce(n.reduce_wcr, None if src_subset else axes, identity_val))
    state.add_edge(input_node, None, red, reduce_in, input_memlet)
    state.add_edge(red, reduce_out, tgt_access, None, out_memlet)


def _emit_terminator_block(
    builder: SDFGBuilder, ctx: Ctx, region: ControlFlowRegion, block_cls: type, prefix: str
) -> None:
    """Add a leaf control-flow terminator (``BreakBlock`` /
    ``ReturnBlock``) to ``region``, wired from ``ctx.cur`` -- or marked
    the region's start block when the terminator is its first statement.

    :param block_cls: the DaCe terminator block class to instantiate.
    :param prefix: node-name prefix (``break`` / ``return``).
    """
    ctx.flush(builder, region)
    is_start = ctx.cur is None
    blk = block_cls(f"{prefix}_{builder.nid()}")
    region.add_node(blk, is_start_block=is_start)
    if ctx.cur is not None:
        region.add_edge(ctx.cur, blk, InterstateEdge())
    ctx.cur = blk


def emit_break(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Fortran ``EXIT`` -> ``BreakBlock`` added to the current region.
    The block is a leaf and implicitly transfers control to the nearest
    enclosing loop's exit edge at codegen time.  When the break is the
    region's first block (a branch body whose only statement is
    ``exit``), it becomes the region's start block.
    """
    from dace.sdfg.state import BreakBlock

    _emit_terminator_block(builder, ctx, region, BreakBlock, "break")


def emit_return(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Fortran ``RETURN`` -> ``ReturnBlock``.  Added to the current region
    so RETURNs nested inside a loop or conditional get placed correctly;
    codegen still emits a plain ``return`` that bails out of the whole
    subroutine.
    """
    from dace.sdfg.state import ReturnBlock

    _emit_terminator_block(builder, ctx, region, ReturnBlock, "return")
