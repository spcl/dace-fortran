# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Library-node and terminator emitters: flush pending scalars, ensure a state, add the node, attach edges."""

from __future__ import annotations

import copy
import dataclasses
import importlib
import math
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from enum import Enum
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import dace.symbolic
from dace import InterstateEdge, Memlet, dtypes
from dace.subsets import Range

from dace_fortran.builder.access import (
    acc,
    collect_indirect_in,
    ensure_view_writeback_link,
    iter_view_dim_map,
    may_overlap,
    shares_storage,
    storage_names,
    write_node,
)
from dace_fortran.builder.emit_cfg import materialize_indirect_syms
from dace_fortran.builder.emit_tasklet import ensure_view_read_link
from dace_fortran.builder.records import NodeLike, SyntheticNode
from dace_fortran.dace_types import MapRanges, connectors, input_connector, output_connector
from dace_fortran.external import C_TYPES, Arg, ArgKind, CAbi, ExternalCall, Intent, lookup_external

if TYPE_CHECKING:
    from dace.sdfg.nodes import AccessNode, LibraryNode, Node
    from dace.sdfg.sdfg import SDFG
    from dace.sdfg.state import ControlFlowRegion, SDFGState

    from dace_fortran.builder import SDFGBuilder
    from dace_fortran.builder.context import Ctx


def pin_sequential[N: LibraryNode](node: N) -> N:
    """Pin a compute library node to ``Sequential`` and return it. Bridge output is single-threaded by contract, and
    ``Default`` infers ``CPU_Multicore``, the source of every accidental ``omp parallel for``.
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
    """Bytes of one real component of ``dtype``: Fortran promotes mixed pairs by real-part kind, not element size."""
    return dtype.bytes // 2 if dtype.is_complex() else dtype.bytes


def dot_promotion_dtype(operand_dtypes: Sequence[Any]) -> Any:
    """The dtype Fortran evaluates ``DOT_PRODUCT`` at: the largest REAL-part kind, complex iff an operand is complex.

    ``dtype.bytes`` would pick ``COMPLEX(4)`` for ``REAL(8) x COMPLEX(4)`` and accumulate the reals in float32.
    Without a complex operand the widest operand's dtype is returned.
    """
    kind = max(_real_part_kind_bytes(t) for t in operand_dtypes)
    if not any(t.is_complex() for t in operand_dtypes):
        return max(operand_dtypes, key=_real_part_kind_bytes)
    return dtypes.complex128 if kind > 4 else dtypes.complex64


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


def _slab_operand(builder: SDFGBuilder, ctx: Ctx, name: str, subset: str) -> tuple[str, str]:
    """``(array, subset)`` that the operand ``name[subset]`` reads: ``subset`` of a ``section_alias`` dummy is composed
    with the dummy's slab of its source.

    :raises NotImplementedError: ``subset`` does not have the dummy's rank.
    """
    slab = section_alias_slab(builder, ctx, name)
    if slab is None:
        return name, subset
    source, slab_subset = slab
    if not subset:
        return source, slab_subset
    inner = Range.from_string(subset).ranges
    kept = [d for d in iter_view_dim_map(builder.arrays[name].view_dim_map) if d.dummy_dim is not None]
    if len(inner) != len(kept):
        raise NotImplementedError(f"cannot compose {name}[{subset}] with the section {source}[{slab_subset}] it names")
    ranges = list(Range.from_string(slab_subset).ranges)
    # The slab starts at 0 in every kept dimension, so a position in the dummy is the same position in the slab.
    for src_dim, _, dummy_dim in kept:
        ranges[src_dim] = inner[cast(int, dummy_dim)]
    return source, str(Range(ranges))


def _read_without_fixed_dims(
    builder: SDFGBuilder, ctx: Ctx, state: SDFGState, alias: str, source: str, subset: str, node: LibraryNode, conn: str
) -> None:
    """Read ``source[subset]``, an operand in the section dummy ``alias``, through a view of the dummy's rank: a node
    that takes every dimension of its memlet would otherwise count the fixed ones."""
    desc = ctx.sdfg.arrays[source]
    ranges = Range.from_string(subset)
    kept = [d.src_dim for d in iter_view_dim_map(builder.arrays[alias].view_dim_map) if d.dummy_dim is not None]
    sizes = ranges.size()
    view = f"{alias}_slab_{builder.nid()}"
    strides = [cast(Any, desc.strides[d]) * ranges.ranges[d][2] for d in kept]
    ctx.sdfg.add_view(view, [sizes[d] for d in kept], desc.dtype, strides=strides)
    view_node = state.add_access(view)
    state.add_edge(acc(builder, state, source), None, view_node, "views", Memlet(data=source, subset=ranges))
    state.add_edge(view_node, None, node, conn, Memlet.from_array(view, ctx.sdfg.arrays[view]))


def _vector_window(builder: SDFGBuilder, ctx: Ctx, name: str, subset: str, count: str, inc: str) -> str:
    """The ``count`` elements, ``inc`` apart, that a BLAS routine reads of the vector starting at ``name[subset]``.

    The subset stays as it is when ``count`` is provably all of it.

    :raises NotImplementedError: a literal increment below 1, or a vector that visibly runs past the
        dimension it starts in.
    """
    if not inc.isdecimal() or int(inc) == 0:
        raise NotImplementedError(f"ddot: the increment {inc!r} on {name!r} is not a positive literal")
    if slab := section_alias_slab(builder, ctx, name):
        sizes = Range.from_string(slab[1]).size()
        kept = iter_view_dim_map(builder.arrays[name].view_dim_map)
        shape = [sizes[d.src_dim] for d in kept if d.dummy_dim is not None]
    else:
        shape = list(ctx.sdfg.arrays[name].shape)
    ranges: list[Any] = list(Range.from_string(subset).ranges) if subset else [(0, e - 1, 1) for e in shape]
    taken = Range(ranges).size()
    length: Any = dace.symbolic.pystr_to_symbolic(count)
    total: Any = dace.symbolic.pystr_to_symbolic(str(math.prod(taken)))
    element = all(size == 1 for size in taken)
    if inc == "1" and not element and (total - length).simplify() == 0:
        return subset
    axis = next((i for i, size in enumerate(taken) if size != 1), 0)
    begin, end, stride = ranges[axis]
    last = begin + (length - 1) * stride * int(inc)
    limit = shape[axis] - 1 if element else end
    if (last - limit).is_number and last > limit:
        raise NotImplementedError(f"ddot: {count} elements of {name!r} run past the dimension they start in")
    ranges[axis] = (begin, last, stride * int(inc))
    return str(Range(ranges))


#: The BLAS routines ``ddot`` and ``sdot`` read a complex array as twice as many reals.
REAL_PART_DTYPES = {dace.complex64: dace.float32, dace.complex128: dace.float64}


def _read_blas_vector(
    builder: SDFGBuilder,
    ctx: Ctx,
    state: SDFGState,
    name: str,
    subset: str,
    count: str,
    inc: str,
    node: LibraryNode,
    conn: str,
) -> None:
    """Read the ``count`` elements, ``inc`` apart, from ``name[subset]`` on, through a view. For an increment known only
    at run time, whose memlet step would give ``ceiling(.../inc)`` elements, and for a complex array, read as reals.

    :raises NotImplementedError: a complex array whose elements are not read one after the other.
    """
    name, subset = _slab_operand(builder, ctx, name, subset)
    desc = ctx.sdfg.arrays[name]
    ranges: list[Any] = list(Range.from_string(subset).ranges) if subset else [(0, e - 1, 1) for e in desc.shape]
    axis = next((i for i, size in enumerate(Range(ranges).size()) if size != 1), 0)
    view = f"{name}_ddot_{builder.nid()}"
    stride = desc.strides[axis] * ranges[axis][2] * dace.symbolic.pystr_to_symbolic(inc)
    dtype: Any = desc.dtype
    if dtype in REAL_PART_DTYPES:
        if stride != 1:
            raise NotImplementedError(
                f"ddot: the complex array {name!r} is read as reals with a stride of {stride} elements, only "
                "consecutive elements are lowered"
            )
        dtype = REAL_PART_DTYPES[dtype]
    ctx.sdfg.add_view(view, [dace.symbolic.pystr_to_symbolic(count)], dtype, strides=[stride])
    view_node = state.add_access(view)
    start = Range([(begin, begin, 1) for begin, _, _ in ranges])
    state.add_edge(acc(builder, state, name), None, view_node, "views", Memlet(data=name, subset=start))
    state.add_edge(view_node, None, node, conn, Memlet.from_array(view, ctx.sdfg.arrays[view]))


def _require_positive(builder: SDFGBuilder, ctx: Ctx, region: ControlFlowRegion, incs: Sequence[str]) -> None:
    """Abort at run time on an increment below 1, which a view cannot walk as BLAS does."""
    state = ctx.new_state(builder, region)
    condition = " or ".join(f"({inc}) < 1" for inc in incs)
    # fflush: abort does not flush stdio
    message = "ddot: an increment held in a variable must be positive"
    code = f"if {condition}:\n    printf('{message}\\n')\n    fflush(0)\n    abort()\n"
    state.add_tasklet(f"guard_{builder.nid()}", {}, {}, code).side_effects = True
    ctx.new_state(builder, region)


def _merge_window(ctx: Ctx, names: Sequence[str]) -> str:
    """The subset every non-scalar operand and the target of a MERGE are accessed with, or ``""`` for whole arrays.

    ``MergeLibraryNode`` needs extents spelled alike, which a re-ALLOCATEd target (``w_alloc1_d0``) against sources of
    extent 3 is not. ``Min`` of the spellings is the Fortran extent for conforming shapes and stays in bounds otherwise.

    :raises NotImplementedError: two different literal extents, which only a re-allocating assignment can produce.
    """
    shapes = [tuple(ctx.sdfg.arrays[name].shape) for name in names]
    extents = [dict.fromkeys(axis) for axis in zip(*(s for s in shapes if any(e != 1 for e in s)), strict=True)]
    if all(len(axis) == 1 for axis in extents):
        return ""
    if any(sum(not dace.symbolic.issymbolic(e) for e in axis) > 1 for axis in extents):
        raise NotImplementedError(f"MERGE into {names[-1]!r} of another shape re-allocates it, which is not lowered")
    return ", ".join(f"0:{dace.symbolic.pystr_to_symbolic(f'Min({", ".join(map(str, axis))})')}" for axis in extents)


def add_copy_node(builder: SDFGBuilder, ctx: Ctx, state: SDFGState, src_name: str, tgt_name: str) -> None:
    """Add a ``CopyLibraryNode`` copying the whole array ``src_name`` into ``tgt_name`` in ``state``. Connector
    names come from the node class so this stays correct across libnode renames."""
    from dace.libraries.standard.nodes import CopyLibraryNode

    src_slab = section_alias_slab(builder, ctx, src_name)
    tgt_slab = section_alias_slab(builder, ctx, tgt_name)
    cp = CopyLibraryNode(name=f"copy_{tgt_name}_{builder.nid()}")
    state.add_node(cp)
    if src_slab or tgt_slab:
        src_data, src_subset = src_slab or (src_name, None)
        tgt_data, tgt_subset = tgt_slab or (tgt_name, None)
        src_memlet = Memlet(data=src_data, subset=src_subset) if src_subset else whole_memlet(ctx, src_data)
        tgt_memlet = Memlet(data=tgt_data, subset=tgt_subset) if tgt_subset else whole_memlet(ctx, tgt_data)
        state.add_edge(acc(builder, state, src_data), None, cp, input_connector(CopyLibraryNode), src_memlet)
        out_node = write_node(builder, state, tgt_data)
        state.add_edge(cp, output_connector(CopyLibraryNode), out_node, None, tgt_memlet)
        return

    src_desc = ctx.sdfg.arrays[src_name]
    tgt_desc = ctx.sdfg.arrays[tgt_name]
    # Fortran reads the whole right-hand side first, and a pointer can overlap its target.
    if shares_storage(builder, src_name, tgt_name):
        buffer, _ = ctx.sdfg.add_array(
            f"{src_name}_rhs", src_desc.shape, src_desc.dtype, transient=True, find_new_name=True
        )
        add_copy_node(builder, ctx, state, src_name, buffer)
        src_name, src_desc = buffer, ctx.sdfg.arrays[buffer]
    # A transient can carry its own ALLOCATE extent, so shape the destination memlet like the source.
    same_rank_diff_shape = len(src_desc.shape) == len(tgt_desc.shape) and list(src_desc.shape) != list(tgt_desc.shape)
    tgt_memlet = (
        Memlet.from_array(tgt_name, src_desc) if same_rank_diff_shape else Memlet.from_array(tgt_name, tgt_desc)
    )
    src_memlet = Memlet.from_array(src_name, src_desc)
    state.add_edge(acc(builder, state, src_name), None, cp, input_connector(CopyLibraryNode), src_memlet)
    state.add_edge(cp, output_connector(CopyLibraryNode), write_node(builder, state, tgt_name), None, tgt_memlet)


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
        tgt_access = write_node(builder, state, tgt_name)  # redirects to src via resolve
        state.add_edge(
            ms, output_connector(FillLibraryNode), tgt_access, None, Memlet(data=src_name, subset=slab_subset)
        )
        ctx.new_state(builder, region)
        return

    state = _state_for_whole_write(builder, ctx, region, tgt_name)
    tgt_desc = ctx.sdfg.arrays[tgt_name]

    ms = FillLibraryNode(name=f"memset_{tgt_name}_{builder.nid()}")
    state.add_node(ms)

    tgt_access = write_node(builder, state, tgt_name)
    state.add_edge(ms, output_connector(FillLibraryNode), tgt_access, None, Memlet.from_array(tgt_name, tgt_desc))
    ctx.new_state(builder, region)


def emit_symbol_target_via_transient(
    builder: SDFGBuilder,
    ctx: Ctx,
    n: NodeLike,
    region: ControlFlowRegion,
    emit: Callable[[SDFGBuilder, Ctx, NodeLike, ControlFlowRegion], None],
) -> bool:
    """Emit ``n`` whose target is a SYMBOL (``nct = MAXVAL(map)``): ``emit`` fills a one-element transient, and the
    symbol is assigned from it on the next interstate edge.

    :returns: ``False``, with nothing emitted, when the target is not a symbol.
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


def _conform_vectors_to_matrix(state: SDFGState, node: Any, target: Memlet) -> None:
    """Spell the vector extents of a matrix-vector ``MATMUL`` as the extents of its matrix.  Fortran requires them to
    be equal, but two assumed-shape dummies carry unrelated symbols, and DaCe's Gemv refuses extents it cannot match."""

    def extents(memlet: Memlet) -> list[tuple[int, Any]]:
        return [(dim, size) for dim, size in enumerate(cast(Range, memlet.subset).size()) if size != 1]

    operands = {edge.dst_conn: edge.data for edge in state.in_edges(node)}
    left, right = extents(operands["_a"]), extents(operands["_b"])
    if (len(left), len(right)) == (2, 1):
        rows, columns = (size for _, size in (reversed(left) if node.transA else left))
        vector, summed, kept = operands["_b"], columns, rows
    elif (len(left), len(right)) == (1, 2):
        rows, columns = (size for _, size in (reversed(right) if node.transB else right))
        vector, summed, kept = operands["_a"], rows, columns
    else:
        return
    for memlet, extent in ((vector, summed), (target, kept)):
        dims = extents(memlet)
        if len(dims) != 1 or dims[0][1] == extent:
            continue
        ranges = list(cast(Range, memlet.subset).ndrange())
        begin, _, step = cast(Any, ranges[dims[0][0]])
        ranges[dims[0][0]] = (begin, begin + (extent - 1) * step, step)
        window = Range(ranges)
        memlet.subset, memlet.volume = window, window.num_elements()


def emit_libcall(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """``target = matmul(a, b)`` / ``transpose(a)`` / ``dot_product(x, y)`` -> matching DaCe
    library node. ``MatMul`` specializes to GEMM/GEMV/Dot by operand rank."""
    if not emit_symbol_target_via_transient(builder, ctx, n, region, _emit_libcall):
        _emit_libcall(builder, ctx, n, region)


def symbolize_subset_indices(
    builder: SDFGBuilder, ctx: Ctx, region: ControlFlowRegion, subsets: list[str]
) -> list[str]:
    """``subsets`` with each data-dependent index (``g(idx(a) + 1, :)``) read into a symbol on an interstate edge, since
    a memlet subset can only name symbols. ``ctx.cur`` ends on the state the call goes into.
    """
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
    from dace_fortran.intrinsics import libnode_spec

    state = ctx.flush_and_ensure(builder, region)

    # ``MATMUL(TRANSPOSE(A), B)`` folds into ``transA``. The bridge emits only the A side.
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
    ctx.ensure(region)
    subsets = [*(n.call_arg_subsets or []), *("" for _ in n.call_args)]
    operands = [_slab_operand(builder, ctx, arg, sub) for arg, sub in zip(n.call_args, subsets, strict=False)]
    if any(may_overlap(builder, ctx.cur, n.target, n.target_subset or "", *operand) for operand in operands):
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

    # ``ddot`` states its length and increments, which ``DOT_PRODUCT`` leaves to its operands.
    blas = n.options if n.callee == "dot_product" and "blas_n" in (n.options or {}) else None
    incs = [blas["blas_incx"], blas["blas_incy"]] if blas else []
    *arg_subsets, target_subset, count, inc_x, inc_y = symbolize_subset_indices(
        builder,
        ctx,
        region,
        [*(n.call_arg_subsets or []), n.target_subset or "", blas["blas_n"] if blas else "", *(incs or ["", ""])],
    )
    state = ctx.cur
    # Operand position to the increment of an operand read through a view.
    strided: dict[int, str] = {}
    complex_as_reals = False
    if blas:
        for arg_i, (name, inc) in enumerate(zip(n.call_args, (inc_x, inc_y), strict=True)):
            is_complex = ctx.sdfg.arrays[_slab_operand(builder, ctx, name, "")[0]].dtype in REAL_PART_DTYPES
            complex_as_reals |= is_complex
            if inc.lstrip("-").isdecimal() and not is_complex:
                arg_subsets[arg_i] = _vector_window(builder, ctx, name, arg_subsets[arg_i], count, inc)
                continue
            if unbound := {str(sym) for sym in dace.symbolic.pystr_to_symbolic(inc).free_symbols} - set(
                ctx.sdfg.symbols
            ):
                raise NotImplementedError(f"ddot: the increment {inc!r} on {name!r} reads {unbound}, not a symbol")
            strided[arg_i] = inc
        if at_run_time := [inc for inc in strided.values() if not inc.lstrip("-").isdecimal()]:
            _require_positive(builder, ctx, region, at_run_time)
    state = _state_for_whole_write(builder, ctx, region, n.target)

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
        # ``options['shift']`` holds Python-syntax expressions, ``reduce_axes`` is 0-based.
        opts = n.options or {}
        shift_expr = opts.get("shift", None)
        shift = dace.symbolic.pystr_to_symbolic(shift_expr) if shift_expr else None
        dim = (n.reduce_axes[0] + 1) if n.reduce_axes else 1
        node = cls(f"{spec.name}_{n.target}_{builder.nid()}", dim=dim, shift=shift)
        # Promote the shift's free symbols, else a Scalar argument does not match at arglist time.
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
                    region.add_edge(ctx.cur, nxt, InterstateEdge(assignments={sym_name: f"{name}[0]"}))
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
        # Set ``transA`` / ``transB`` after construction: some DaCe versions reject them as keywords.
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
    if spec.node_cls == "Dot" and not blas and n.call_args and ctx.sdfg.arrays[first_arg].dtype.is_complex():
        node.conjugate = True
    state.add_node(pin_sequential(node))

    # call_arg_subsets parallels call_args: empty = whole array, else a DaCe-0-based subset
    # (e.g. "0:3"). Older bridge builds may leave it unpopulated.
    arg_subsets += [""] * (len(n.call_args) - len(arg_subsets))
    # ArgMin/ArgMax mask=True adds a _mask input connector not listed in _LIBCALL_CONNECTORS
    # (optional); append it here.
    effective_in_conns = list(in_conns)
    if has_mask:
        effective_in_conns.append("_mask")
    effective_args = list(n.call_args)
    # Operand promotion kind of a mixed-kind DOT_PRODUCT (None when no operand staging happened).
    common_dtype: Any = None
    if spec.node_cls == "Dot" and not complex_as_reals:
        # DOT_PRODUCT is a two-operand intrinsic: a node with any other arity is a malformed bridge node, and the
        # operand indexing below would silently read the wrong entries.
        if len(n.call_args) != 2:
            raise NotImplementedError("DOT_PRODUCT expects two operands")
        # Section aliases have no descriptor: resolve them before reading dtypes.
        for arg_i, src in enumerate(effective_args):
            effective_args[arg_i], arg_subsets[arg_i] = _slab_operand(builder, ctx, src, arg_subsets[arg_i])

        # The sum runs at the operand promotion kind, not the destination's: ``REAL(4) x REAL(8)`` accumulated in
        # float32 loses digits. See ``dot_promotion_dtype``.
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
                whole_memlet(ctx, converted),
            )
            effective_args[arg_i] = converted
            arg_subsets[arg_i] = ""

    if (
        spec.node_cls == "MergeLibraryNode"
        and not target_subset
        and all(a in ctx.sdfg.arrays for a in effective_args)
        and (window := _merge_window(ctx, [*effective_args, n.target]))
    ):
        arg_subsets = [window if any(e != 1 for e in ctx.sdfg.arrays[a].shape) else "" for a in effective_args]
        target_subset = window

    for arg_i, (conn, src, sub) in enumerate(zip(effective_in_conns, effective_args, arg_subsets, strict=False)):
        if arg_i in strided:
            _read_blas_vector(builder, ctx, state, src, sub, count, strided[arg_i], node, conn)
            continue
        alias = src
        src, sub = _slab_operand(builder, ctx, src, sub)
        src_desc = ctx.sdfg.arrays[src]
        if alias != src and type(node).operand_subsets == "exact":
            _read_without_fixed_dims(builder, ctx, state, alias, src, sub, node, conn)
            continue
        in_memlet = Memlet(f"{src}[{sub}]") if sub else Memlet.from_array(src, src_desc)
        state.add_edge(acc(builder, state, src), None, node, conn, in_memlet)

    # Element-designate dest (res1(1) = dot_product(...)): narrow the output memlet to one
    # element -- a whole-array memlet would fail validation for scalar-output libcalls.
    write_acc = next((ac for ac in n.accesses if ac.is_write), None)
    from dace_fortran.builder.access import build_memlet_index

    if target_subset:
        # ``target_subset`` is composed over the chain root, whose rank can exceed the innermost designate's. Fail here
        # rather than at validation.
        subset_rank = len(Range.from_string(target_subset))
        if subset_rank != len(tgt_desc.shape):
            raise NotImplementedError(
                f"{n.callee.upper()} destination subset {target_subset!r} has rank {subset_rank} but "
                f"{n.target!r} has rank {len(tgt_desc.shape)}"
            )
    if target_subset:
        dst_memlet = Memlet(f"{n.target}[{target_subset}]")
    elif write_acc is not None:
        dst_memlet = Memlet(f"{n.target}[{build_memlet_index(builder, n.target, write_acc, ctx.iter_map)}]")
    else:
        dst_memlet = Memlet.from_array(n.target, tgt_desc)
    if spec.node_cls == "MatMul":
        _conform_vectors_to_matrix(state, node, dst_memlet)
    stage = None
    out_memlet = dst_memlet
    if common_dtype is not None and common_dtype != tgt_desc.dtype:
        # Convert to the destination's kind only after the sum, so feed the Dot through a transient.
        stage, _ = ctx.sdfg.add_scalar(f"{n.target}_dot", common_dtype, transient=True, find_new_name=True)
        out_memlet = whole_memlet(ctx, stage)
    state.add_edge(node, out_conn, write_node(builder, state, stage or n.target), None, out_memlet)
    if stage is not None:
        # The tasklet's ``_out = _in`` is the Fortran assignment's kind conversion.
        convert = state.add_tasklet(f"convert_{n.target}_dot", {"_in"}, {"_out"}, "_out = _in")
        state.add_edge(acc(builder, state, stage), None, convert, "_in", whole_memlet(ctx, stage))
        state.add_edge(convert, "_out", write_node(builder, state, n.target), None, dst_memlet)


#: MPI reduction handle name to C ``MPI_Op``, matched exactly so no op is silently coerced.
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
    """C ``MPI_Op`` token of the reduction handle the bridge traced, with or without the ``MPI_`` spelling.

    :raises NotImplementedError: unrecognised name, including an op whose identity the bridge lost (a ``parameter``
    constant or literal).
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
    """``(target_name, symbol_to_bind)`` for an ``MPI_Comm_rank`` / ``_size`` / ``_split`` result. If the integer is a
    symbol (``IF (nranks <= 1)``), the node writes a transient that :func:`bind_query_symbol` assigns from.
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
    """Lower an MPI point-to-point call to a ``dace.libraries.comm`` node.

    ``n.call_args`` is ``[buffer, partner, tag]`` for send / recv, plus ``request`` for isend / irecv, ``[request]``
    for wait and ``[requests]`` for waitall, plus an optional non-world communicator. A request stays in the program's
    ``INTEGER`` variable (``MPI_Request_c2f`` / ``_f2c``), since Fortran copies requests as plain integers. Statuses
    are ignored.

    Each call gets its own state: ``has_side_effects`` only prevents removal, not reordering within a state.

    :raises NotImplementedError: unsupported MPI op.
    """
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
            {"_f": ctx.sdfg.arrays[req].dtype, "_ierr_out": dace.int32},
            "_ierr_out = _ierr; if (_ierr == MPI_SUCCESS) _f = MPI_Request_c2f(_r);",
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

    def hold_buffers(wait: Node, buffers: list[str]) -> None:
        """Route ``buffers`` through ``wait`` on ordering connectors (ignored by its expansion): their allocation
        outlives the wait, and a reader of a received buffer follows it even when states are fused."""
        # A View has no allocation of its own and needs its source link: hold the container behind it.
        held = list(dict.fromkeys(storage_names(builder, b)[-1] for b in buffers))
        for k, b in enumerate(held):
            ptr = dace.pointer(ctx.sdfg.arrays[b].dtype)
            wait.add_in_connector(f"_in_buffer{k}", ptr)
            wait.add_out_connector(f"_out_buffer{k}", ptr)
            state.add_edge(acc(builder, state, b), None, wait, f"_in_buffer{k}", whole_memlet(ctx, b))
        # All reads are wired first: a write of one view would order a read of the next behind the wait.
        for k, b in enumerate(held):
            state.add_edge(wait, f"_out_buffer{k}", write_node(builder, state, b), None, whole_memlet(ctx, b))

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
        state.add_edge(f2c, "_r", staged_node, None, whole_memlet(ctx, staged))
        node = FortranWaitall(f"_mpi_waitall_{builder.nid()}") if waitall else FortranWait(f"_mpi_wait_{builder.nid()}")
        node.in_connectors = {
            c: (dace.pointer(dace.dtypes.opaque("MPI_Request")) if c == "_request" else t)
            for c, t in node.in_connectors.items()
        }
        state.add_node(node)
        state.add_edge(staged_node, None, node, "_request", whole_memlet(ctx, staged))
        if waitall:
            count_data = mpi_count_operand("mpi_req_count", "nreq")
            state.add_edge(
                acc(builder, state, count_data),
                None,
                node,
                "_count",
                whole_memlet(ctx, count_data),
            )
        # Every earlier post: the request flows through wrapper out-arguments and copies (ICON ``p_isend`` ->
        # ``p_request(i)``), so matching it is unreliable.  The list, not the graph: a branch arm still being built
        # is not part of the SDFG yet.
        hold_buffers(node, builder.mpi_posts)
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
        done.add_edge(done.add_read(staged), None, c2f, "_r", whole_memlet(ctx, staged))
        done.add_edge(c2f, "_f", done.add_write(req), None, copy.deepcopy(handles))

    # A ``call_arg_subsets`` entry marshals that slice, so the node derives ``count`` from the memlet. Empty means the
    # whole descriptor.
    _subsets = list(n.call_arg_subsets) if n.call_arg_subsets else []
    output_subset = _subsets[0] if _subsets and _subsets[0] else "0"

    pending_guards: list[tuple[str, str, str]] = []

    def queue_guard(condition: str, data: str, message: str) -> None:
        pending_guards.append((condition, data, message))

    def unpaired_reduce_op(opname: str) -> str:
        op = resolve_mpi_op(opname)
        if op in ("MPI_MAXLOC", "MPI_MINLOC"):
            raise NotImplementedError(
                f"MPI {n.callee}: {op} requires an MPI pair datatype and layout, which is unsupported"
            )
        return op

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

    def operand_memlet(name: str, idx: int) -> Memlet:
        """Memlet of an integer operand (partner, tag, root, color, key): the one element the call names, where an
        element buffer actual stands for the elements from there on."""
        sub = _subsets[idx] if idx < len(_subsets) else ""
        if not sub:
            return Memlet.from_array(name, ctx.sdfg.arrays[name])
        return Memlet(f"{name}[{', '.join(bind_symbol('__mpi_start', c.strip()) for c in sub.split(','))}]")

    def element_actual_subset(name: str, coordinates: str | None = None, count_option: str = "mpi_count") -> str:
        """Subset an element actual ``buf(i, j)`` passes by sequence association.

        With an explicit count, the start must be at the lower bound of all but the last dim and the count whole leading
        slabs. Calls whose count is per peer keep the rest of the last dim.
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
        state.add_edge(acc(builder, state, source), None, convert, "_f", operand_memlet(source, idx))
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

    def unsized_count(*buffers: str) -> str | None:
        """The ``count`` of the call where a buffer memlet does not carry it: a 1-D memlet is cut to the count, a
        scalar or multidimensional buffer is passed whole."""
        shapes = (ctx.sdfg.arrays[buffer].shape for buffer in buffers)
        if all(len(shape) == 1 and shape != (1,) for shape in shapes):
            return None
        return mpi_count_operand("mpi_count", "count")

    def wire_count(node: Node, count: str) -> None:
        node.add_in_connector("_count", dace.int32)
        state.add_edge(acc(builder, state, count), None, node, "_count", whole_memlet(ctx, count))

    def wire_peer_counts(node: Node, sendcount: str, recvcount: str) -> None:
        for connector, count in (("_sendcount", sendcount), ("_recvcount", recvcount)):
            state.add_edge(acc(builder, state, count), None, node, connector, whole_memlet(ctx, count))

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

    def validate_datatype(option: str, buffer: str) -> None:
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
        """Wire a user communicator into ``node``'s ``_comm``: ``CommF2c`` converts the Fortran handle into an int64
        transient. No-op for ``MPI_COMM_WORLD`` (``comm`` is ``None``).
        """
        if comm is None:
            return
        from dace.libraries.comm.nodes.comm_f2c import CommF2c

        sd = ctx.sdfg
        cname = f"__mpicomm_{builder.nid()}"
        sd.add_scalar(cname, dace.int64, transient=True)
        f2c = CommF2c(f"_mpi_commf2c_{builder.nid()}")
        state.add_node(f2c)
        element = _opts.get("mpi_comm_subset", "0").split(",")
        comm_subset = ", ".join(bind_symbol("__mpi_start", c.strip()) for c in element)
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
            state.add_edge(acc(builder, state, sendbuf), None, node, "_inbuffer", _buf_memlet(sendbuf, 0))
            state.add_edge(node, "_outbuffer", write_node(builder, state, recvbuf), None, _buf_memlet(recvbuf, 1))
            wire_peer_counts(node, sendcount, recvcount)
            validate_datatype("mpi_sendtype", sendbuf)
            validate_datatype("mpi_recvtype", recvbuf)
            apply_guards(node)
            wire_ierr(node)
        else:
            # A synthesised QE pencil scatter carries no explicit counts or ierr; the plain node
            # derives the per-peer count from the buffer memlets, as before.
            from dace.libraries.comm.nodes.alltoall import Alltoall

            node = Alltoall(f"_mpi_alltoall_{builder.nid()}")
            state.add_node(node)
            state.add_edge(acc(builder, state, sendbuf), None, node, "_inbuffer", _buf_memlet(sendbuf, 0))
            state.add_edge(node, "_outbuffer", write_node(builder, state, recvbuf), None, _buf_memlet(recvbuf, 1))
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
        # ``call_args``: ``[sendbuf, recvbuf, op]`` plus optional comm.
        from dace_fortran.libraries.mpi import FortranAllreduce

        sendbuf, recvbuf, opname = n.call_args[0], n.call_args[1], n.call_args[2]
        op = unpaired_reduce_op(opname)
        node = FortranAllreduce(f"_mpi_allreduce_{builder.nid()}", op=op)
        state.add_node(node)
        whole_count = unsized_count(sendbuf, recvbuf)
        if whole_count is not None:
            wire_count(node, whole_count)
        state.add_edge(acc(builder, state, sendbuf), None, node, "_inbuffer", _buf_memlet(sendbuf, 0, "mpi_count"))
        state.add_edge(
            node, "_outbuffer", write_node(builder, state, recvbuf), None, _buf_memlet(recvbuf, 1, "mpi_count")
        )
        validate_datatype("mpi_datatype", sendbuf)
        validate_datatype("mpi_datatype", recvbuf)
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
        whole_count = unsized_count(buffer)
        if whole_count is not None:
            wire_count(node, whole_count)
        state.add_edge(acc(builder, state, buffer), None, node, "_inbuffer", _buf_memlet(buffer, 0, "mpi_count"))
        state.add_edge(acc(builder, state, root), None, node, "_root", operand_memlet(root, 1))
        state.add_edge(
            node, "_outbuffer", write_node(builder, state, buffer), None, _buf_memlet(buffer, 0, "mpi_count")
        )
        validate_datatype("mpi_datatype", buffer)
        apply_guards(node)
        wire_ierr(node)
        _wire_user_comm(node, _trailing_comm(operands=2))
        return

    if n.callee == "mpi_comm_rank":
        # ``call_args``: ``[rank]`` plus optional comm.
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
            builder, ctx, region, rank, rank_sym, f"{_opts['mpi_ierr']}[{_opts.get('mpi_ierr_subset', '0')}]"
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
            builder, ctx, region, size, size_sym, f"{_opts['mpi_ierr']}[{_opts.get('mpi_ierr_subset', '0')}]"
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
        state.add_edge(acc(builder, state, color), None, node, "_color", operand_memlet(color, 0))
        state.add_edge(acc(builder, state, key), None, node, "_key", operand_memlet(key, 1))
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
            {"_f": ctx.sdfg.arrays[fortran_comm.data].dtype},
            "if (_ierr == MPI_SUCCESS) _f = MPI_Comm_c2f((MPI_Comm)_c);",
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
            f"{_opts['mpi_ierr']}[{_opts.get('mpi_ierr_subset', '0')}]",
        )
        return

    if n.callee == "mpi_abort":
        # ``call_args``: ``[errorcode]`` plus optional comm. A literal code arrives in ``mpi_errorcode``.
        from dace_fortran.libraries.mpi import FortranAbort

        errorcode = mpi_int_operand(n.call_args[0], _opts.get("mpi_errorcode", ""), "errorcode")
        node = FortranAbort(f"_mpi_abort_{builder.nid()}")
        state.add_node(node)
        state.add_edge(
            acc(builder, state, errorcode),
            None,
            node,
            "_errorcode",
            whole_memlet(ctx, errorcode),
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
        state.add_edge(acc(builder, state, sendbuf), None, node, "_inbuffer", _buf_memlet(sendbuf, 0, "mpi_sendcount"))
        state.add_edge(state.add_read(root), None, node, "_root", operand_memlet(root, 2))
        state.add_edge(node, "_outbuffer", write_node(builder, state, recvbuf), None, _buf_memlet(recvbuf, 1))
        wire_peer_counts(node, sendcount, recvcount)
        validate_datatype("mpi_sendtype", sendbuf)
        validate_datatype("mpi_recvtype", recvbuf)
        apply_guards(node)
        wire_ierr(node)
        _wire_user_comm(node, _trailing_comm(operands=3))
        return

    if n.callee == "mpi_reduce":
        # ``call_args``: ``[sendbuf, recvbuf, op, root]`` plus optional comm.
        from dace_fortran.libraries.mpi import FortranReduce

        sendbuf, recvbuf, opname, root = (
            n.call_args[0],
            n.call_args[1],
            n.call_args[2],
            mpi_int_operand(n.call_args[3], _opts.get("mpi_root_lit", ""), "root"),
        )
        check_scalar_memlet(root, 3, "root")
        op = unpaired_reduce_op(opname)
        node = FortranReduce(f"_mpi_reduce_{builder.nid()}", op=op)
        state.add_node(node)
        whole_count = unsized_count(sendbuf, recvbuf)
        if whole_count is not None:
            wire_count(node, whole_count)
        state.add_edge(acc(builder, state, sendbuf), None, node, "_inbuffer", _buf_memlet(sendbuf, 0, "mpi_count"))
        state.add_edge(acc(builder, state, root), None, node, "_root", operand_memlet(root, 3))
        state.add_edge(
            node, "_outbuffer", write_node(builder, state, recvbuf), None, _buf_memlet(recvbuf, 1, "mpi_count")
        )
        validate_datatype("mpi_datatype", sendbuf)
        validate_datatype("mpi_datatype", recvbuf)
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
    # An indexed partner or tag (``neighbors(i)``) takes its element subset from ``call_arg_subsets``.
    partner_memlet = operand_memlet(partner, 1)
    tag_memlet = operand_memlet(tag, 2)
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
                    f"({linear_index}) < _received) _out = _in;"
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
                tasklet.environments = set(mpi_env)

        copy_packed = copy_packed_elements
        if n.callee == "mpi_send":
            copy_packed_elements(True)
    explicit_count = packed_count if packed_count is not None else unsized_count(buffer)
    bptr = dace.pointer(bdesc.dtype)

    # The bridge appends the communicator only when it is not ``MPI_COMM_WORLD``.
    _comm_base = 4 if n.callee in ("mpi_isend", "mpi_irecv") else 3
    comm = _trailing_comm(operands=_comm_base)

    def _wire_grid(node: Node, wire_error: bool = True) -> None:
        """Wire the optional user communicator into a point-to-point node."""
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
        if buffer not in builder.mpi_posts:
            builder.mpi_posts.append(buffer)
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
        if buffer not in builder.mpi_posts:
            builder.mpi_posts.append(buffer)
        _wire_grid(node, wire_error=False)
    else:
        raise NotImplementedError(f"MPI op {n.callee!r} not supported")
    validate_datatype("mpi_datatype", buffer)
    apply_guards(node)
    if not contiguous and n.callee == "mpi_recv":
        assert copy_packed is not None
        copy_packed(False)


def emit_io(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Lower a Fortran I/O statement to a ``dace_fortran.libraries.fortran_io`` node. ``n.callee`` is ``read`` /
    ``write`` / ``namelist_read``, ``n.target`` the literal filename, ``n.expr`` the namelist group and
    ``n.call_args`` the items, transferred whole.
    """
    nodes_mod = importlib.import_module("dace_fortran.libraries.fortran_io.nodes")
    # One state per statement, else DaCe may reorder a write and a later read of the same file.
    ctx.flush_and_ensure(builder, region)
    state = ctx.new_state(builder, region)
    items = list(n.call_args)

    if n.callee == "namelist_read":
        node = nodes_mod.NamelistRead(f"namelist_{builder.nid()}", filename=n.target, group=n.expr, members=items)
        state.add_node(node)
        for i, name in enumerate(items):
            state.add_edge(node, f"_out_{i}", acc(builder, state, name), None, whole_memlet(ctx, name))
        return

    is_read = n.callee == "read"
    cls = nodes_mod.Read if is_read else nodes_mod.Write
    node = cls(f"{n.callee}_{builder.nid()}", filename=n.target, num_items=len(items))
    state.add_node(node)
    for i, name in enumerate(items):
        memlet = whole_memlet(ctx, name)
        if is_read:
            state.add_edge(node, f"_out_{i}", acc(builder, state, name), None, memlet)
        else:
            state.add_edge(acc(builder, state, name), None, node, f"_in_{i}", memlet)


def emit_fft_interpolate(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Lower QE ``fft_interpolate_*`` to an :class:`dace_fortran.libraries.fft.nodes.FFTInterpolate` node.
    ``n.callee`` is ``real`` / ``complex``, ``n.call_args`` ``[v_in, v_out]``.
    """
    fft_nodes = importlib.import_module("dace_fortran.libraries.fft.nodes")
    ctx.flush_and_ensure(builder, region)
    state = ctx.new_state(builder, region)

    vin, vout = n.call_args[0], n.call_args[1]
    node = fft_nodes.FFTInterpolate(f"fft_interpolate_{builder.nid()}", dtype_kind=n.callee)
    state.add_node(node)
    state.add_edge(state.add_read(vin), None, node, "_inp", whole_memlet(ctx, vin))
    state.add_edge(node, "_out", state.add_write(vout), None, whole_memlet(ctx, vout))


def emit_unsupported_libcall(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Raise for a call that matches a supported library's convention (MPI / FFTW3 / BLAS / LAPACK) but is not
    supported, instead of emitting an ``_out = ?`` tasklet.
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


def emit_blas(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Lower a BLAS call to a :mod:`dace.libraries.blas` node (real32 / real64 only), and ``getrf`` / ``potrf`` to a
    :mod:`dace.libraries.lapack` node.

    ``axpy``, ``scal``, ``gemv``, ``gemm``, ``ger``, ``symv``, ``symm`` and ``syrk`` get BLAS nodes, ``copy`` a copy
    node and ``swap`` a sequential map. The triangular routines have no node and are rejected. ``ddot`` goes through
    its ``hlfir.assign`` instead. ``n.expr`` holds the character flags, ``n.call_args`` the operands in the order of
    ``buildBlasCallNode`` (dispatch.cpp).
    """
    blas_nodes = importlib.import_module("dace.libraries.blas.nodes")
    ctx.flush_and_ensure(builder, region)
    state = ctx.new_state(builder, region)
    routine = n.callee.lower()

    # Scalar promotions go on the edge into the BLAS state, ahead of the node.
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

    def _symbol(name: str) -> dace.symbolic.symbol | None:
        """The symbol ``name`` is, or a fresh one staged from the data it names, ``None`` when it names neither."""
        if name in ctx.sdfg.symbols:
            return dace.symbolic.symbol(name)
        if (expr := _element(name)) is None:
            return None
        data = _split(name)[0]
        sym = f"__blas_{data}_{builder.nid()}"
        ctx.sdfg.add_symbol(sym, ctx.sdfg.arrays[data].dtype)
        promotions[sym] = expr
        return dace.symbolic.symbol(sym)

    def _scalar(name: str) -> float | complex | dace.symbolic.symbol:
        """Resolve a scalar literal / dummy to a value usable as a
        :class:`SymbolicProperty` on the BLAS lib node.
        """
        if (literal := _literal_scale(name)) is not None:
            return literal
        if (symbol := _symbol(name)) is not None:
            return symbol
        raise NotImplementedError(f"{routine}: scalar argument {name!r} names no symbol or scalar")

    def _apply_promotions() -> None:
        """Stage any pending scalar promotions on the BLAS state's inbound edge."""
        if not promotions:
            return
        # The state lives in ``region``, not necessarily the top SDFG.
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
        if (symbol := _symbol(name)) is not None:
            return symbol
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
        if name not in ctx.sdfg.arrays:
            raise NotImplementedError(f"{routine}: operand {arg!r} names no array")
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
        outer = {array: whole_memlet(ctx, array) for array in (op.name, name)}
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

    def _partial(*operands: tuple[_Operand, Sequence[str]]) -> bool:
        """True when an operand needs a view: by sequence association, or the call's sizes are not its shape."""
        return _by_sequence_association([(op, len(sizes)) for op, sizes in operands]) or not all(
            whole(op.name, *sizes) for op, sizes in operands
        )

    def _view(op: _Operand, shape: Sequence[Any], strides: Sequence[Any], dtype: Any = real_type) -> str:
        """A ``dtype`` view of ``op``'s storage in the column-major shape the routine addresses it by."""
        if any(isinstance(stride, int) and stride < 0 for stride in strides):
            raise NotImplementedError(f"{routine}: a negative increment on {op.name!r} has no lowering")
        view = f"{op.name}_{routine}_{builder.nid()}"
        ctx.sdfg.add_view(view, list(shape), dtype, strides=list(strides))
        return view

    def _link(op: _Operand) -> Memlet:
        """The viewed storage, from the operand's first element on."""
        if op.start is None:
            return whole_memlet(ctx, op.name)
        return Memlet(data=op.name, subset=op.start)

    def _read_view(node: LibraryNode, conn: str, op: _Operand, view: str, subset: str) -> None:
        view_node = state.add_access(view)
        state.add_edge(state.add_read(op.name), None, view_node, "views", _link(op))
        state.add_edge(view_node, None, node, conn, Memlet(data=view, subset=subset))

    def _write_view(node: LibraryNode, conn: str, op: _Operand, view: str, subset: str) -> None:
        view_node = state.add_access(view)
        state.add_edge(node, conn, view_node, None, Memlet(data=view, subset=subset))
        state.add_edge(view_node, "views", state.add_write(op.name), None, _link(op))

    def _wire_whole(node: LibraryNode, reads: Sequence[tuple[str, str]], out_conn: str, out_array: str) -> None:
        for array, conn in reads:
            state.add_edge(state.add_read(array), None, node, conn, whole_memlet(ctx, array))
        state.add_edge(node, out_conn, state.add_write(out_array), None, whole_memlet(ctx, out_array))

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
        _wire_whole(node, ((op_x.name, "_x"), (op_y.name, "_y")), "_res", op_y.name)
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
        _wire_whole(node, ((op_x.name, "_x"),), "_res", op_x.name)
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

    if routine in ("dcopy", "scopy"):
        # A BLAS copy is an element move; the standard copy node picks the lowering from the descriptors.
        x_arg, y_arg, length, inc_x, inc_y = n.call_args
        op_x, op_y = _operand(x_arg), _operand(y_arg)
        if (inc_x, inc_y) == ("1", "1") and not _partial((op_x, (length,)), (op_y, (length,))):
            add_copy_node(builder, ctx, state, op_x.name, op_y.name)
            return
        from dace.libraries.standard.nodes import CopyLibraryNode

        size, incx_stride, incy_stride = _size(length), _size(inc_x), _size(inc_y)
        _apply_promotions()
        node = CopyLibraryNode(name=f"copy_{op_y.name}_{builder.nid()}")
        state.add_node(node)
        x_view = _view(op_x, (size,), (incx_stride,))
        _read_view(node, input_connector(CopyLibraryNode), op_x, x_view, f"0:{size}")
        y_view = _view(op_y, (size,), (incy_stride,))
        _write_view(node, output_connector(CopyLibraryNode), op_y, y_view, f"0:{size}")
        return

    if routine in ("dswap", "sswap"):
        # No vendor kernel gains anything on an element exchange: one sequential map over the vector.
        x_arg, y_arg, length, inc_x, inc_y = n.call_args
        op_x, op_y = _operand(x_arg), _operand(y_arg)
        size, incx_stride, incy_stride = _size(length), _size(inc_x), _size(inc_y)
        _apply_promotions()
        x_view, y_view = _view(op_x, (size,), (incx_stride,)), _view(op_y, (size,), (incy_stride,))
        reads, writes = {}, {}
        for op, view in ((op_x, x_view), (op_y, y_view)):
            reads[view], writes[view] = state.add_access(view), state.add_access(view)
            state.add_edge(state.add_read(op.name), None, reads[view], "views", _link(op))
            state.add_edge(writes[view], "views", state.add_write(op.name), None, _link(op))
        state.add_mapped_tasklet(
            f"swap_{builder.nid()}",
            {"__i": f"0:{size}"},
            {"__x": Memlet(f"{x_view}[__i]"), "__y": Memlet(f"{y_view}[__i]")},
            "__xo = __y\n__yo = __x",
            {"__xo": Memlet(f"{x_view}[__i]"), "__yo": Memlet(f"{y_view}[__i]")},
            schedule=dtypes.ScheduleType.Sequential,
            external_edges=True,
            input_nodes=reads,
            output_nodes=writes,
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
        alpha, a_arg, x_arg, beta, y_arg, n_arg, lda_arg, inc_x, inc_y = n.call_args
        op_a, op_x, op_y = _operand(a_arg), _operand(x_arg), _operand(y_arg)
        node = blas_nodes.Symv(f"symv_{builder.nid()}", uplo=(uplo_l == "U"), alpha=_scalar(alpha), beta=_scalar(beta))
        if (
            lda_arg != n_arg
            or (inc_x, inc_y) != ("1", "1")
            or _partial((op_a, (lda_arg, n_arg)), (op_x, (n_arg,)), (op_y, (n_arg,)))
        ):
            size, lda, incx_stride, incy_stride = (_size(a) for a in (n_arg, lda_arg, inc_x, inc_y))
            _apply_promotions()
            state.add_node(node)
            _read_view(node, "_A", op_a, _view(op_a, (lda, size), (1, lda)), f"0:{size}, 0:{size}")
            _read_view(node, "_x", op_x, _view(op_x, (size,), (incx_stride,)), f"0:{size}")
            y_view = _view(op_y, (size,), (incy_stride,))
            _read_view(node, "_yin", op_y, y_view, f"0:{size}")
            _write_view(node, "_yout", op_y, y_view, f"0:{size}")
            return
        _apply_promotions()
        state.add_node(node)
        _wire_whole(node, ((op_a.name, "_A"), (op_x.name, "_x"), (op_y.name, "_yin")), "_yout", op_y.name)
        return

    if routine in ("dsymm", "ssymm"):
        flags = n.expr.split(",")
        side_l, uplo_l = blas_flag(flags[0]), blas_flag(flags[1])
        alpha, a_arg, b_arg, beta, c_arg, m_arg, n_arg, lda_arg, ldb_arg, ldc_arg = n.call_args
        op_a, op_b, op_c = _operand(a_arg), _operand(b_arg), _operand(c_arg)
        order_arg = m_arg if side_l == "L" else n_arg
        node = blas_nodes.Symm(
            f"symm_{builder.nid()}",
            side=(side_l == "R"),
            uplo=(uplo_l == "U"),
            alpha=_scalar(alpha),
            beta=_scalar(beta),
        )
        if (lda_arg, ldb_arg, ldc_arg) != (order_arg, m_arg, m_arg) or _partial(
            (op_a, (lda_arg, order_arg)), (op_b, (ldb_arg, n_arg)), (op_c, (ldc_arg, n_arg))
        ):
            rows, cols, order, lda, ldb, ldc = (_size(a) for a in (m_arg, n_arg, order_arg, lda_arg, ldb_arg, ldc_arg))
            _apply_promotions()
            state.add_node(node)
            _read_view(node, "_A", op_a, _view(op_a, (lda, order), (1, lda)), f"0:{order}, 0:{order}")
            _read_view(node, "_B", op_b, _view(op_b, (ldb, cols), (1, ldb)), f"0:{rows}, 0:{cols}")
            c_view = _view(op_c, (ldc, cols), (1, ldc))
            _read_view(node, "_Cin", op_c, c_view, f"0:{rows}, 0:{cols}")
            _write_view(node, "_Cout", op_c, c_view, f"0:{rows}, 0:{cols}")
            return
        _apply_promotions()
        state.add_node(node)
        _wire_whole(node, ((op_a.name, "_A"), (op_b.name, "_B"), (op_c.name, "_Cin")), "_Cout", op_c.name)
        return

    if routine in ("dsyrk", "ssyrk"):
        flags = n.expr.split(",")
        uplo_l, trans_l = blas_flag(flags[0]), blas_flag(flags[1])
        alpha, a_arg, beta, c_arg, n_arg, k_arg, lda_arg, ldc_arg = n.call_args
        op_a, op_c = _operand(a_arg), _operand(c_arg)
        transposed = trans_l in ("T", "C")
        rows_arg, cols_arg = (k_arg, n_arg) if transposed else (n_arg, k_arg)
        node = blas_nodes.Syrk(
            f"syrk_{builder.nid()}",
            uplo=(uplo_l == "U"),
            transA=transposed,
            alpha=_scalar(alpha),
            beta=_scalar(beta),
        )
        if (lda_arg, ldc_arg) != (rows_arg, n_arg) or _partial((op_a, (lda_arg, cols_arg)), (op_c, (ldc_arg, n_arg))):
            order, rows, cols, lda, ldc = (_size(a) for a in (n_arg, rows_arg, cols_arg, lda_arg, ldc_arg))
            _apply_promotions()
            state.add_node(node)
            _read_view(node, "_A", op_a, _view(op_a, (lda, cols), (1, lda)), f"0:{rows}, 0:{cols}")
            c_view = _view(op_c, (ldc, order), (1, ldc))
            _read_view(node, "_Cin", op_c, c_view, f"0:{order}, 0:{order}")
            _write_view(node, "_Cout", op_c, c_view, f"0:{order}, 0:{order}")
            return
        _apply_promotions()
        state.add_node(node)
        _wire_whole(node, ((op_a.name, "_A"), (op_c.name, "_Cin")), "_Cout", op_c.name)
        return

    lapack_nodes = importlib.import_module("dace.libraries.lapack.nodes")

    def _info(name: str) -> str:
        if "[" in name:
            raise NotImplementedError(f"{routine}: INFO as the array element {name!r} has no lowering")
        return name

    if routine in ("dgetrf", "sgetrf"):
        a_arg, ipiv_arg, info, m_arg, n_arg, lda_arg = n.call_args
        op_a = _operand(a_arg)
        ipiv = _split(ipiv_arg)[0]
        node = lapack_nodes.Getrf(f"getrf_{builder.nid()}")
        partial = m_arg != lda_arg or _partial((op_a, (lda_arg, n_arg)))
        rows, cols, lda = (_size(a) for a in (m_arg, n_arg, lda_arg))
        op_ipiv = _operand(ipiv_arg) if ipiv in ctx.sdfg.arrays else None
        _apply_promotions()
        state.add_node(node)
        if partial:
            a_view = _view(op_a, (lda, cols), (1, lda))
            _read_view(node, "_xin", op_a, a_view, f"0:{rows}, 0:{cols}")
            _write_view(node, "_xout", op_a, a_view, f"0:{rows}, 0:{cols}")
        else:
            _wire_whole(node, ((op_a.name, "_xin"),), "_xout", op_a.name)
        if op_ipiv is not None and op_ipiv.start is not None:
            count = dace.symbolic.pystr_to_symbolic(f"Min({rows}, {cols})")
            ipiv_view = _view(op_ipiv, (count,), (1,), ctx.sdfg.arrays[ipiv].dtype)
            _write_view(node, "_ipiv", op_ipiv, ipiv_view, f"0:{count}")
        elif op_ipiv is not None:
            state.add_edge(node, "_ipiv", state.add_write(ipiv), None, whole_memlet(ctx, ipiv))
        wire_info(builder, ctx, region, state, node, _info(info))
        return

    if routine in ("dpotrf", "spotrf"):
        uplo_l = blas_flag(n.expr)
        a_arg, info, n_arg, lda_arg = n.call_args
        op_a = _operand(a_arg)
        node = lapack_nodes.Potrf(f"potrf_{builder.nid()}", lower=(uplo_l == "L"))
        if lda_arg != n_arg or _partial((op_a, (lda_arg, n_arg))):
            order, lda = _size(n_arg), _size(lda_arg)
            _apply_promotions()
            state.add_node(node)
            a_view = _view(op_a, (lda, order), (1, lda))
            _read_view(node, "_xin", op_a, a_view, f"0:{order}, 0:{order}")
            _write_view(node, "_xout", op_a, a_view, f"0:{order}, 0:{order}")
        else:
            _apply_promotions()
            state.add_node(node)
            _wire_whole(node, ((op_a.name, "_xin"),), "_xout", op_a.name)
        wire_info(builder, ctx, region, state, node, _info(info))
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
    """Lower ``getrf`` / ``potrf``: they address their operands as the BLAS routines do, so :func:`emit_blas` does."""
    emit_blas(builder, ctx, n, region)


def emit_fft(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Lower ``fftw_execute_dft`` to a DaCe ``FFT`` / ``IFFT`` node in its own state. ``n.expr`` is ``forward`` /
    ``backward``, ``n.call_args`` ``[in, out, dim0, dim1[, dim2]]``.
    """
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
    # ``fwfft`` is unnormalised, QE's ``invfft`` divides by N and the node's factor defaults to 1. FFTW's backward
    # transform stays unnormalised.
    if is_inverse and not plan_dims:
        node.factor = 1 / cast(Any, in_desc.num_elements())  # dace types num_elements as a sympy Basic; Expr divides
    # Fresh nodes, not ``acc``: an in-place transform would put in and out on one cached node, a cycle.
    in_node = in_section or state.add_read(in_arr)
    state.add_edge(in_node, None, node, "_inp", Memlet.from_array(in_arr, in_desc))
    out_node = out_section or state.add_write(out_arr)
    state.add_edge(node, "_out", out_node, None, Memlet.from_array(out_arr, out_desc))
    # A View operand needs its link on these fresh nodes. A section's View is linked where it is made.
    if in_section is None and isinstance(in_desc, dace.data.View):
        ensure_view_read_link(builder, state, in_node, in_arr)
    if out_section is None and isinstance(out_desc, dace.data.View):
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
    """An access node of a View of ``base[subset]``, linked to a fresh ``base`` node in the direction of ``write``.
    Scalar-indexed dims drop out. ``view`` reuses an existing View of the same section. A View ``base`` is linked to
    its own source too.
    """
    desc = ctx.sdfg.arrays[base]
    # The bridge renders a whole dim whose bounds it cannot resolve as a bare ``:``.
    parts = [part.strip() for part in re.split(r",(?![^\[(]*[\])])", subset)]
    parts = [f"0:{desc.shape[dim]}" if part == ":" else part for dim, part in enumerate(parts)]
    subset = ", ".join(parts)
    section = dace.subsets.Range.from_string(subset)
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
        if isinstance(desc, dace.data.View):
            ensure_view_read_link(builder, state, base_node, base)
    else:
        base_node = state.add_write(base)
        state.add_edge(view_node, "views", base_node, None, Memlet(f"{base}[{subset}]"))
        if isinstance(desc, dace.data.View):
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
    # A value-record AoR companion is rebuilt extent-only by the callee shim, so no ``_lb`` slot is forwarded.
    extent_only: bool = False


def _value_record_companion_names(builder) -> frozenset:
    """Flat names of the value-record AoR companions in the flatten plan: recipes ``<aor>($i1, ...)%<field>``.
    ``aos_alloc`` ones have the same shape but keep real lower bounds.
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
    """Lower a registered external ``bind(c)`` call to an :class:`dace_fortran.external.ExternalCall` node. Array args
    are pointer connectors by ``intent``, scalars by value. An unregistered callee is refused, dropping it would lose
    its effects.

    :raises ValueError: registered arg count disagrees with the call.
    """
    # Strip the MLIR ``@`` and flang mangling (``_QP``, ``_QM<mod>P``) to the registry key, falling back to the mangled
    # name so two same-named callees can be told apart.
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

    names = list(n.call_args)
    groups = list(n.aos_marshal_groups)  # flat [start, count, ...]
    group_pairs = [(groups[i], groups[i + 1]) for i in range(0, len(groups), 2)]

    # A registration without ``args`` gets a signature from the call site: arrays ``inout`` (a missed write is a
    # correctness bug), scalars by value. AoS structs still need an authored ``Arg(kind=AOS)``.
    if not sig.args and names:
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
            if desc is not None and not isinstance(desc, dace.data.Scalar):
                derived.append(Arg(kind=ArgKind.ARRAY, dtype=desc.dtype.to_string(), intent=Intent.INOUT))
            else:
                dt = desc.dtype if desc is not None else ctx.sdfg.symbols.get(name)
                derived.append(
                    Arg(kind=ArgKind.SCALAR, dtype=dt.to_string() if dt is not None else "int32", intent=Intent.IN)
                )
        sig = dataclasses.replace(sig, args=tuple(derived))

    # Per call arg: ``plan[i] = (kind, dtype, intent, gid)``, parallel to ``names``. An ``aos`` signature arg spans the
    # struct's member args (group ``gid``), and ``group_c_abi[gid]`` selects packing a struct or passing members
    # through.
    plan: list[PlannedArg] = []
    group_c_abi: dict[int, CAbi] = {}
    gi = 0
    for a in sig.args:
        if a.kind is ArgKind.AOS:
            if gi >= len(group_pairs):
                # The marshal pass tags only structs whose members are all inline-flat (scalar or static array). Others
                # keep the whole-struct operand, so this lookup fails: use ``inline_external`` for such a callee.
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

    # Arrays and aos members become pointer connectors, scalars by value, a shape-only symbol is referenced by name.
    # ``logical_terms`` has one entry per signature arg.
    in_conns: list = []
    out_conns: list = []
    ptr_of: dict = {}
    comm_conns: set = set()
    edges: list[CallEdge] = []
    logical_terms: list[CallTerm] = []
    # gid to ``(ctype, n_elems, in_conn, out_conn, shape)``. ``shape`` supplies the extents under
    # ``dynamic_extents_abi``.
    group_members: dict[int, list[MemberSlot]] = defaultdict(list)
    # Shapes of symbolically sized ``ARRAY`` args, for the extents ``dynamic_extents_abi`` prepends.
    array_shape_at_term: dict = {}
    extent_only_leaves = _value_record_companion_names(builder)
    prev_gid = None
    for i, (kind, _dtype, intent, gid) in enumerate(plan):
        name = names[i]
        if gid is not None:
            desc = ctx.sdfg.arrays.get(name)
            if desc is None:
                # A member the caller uses only as an extent or bound is a symbol, not an array: pass it by value.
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
            # A symbolic shape has no static element count. ``nel == 0`` skips pack / unpack: such a node is meant for
            # ``inline_external``.
            shape = desc.shape
            try:
                nel = int(math.prod(shape))
            except TypeError:
                nel = 0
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

    # The C body. ``aos_struct_ptr`` packs members into a local AoS buffer and unpacks after the call.
    # ``per_member_soa`` passes each member through.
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
            # Pass the writable connector if any, so codegen sees the write. Under ``dynamic_extents_abi`` each dynamic
            # leaf is preceded by its extents.
            for ct, nel, slot_in, slot_out, shape, by_value_sym, extent_only in mems:
                # A symbol member goes by value, unless the callee shim takes it as ``type(c_ptr), value``: then pass
                # the address of a scratch copy.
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
                    # The inner ``bind_c_shim`` expects ``<flat>_lb<i>`` ahead of each dynamic extent. The bound is the
                    # outer ``offset_<sym>``, forwarded when it is free or a constant other than 1. ``offset_values`` is
                    # tested because every offset symbol is in ``sdfg.symbols`` before pruning. ``extent_only``
                    # companions get none, else the slot count shifts.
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
        # Struct fields mirror the Fortran derived type. A dynamic member (``nel == 0``) is a pointer placeholder.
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
    # Module globals to forward: read from the outer library and passed to the shim, which sets the inner library's copy
    # (see ``ExternalSignature.module_symbol_forward``).
    module_extern_decls: list = []
    forward_types: list = []
    for module, member, dtype, rank in sig.module_symbol_forward:
        sym = f"__{module}_MOD_{member}"
        fwd_ct = C_TYPES.get(dtype)
        if fwd_ct is None:
            raise ValueError(
                f"external {callee!r}: unsupported module_symbol_forward dtype {dtype!r} for ``{module}::{member}``"
            )
        # A scalar BSS passes by value, a rank-N module array (one flat BSS region) decays to a pointer. No
        # ``extern "C"``: it is illegal in a function scope, and gfortran's mangling fixes the ABI anyway.
        module_extern_decls.append(f"extern {fwd_ct} {sym}{'[]' if rank else ''};")
        call_args_c.append(sym)
        forward_types.append(f"{fwd_ct}*" if rank > 0 else fwd_ct)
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

    # The declaration must match the body: one pointer per ``per_member_soa`` leaf, ``void*`` per ``aos_struct_ptr``
    # group, and the extents under ``dynamic_extents_abi``.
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
            # By-value symbol member, unless the shim takes a pointer.
            if by_value_sym is not None:
                decl_types.append(f"{ct}*" if by_value_sym in sig.callee_ptr_scalar_members else ct)
                continue
            if sig.dynamic_extents_abi and nel == 0 and shape:
                # Extent, preceded by the lower bound under the same rule as the body.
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
    # Forwarded module globals append after every other arg, in the order ``bind_c_shim`` declares them.
    decl_types.extend(forward_types)
    c_decl = f'extern "C" void {sig.c_name}({", ".join(decl_types) or "void"});'

    body_text = "\n".join(body_lines)
    # A pass-through array's ``offset_`` symbol appears only in this call string, so record it, else pruning drops it.
    ext_syms = sorted(
        s for s in set(re.findall(r"[A-Za-z_]\w*", body_text)) if s in ctx.sdfg.symbols or s in builder.offset_values
    )
    node = ExternalCall(
        name=f"_ext_{callee}_{builder.nid()}",
        c_name=sig.c_name,
        c_decl=c_decl,
        body=body_text,
        symbol_deps=ext_syms,
        arguments=names,
        inputs=in_conns,
        outputs=out_conns,
    )
    state.add_node(node)

    # Reads first: ``write_node`` wants the inputs wired.
    for name, conn, writes in sorted(edges, key=lambda edge: edge[2]):
        # Comm: by-value opaque scalar (subset '0', single element).
        mem = Memlet(data=name, subset="0") if conn in comm_conns else whole_memlet(ctx, name)
        if writes:
            state.add_memlet_path(node, write_node(builder, state, name), src_conn=conn, memlet=mem)
        else:
            state.add_memlet_path(acc(builder, state, name), node, dst_conn=conn, memlet=mem)

    # Arrays are pointers, scalars and ``MPI_Comm`` by value.
    def _retype_in(c: str, d: dtypes.typeclass | None) -> dtypes.typeclass | None:
        if c in ptr_of:
            return dace.pointer(ptr_of[c])
        if c in comm_conns:
            return dace.dtypes.opaque("MPI_Comm")
        return d

    node.in_connectors = {c: _retype_in(c, d) for c, d in node.in_connectors.items()}
    node.out_connectors = {c: dace.pointer(ptr_of[c]) for c, d in node.out_connectors.items()}


def _reduction_section(name: str, subset: str, desc: Any) -> tuple[list[str], list[Any], list[Any]]:
    """``(parts, shape, strides)`` of the section ``name[subset]`` a reduction reads: its bounds per source dim, and
    the extents and strides of the dims it keeps.

    :raises NotImplementedError: the section is strided.
    """
    from dace_fortran.builder.access import resolve_full_dim_markers

    parts = resolve_full_dim_markers([p.strip() for p in subset.split(",")], [str(s) for s in desc.shape])
    shape, strides = [], []
    for d, s in enumerate(parts):
        if ":" in s:
            if s.count(":") > 1:
                raise NotImplementedError(f"reduction over the strided section {name}[{subset}]")
            lo, hi = s.split(":")
            shape.append(dace.symbolic.pystr_to_symbolic(f"({hi}) - ({lo})"))
            strides.append(desc.strides[d])
    return parts, shape, strides


def emit_reduce(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Lower ``sum`` / ``product`` / ``minval`` / ``maxval`` to a ``Reduce`` node. ``reduce_axes`` selects the dims,
    none means all. An element target (``res(i) = MINVAL(...)``) restricts the output memlet, else reductions overwrite
    each other.
    """
    if not emit_symbol_target_via_transient(builder, ctx, n, region, _emit_reduce):
        _emit_reduce(builder, ctx, n, region)


def _emit_reduce(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    from dace_fortran.builder.access import build_memlet_index

    [target_subset] = symbolize_subset_indices(builder, ctx, region, [n.target_subset or ""])
    state = _state_for_whole_write(builder, ctx, region, n.target)

    slab = section_alias_slab(builder, ctx, n.reduce_src)
    src_name = slab[0] if slab else n.reduce_src
    src_desc = ctx.sdfg.arrays.get(src_name)
    if src_desc is None:
        raise RuntimeError(f"reduction source {src_name!r} not registered as SDFG data")
    axes = list(n.reduce_axes) if n.reduce_axes else None

    # Fortran gives ``MINVAL`` / ``MAXVAL`` of an empty array ``+-HUGE(x)``, not the bridge's ``inf``, which would also
    # truncate to garbage for integers.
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

    write_acc = next((ac for ac in n.accesses if ac.is_write), None) if n.accesses else None
    if target_subset:
        out_memlet = Memlet(f"{n.target}[{target_subset}]")
    elif n.target_is_array and write_acc is not None and write_acc.index_exprs:
        subset = build_memlet_index(builder, n.target, write_acc, iter_map={})
        out_memlet = Memlet(f"{n.target}[{subset}]")
    else:
        out_memlet = Memlet.from_array(n.target, tgt_desc)

    # The node initialises its output before it reads the input: where the target can be one of the elements
    # reduced (``x(1) = sum(x)``), it reduces a copy of those.
    opts = dict(n.options) if n.options else {}
    src_subset = opts.get("src_subset", slab[1] if slab else "")
    if may_overlap(builder, state, n.target, str(out_memlet.subset), src_name, src_subset):
        parts, shape = [f"0:{d}" for d in src_desc.shape], list(src_desc.shape)
        if src_subset:
            parts, shape, _ = _reduction_section(src_name, src_subset, src_desc)
        buffer, _ = ctx.sdfg.add_array(
            f"{src_name}_rhs", shape or [1], src_desc.dtype, transient=True, find_new_name=True
        )
        copy_memlet = Memlet(data=src_name, subset=", ".join(parts), other_subset=", ".join(f"0:{d}" for d in shape))
        state.add_edge(acc(builder, state, src_name), None, write_node(builder, state, buffer), None, copy_memlet)
        state = ctx.new_state(builder, region)
        src_name, src_desc, src_subset = buffer, ctx.sdfg.arrays[buffer], ""
    src_access = acc(builder, state, src_name)

    # A section source is reduced through a View with the parent's strides.
    input_node, input_memlet = src_access, Memlet.from_array(src_name, src_desc)
    if src_subset:
        parts, view_shape, view_strides = _reduction_section(src_name, src_subset, src_desc)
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

    # ``ALL`` / ``ANY`` get their own nodes, which own the identity and can short-circuit.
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
        state.add_edge(node, output_connector(cls), write_node(builder, state, n.target), None, out_memlet)
        return

    red = pin_sequential(state.add_reduce(n.reduce_wcr, None if src_subset else axes, identity_val))
    state.add_edge(input_node, None, red, input_connector(type(red)), input_memlet)
    state.add_edge(red, output_connector(type(red)), write_node(builder, state, n.target), None, out_memlet)


def _emit_terminator_block(
    builder: SDFGBuilder, ctx: Ctx, region: ControlFlowRegion, block_cls: type, prefix: str
) -> None:
    """Add a leaf terminator to ``region`` after ``ctx.cur``, or as its start block.

    :param block_cls: ``BreakBlock`` or ``ReturnBlock``.
    :param prefix: node-name prefix.
    """
    ctx.flush(builder, region)
    is_start = ctx.cur is None
    blk = block_cls(f"{prefix}_{builder.nid()}")
    region.add_node(blk, is_start_block=is_start)
    if ctx.cur is not None:
        region.add_edge(ctx.cur, blk, InterstateEdge())
    ctx.cur = blk


def emit_break(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Fortran ``EXIT``."""
    from dace.sdfg.state import BreakBlock

    _emit_terminator_block(builder, ctx, region, BreakBlock, "break")


def emit_return(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Fortran ``RETURN``."""
    from dace.sdfg.state import ReturnBlock

    _emit_terminator_block(builder, ctx, region, ReturnBlock, "return")
