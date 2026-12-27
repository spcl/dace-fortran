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
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar, cast

import dace.symbolic
from dace import InterstateEdge, Memlet, dtypes
from dace.subsets import Range

from dace_fortran.array_placement import MpiPost, MpiWait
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
from dace_fortran.builder.emit_tasklet import ensure_view_read_link
from dace_fortran.builder.records import NodeLike, SyntheticNode
from dace_fortran.dace_types import MapRanges, input_connector, output_connector
from dace_fortran.external import C_TYPES, Arg, ArgKind, CAbi, Intent

if TYPE_CHECKING:
    from dace import SDFG
    from dace.sdfg.nodes import AccessNode, LibraryNode, Node
    from dace.sdfg.state import ControlFlowRegion, SDFGState

    from dace_fortran.builder import SDFGBuilder
    from dace_fortran.builder.context import Ctx

_N = TypeVar("_N", bound="LibraryNode")


def pin_sequential(node: _N) -> _N:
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
    spellings = (", ".join(map(str, axis)) for axis in extents)
    return ", ".join(f"0:{dace.symbolic.pystr_to_symbolic(f'Min({axis})')}" for axis in spellings)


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

    cp = CopyLibraryNode(name=f"copy_{tgt_name}_{builder.nid()}")
    state.add_node(cp)

    # An allocatable transient can carry its own symbolic ALLOCATE extent, distinct from the
    # source's; drive the dest memlet off the source's shape when they differ (same rank) so
    # both subsets align -- conformance keeps the dest subset in bounds.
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


def _convert_operand(builder: SDFGBuilder, ctx: Ctx, state: SDFGState, src: str, sub: str, dtype: Any) -> str:
    """A transient holding ``src[sub]`` (the whole array for an empty ``sub``) converted to ``dtype``."""
    source_memlet = Memlet(f"{src}[{sub}]") if sub else whole_memlet(ctx, src)
    subset = cast(Range, source_memlet.subset)
    extents = list(subset.size())
    # ``str(dtype)`` / ``ctype`` are C spellings ("dace::complex128", "double"), unusable in an array name.
    converted, _ = ctx.sdfg.add_array(
        f"{src}_as_{dtype.type.__name__}", extents, dtype, transient=True, find_new_name=True
    )
    iters = [f"__i{k}" for k in range(len(extents))]
    ranges: MapRanges = {ivar: f"0:{extent}" for ivar, extent in zip(iters, extents, strict=True)}
    source_indices = ", ".join(f"({subset[k][0]}) + ({ivar}) * ({subset[k][2]})" for k, ivar in enumerate(iters))
    map_entry, map_exit = state.add_map(f"convert_{converted}", ranges)
    map_entry.add_in_connector("IN_src")
    map_entry.add_out_connector("OUT_src")
    map_exit.add_in_connector("IN_dst")
    map_exit.add_out_connector("OUT_dst")
    tasklet = state.add_tasklet(f"convert_{converted}", {"_in"}, {"_out"}, "_out = _in")
    state.add_edge(acc(builder, state, src), None, map_entry, "IN_src", source_memlet)
    state.add_edge(map_entry, "OUT_src", tasklet, "_in", Memlet(data=src, subset=source_indices))
    state.add_edge(tasklet, "_out", map_exit, "IN_dst", Memlet(data=converted, subset=", ".join(iters)))
    state.add_edge(map_exit, "OUT_dst", acc(builder, state, converted), None, whole_memlet(ctx, converted))
    return converted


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
    if spec.node_cls == "Dot" and not blas and n.call_args and ctx.sdfg.arrays[first_arg].dtype.is_complex():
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
    # Operand promotion kind of a mixed-kind DOT_PRODUCT (None when nothing is staged).
    common_dtype: Any = None
    if spec.node_cls == "Dot" and not complex_as_reals:
        # DOT_PRODUCT is a two-operand intrinsic: the operand indexing below would read the wrong entries otherwise.
        if len(n.call_args) != 2:
            raise NotImplementedError("DOT_PRODUCT expects two operands")
        # Section aliases have no descriptor: resolve them before reading dtypes.
        for arg_i, src in enumerate(effective_args):
            effective_args[arg_i], arg_subsets[arg_i] = _slab_operand(builder, ctx, src, arg_subsets[arg_i])
        # The sum runs at the operand promotion kind, not the destination's: ``REAL(4) x REAL(8)`` accumulated in
        # float32 loses digits. BLAS Dot requires equal operand dtypes, so every other operand is staged.
        common_dtype = dot_promotion_dtype([ctx.sdfg.arrays[src].dtype for src in effective_args])
        for arg_i, src in enumerate(effective_args):
            if ctx.sdfg.arrays[src].dtype == common_dtype:
                continue
            effective_args[arg_i] = _convert_operand(builder, ctx, state, src, arg_subsets[arg_i], common_dtype)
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
        # Dot and MatMul squeeze their memlets, the other nodes count every dimension
        if alias != src and spec.node_cls not in ("Dot", "MatMul"):
            _read_without_fixed_dims(builder, ctx, state, alias, src, sub, node, conn)
            continue
        in_memlet = Memlet(f"{src}[{sub}]") if sub else Memlet.from_array(src, src_desc)
        state.add_edge(acc(builder, state, src), None, node, conn, in_memlet)

    # Element-designate dest (res1(1) = dot_product(...)): narrow the output memlet to one
    # element -- a whole-array memlet would fail validation for scalar-output libcalls.
    write_acc = next((ac for ac in n.accesses if ac.is_write), None)
    if target_subset:
        dst_memlet = Memlet(f"{n.target}[{target_subset}]")
    elif write_acc is not None:
        from dace_fortran.builder.access import build_memlet_index

        ix = build_memlet_index(builder, n.target, write_acc, ctx.iter_map)
        dst_memlet = Memlet(f"{n.target}[{ix}]")
    else:
        dst_memlet = Memlet.from_array(n.target, tgt_desc)
    if spec.node_cls == "MatMul":
        _conform_vectors_to_matrix(state, node, dst_memlet)
    if common_dtype is None or common_dtype == tgt_desc.dtype:
        state.add_edge(node, out_conn, write_node(builder, state, n.target), None, dst_memlet)
        return
    # Convert to the destination's kind only after the sum, so feed the Dot through a transient.
    stage, _ = ctx.sdfg.add_scalar(f"{n.target}_dot", common_dtype, transient=True, find_new_name=True)
    state.add_edge(node, out_conn, write_node(builder, state, stage), None, whole_memlet(ctx, stage))
    # The tasklet's ``_out = _in`` is the Fortran assignment's kind conversion.
    convert = state.add_tasklet(f"convert_{stage}", {"_in"}, {"_out"}, "_out = _in")
    state.add_edge(acc(builder, state, stage), None, convert, "_in", whole_memlet(ctx, stage))
    state.add_edge(convert, "_out", write_node(builder, state, n.target), None, dst_memlet)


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
    """Pick the data name an ``MPI_Comm_rank`` / ``_size`` result writes into.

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


def bind_query_symbol(builder: SDFGBuilder, ctx: Ctx, region: ControlFlowRegion, backing: str, sym: str | None) -> None:
    """Assign a promoted query symbol from the transient the library node wrote.

    A no-op unless :func:`query_target` had to redirect the write.
    """
    if sym is None:
        return
    nxt = region.add_state(f"post_mpi_query_{builder.nid()}")
    region.add_edge(ctx.cur, nxt, InterstateEdge(assignments={sym: f"{backing}[0]"}))
    ctx.cur = nxt


def emit_mpi(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Lower an MPI call in states of its own: :func:`emit_mpi_op` opens fresh ones, and the statement after the call
    starts another, so no other statement shares an MPI state before simplification.  After it, the
    ``__mpi_order`` token and the wait's buffer connectors carry the ordering."""
    from dace.sdfg.state import SDFGState

    known = set(region.nodes())
    emit_mpi_op(builder, ctx, n, region)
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
        seed = state.add_tasklet("_mpi_order_init", {}, cast(Any, {"_o": dace.int32}), "_o = 0")
        src = state.add_access(MPI_TOKEN)
        state.add_edge(seed, "_o", src, None, Memlet(f"{MPI_TOKEN}[0]"))
    for node in comm_nodes:
        node.add_in_connector("_mpi_order_in", ptr)
        node.add_out_connector("_mpi_order_out", ptr)
        state.add_edge(src, None, node, "_mpi_order_in", Memlet(f"{MPI_TOKEN}[0]"))
        src = state.add_access(MPI_TOKEN)
        state.add_edge(node, "_mpi_order_out", src, None, Memlet(f"{MPI_TOKEN}[0]"))


def emit_mpi_op(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Lower a recognised Fortran MPI point-to-point call
    (``kind == 'mpicall'``) to a ``dace.libraries.comm`` library node.

    ``n.callee`` / ``n.call_args``:

    * ``mpi_send`` / ``mpi_recv``  -- ``[buffer, partner, tag]``
    * ``mpi_isend`` / ``mpi_irecv`` -- ``[buffer, partner, tag, request]``
    * ``mpi_wait``                 -- ``[request]``
    * ``mpi_waitall``              -- ``[requests]`` (array of requests; count derived)

    ``partner`` is the dest rank for (i)send, the source rank for
    (i)recv.  count is implicit in the buffer memlet, the MPI datatype
    is derived from the buffer descriptor.  The communicator is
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
    from dace.libraries.comm.environments.mpi import MPI as MpiEnvironment
    from dace.libraries.comm.utils import is_access_contiguous

    # Fresh successor state per MPI call -> interstate-edge ordering.  It always gets an in-edge, which binds the
    # runtime counts and offsets the call's memlets use (``bind_symbol``).
    if ctx.cur is None:
        ctx.new_state(builder, region)
    ctx.new_state(builder, region)
    state = ctx.cur

    # Bridge-recovered request slot / Waitall count / element-actual start and count.
    _opts = dict(n.options) if n.options else {}
    mpi_env = {cast(Any, MpiEnvironment).full_class_path()}

    def req_memlet(req: str, slot: str = "1") -> Memlet:
        """The Fortran ``INTEGER`` request handle ``req``, or element ``req(slot)`` of a request array."""
        if isinstance(ctx.sdfg.arrays[req], dace.data.Scalar):
            return Memlet(data=req, subset="0")
        return Memlet(f"{req}[({slot}) - 1]")

    def store_request(node: Node, req: str, slot: str) -> None:
        """Route ``node``'s ``_request`` into a one-element ``MPI_Request`` and store its Fortran handle in ``req``."""
        handle, _ = ctx.sdfg.add_array(
            f"__mpireq_{builder.nid()}", [1], dace.dtypes.opaque("MPI_Request"), transient=True, find_new_name=True
        )
        h = state.add_access(handle)
        state.add_edge(node, "_request", h, None, Memlet(f"{handle}[0]"))
        c2f = state.add_tasklet(
            f"_mpi_req_c2f_{builder.nid()}",
            {"_r": dace.dtypes.opaque("MPI_Request")},
            {"_f": ctx.sdfg.arrays[req].dtype},
            "_f = MPI_Request_c2f(_r);",
            language=dace.dtypes.Language.CPP,
        )
        c2f.environments = set(mpi_env)
        state.add_edge(h, None, c2f, "_r", Memlet(f"{handle}[0]"))
        state.add_edge(c2f, "_f", state.add_write(req), None, req_memlet(req, bind_symbol("__mpi_slot", slot)))

    def record_post(buffer: str, req: str) -> None:
        """Note that MPI owns ``buffer`` until a wait completes this call's request."""
        slot = f"({_opts.get('mpi_req_slot', '1')}) - 1"
        post = MpiPost(storage_names(builder, buffer)[-1], req, slot)
        if post not in builder.mpi_posts:
            builder.mpi_posts.append(post)

    def bind_symbol(prefix: str, expr: str, into: SDFGState | None = None) -> str:
        """``expr`` as a memlet bound: itself when an integer literal, else a symbol assigned on the edge into ``into``
        (default: this call's state), which may read data, as a memlet cannot."""
        value = dace.symbolic.pystr_to_symbolic(expr)
        if value.is_Integer:
            return str(int(cast(Any, value)))
        (edge,) = region.in_edges(state if into is None else into)
        bound = edge.data.assignments
        if expr in bound:
            return expr
        # An edge assigns all at once: a value that reads a symbol of this edge is written out in full.
        for other, written in bound.items():
            expr = re.sub(rf"\b{other}\b", f"({written})", expr)
        sym = f"{prefix}_{builder.nid()}"
        bound[sym] = expr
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
            state.add_edge(
                acc(builder, state, b), None, wait, f"_in_buffer{k}", Memlet.from_array(b, ctx.sdfg.arrays[b])
            )
        # All reads are wired first: a write of one view would order a read of the next behind the wait.
        for k, b in enumerate(held):
            state.add_edge(
                wait, f"_out_buffer{k}", write_node(builder, state, b), None, Memlet.from_array(b, ctx.sdfg.arrays[b])
            )

    def wait_on(req: str, first: str, count: str, posted_range: tuple[str, str]) -> None:
        """Wait on the ``count`` Fortran request handles ``req[first : first + count]`` with the comm library's
        ``Wait`` (one) or ``Waitall`` node, then reset them to ``MPI_REQUEST_NULL`` in a successor state."""
        from dace.libraries.comm.nodes.wait import Wait, Waitall

        dtype = ctx.sdfg.arrays[req].dtype
        scalar = isinstance(ctx.sdfg.arrays[req], dace.data.Scalar)
        handles = Memlet(data=req, subset="0") if scalar else Memlet(f"{req}[{first}:{first} + {count}]")
        staged, _ = ctx.sdfg.add_array(
            f"_mpireq_{req}",
            [dace.symbolic.pystr_to_symbolic(count)],
            dace.dtypes.opaque("MPI_Request"),
            transient=True,
            find_new_name=True,
            lifetime=dace.dtypes.AllocationLifetime.State,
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
        node = Wait(f"_mpi_wait_{builder.nid()}") if count == "1" else Waitall(f"_mpi_waitall_{builder.nid()}")
        node.in_connectors = {
            c: (dace.pointer(dace.dtypes.opaque("MPI_Request")) if c == "_request" else t)
            for c, t in node.in_connectors.items()
        }
        state.add_node(node)
        state.add_edge(staged_node, None, node, "_request", Memlet.from_array(staged, ctx.sdfg.arrays[staged]))
        # Every earlier post: the request flows through wrapper out-arguments and copies (ICON ``p_isend`` ->
        # ``p_request(i)``), so matching it is unreliable.
        hold_buffers(node, [post.buffer for post in builder.mpi_posts])
        builder.mpi_waits[node] = MpiWait(req, *posted_range, count != "1", tuple(builder.mpi_posts))
        if count == "1":
            # status ignored (MPI_STATUS_IGNORE) -> write-only scratch.
            for conn in ("_stat_tag", "_stat_source"):
                sname = f"_mpistat{conn}_{builder.nid()}"
                ctx.sdfg.add_array(sname, [1], dace.int32, transient=True)
                state.add_memlet_path(
                    node, acc(builder, state, sname), src_conn=conn, memlet=Memlet.simple(sname, "0:1", num_accesses=1)
                )
        # A completed request's Fortran handle is MPI_REQUEST_NULL, as MPI_Wait leaves it.
        done = ctx.new_state(builder, region)
        null = done.add_tasklet(
            f"_mpi_req_null_{builder.nid()}",
            {},
            {"_f": dace.pointer(dtype)},
            f"for (int __i = 0; __i < int({count}); ++__i) _f[__i] = MPI_Request_c2f(MPI_REQUEST_NULL);",
            language=dace.dtypes.Language.CPP,
        )
        null.environments = set(mpi_env)
        done.add_edge(null, "_f", done.add_write(req), None, copy.deepcopy(handles))

    # ``call_arg_subsets`` is parallel to ``call_args`` (same convention as
    # ``emit_libcall``): an empty entry marshals the whole array; a non-empty
    # DaCe-0-based subset (e.g. ``"3:7"`` for a Fortran ``buf(4:7)`` section, or
    # ``"0:4"`` for an explicit ``count=4``) marshals only that slice.  A sliced
    # / offset collective buffer then starts at the right element and the
    # library node derives the true ``count`` from the memlet
    # (``subset.size_exact()``) instead of collapsing onto element 0.  The
    # current bridge does not yet populate this for ``mpicall`` nodes (see
    # ``buildMpiCallNode``), so every entry is empty and the fallback preserves
    # the whole-array behaviour; honouring it here makes the emitter correct the
    # moment the bridge carries the count / section.
    _subsets = list(n.call_arg_subsets) if n.call_arg_subsets else []

    views: dict[str, str] = {}  # flattened view -> the buffer it views

    def require_count(count: Any, extent: Any, message: str) -> None:
        """Abort at run time, in a state before the call, unless ``count`` equals ``extent``."""
        before = region.add_state_before(state)
        condition = f"({dace.symbolic.symstr(count)}) != ({dace.symbolic.symstr(extent)})"
        code = f"if {condition}:\n    printf('{message}\\n')\n    fflush(0)\n    abort()\n"
        before.add_tasklet(f"_mpi_guard_{builder.nid()}", {}, {}, code).side_effects = True

    def buffer_memlet(name: str, idx: int, sub: str = "") -> tuple[str, Memlet]:
        """The container and memlet of buffer operand ``idx``, cut to the elements the call's count names.

        A count that equals the section or the whole buffer keeps that memlet. A shorter one of a rank-1 buffer cuts
        it. Elements that no subset expresses (a partial slab, a count only known at run time) go through a rank-1
        view of the buffer.
        """
        suffix = "" if idx == 0 else str(idx)
        sub = sub or (_subsets[idx] if idx < len(_subsets) else "")
        start = _opts.get("mpi_buf_start" + suffix)
        desc = ctx.sdfg.arrays[name]
        given = Memlet(f"{name}[{sub}]") if sub else Memlet.from_array(name, desc)
        count = _opts.get("mpi_count" + suffix)
        if count is None:
            return name, given
        if element := _opts.get("mpi_count_subset" + suffix):
            count = f"{count}[{element}]"
        if n.callee == "mpi_alltoall" or (n.callee == "mpi_gather" and idx == 1):
            count = f"({count}) * {comm_size()}"
        value = dace.symbolic.pystr_to_symbolic(count)
        if "[" in count or any(str(s) in ctx.sdfg.arrays for s in value.free_symbols):
            count = bind_symbol("__mpi_count", count)
            value = dace.symbolic.pystr_to_symbolic(count)

        def same(a, b) -> bool:
            return dace.symbolic.simplify(a - b) == 0

        if isinstance(desc, dace.data.Scalar):
            if value.is_Integer and value != 1:
                raise NotImplementedError(f"{n.callee}: count {count} of the scalar buffer {name}")
            return name, given
        shape, strides = desc.shape, desc.strides
        rank1 = len(shape) == 1 and shape[0] != 1
        if start:
            indices = [x.strip() for x in start.split(",")]
            starts = [dace.symbolic.pystr_to_symbolic(x) for x in indices]
            if len(starts) != len(shape):
                raise NotImplementedError(f"MPI buffer {name}: {len(starts)} indices for a rank-{len(shape)} array")
            slab = math.prod(shape[:-1])
            # An empty slab (ICON's single-precision fields of a double-precision exchange) divides nothing.
            if all(x == 0 for x in starts[:-1]) and (
                slab in (0, 1) or dace.symbolic.simplify(cast(Any, value) % slab) == 0
            ):
                return name, Memlet(f"{name}[{element_actual_subset(name, indices[-1], count)}]")
            offsets = [bind_symbol("__mpi_start", x) for x in indices]
        elif sub:
            subset = cast(Range, given.subset)
            if same(math.prod(subset.size()), value):
                return name, given
            if len(shape) == 1:
                begin, _, step = subset.ndrange()[0]
                return name, Memlet(f"{name}[{begin}:{begin} + ({count}) * ({step}):{step}]")
            if not is_access_contiguous(given, desc):
                extent = math.prod(subset.size())
                if cast(Any, dace.symbolic.simplify(cast(Any, extent) - value)).is_Number:
                    raise NotImplementedError(
                        f"{n.callee}: count {count} is not the size of the non-contiguous buffer {name}[{sub}]"
                    )
                # The buffer passed is the whole section, so another count cannot be honoured.
                require_count(value, extent, f"{n.callee}: the count of {name} is not the size of its section")
                return name, given
            offsets = subset.min_element()
        else:
            if same(math.prod(shape), value):
                return name, given
            if rank1:
                return name, Memlet(f"{name}[0:{count}]")
            offsets = ["0"] * len(shape)
        if any(not same(stride, math.prod(shape[:k])) for k, stride in enumerate(strides)):
            raise NotImplementedError(f"{n.callee}: count {count} of the buffer {name}, which is not column-major")
        offset = sum(
            (
                cast(Any, dace.symbolic.pystr_to_symbolic(str(o))) * stride
                for o, stride in zip(offsets, strides, strict=True)
            ),
            start=cast(Any, 0),
        )
        view, _ = ctx.sdfg.add_view(
            f"__mpi_flat_{builder.nid()}", [math.prod(shape)], desc.dtype, strides=[1], find_new_name=True
        )
        views[view] = name
        return view, Memlet(f"{view}[{offset}:{offset} + ({count})]")

    def copy_section(src: AccessNode, dst: AccessNode, section: Range, *, into_pack: bool) -> None:
        """Copy the elements of ``section`` element by element into (``into_pack``) or out of its pack temporary."""
        params = [f"__mpi_i{dim}" for dim in range(len(section.ranges))]
        packed = ", ".join(params)
        original = ", ".join(
            f"({begin}) + {param} * ({step})" for param, (begin, _, step) in zip(params, section.ranges, strict=True)
        )
        source, target = (original, packed) if into_pack else (packed, original)
        state.add_mapped_tasklet(
            f"_mpi_copy_{builder.nid()}",
            {param: f"0:{size}" for param, size in zip(params, section.size(), strict=True)},
            {"_in": Memlet(f"{src.data}[{source}]")},
            "_out = _in",
            {"_out": Memlet(f"{dst.data}[{target}]")},
            external_edges=True,
            input_nodes={cast(str, src.data): src},
            output_nodes={cast(str, dst.data): dst},
        )

    def read_buffer(name: str) -> Node:
        """Access node that reads the buffer operand ``name``."""
        if name not in views:
            return acc(builder, state, name)
        view, base = state.add_access(name), views[name]
        state.add_edge(acc(builder, state, base), None, view, "views", Memlet.from_array(base, ctx.sdfg.arrays[base]))
        return view

    def write_buffer(name: str) -> Node:
        """Access node that writes the buffer operand ``name``."""
        if name not in views:
            return write_node(builder, state, name)
        view, base = state.add_access(name), views[name]
        state.add_edge(
            view, "views", write_node(builder, state, base), None, Memlet.from_array(base, ctx.sdfg.arrays[base])
        )
        return view

    def comm_size() -> str:
        """A symbol holding the size of the call's communicator, queried in a state before the call."""
        if not nproc:
            from dace.libraries.comm.nodes.comm_size import CommSize

            scalar = ctx.sdfg.add_array(
                f"__mpi_nproc_{builder.nid()}", [1], dace.int32, transient=True, find_new_name=True
            )[0]
            before = region.add_state_before(state)
            query = CommSize(f"_mpi_nproc_{builder.nid()}")
            before.add_node(query)
            before.add_edge(query, "_size", before.add_write(scalar), None, Memlet(f"{scalar}[0]"))
            operands = 3 if n.callee == "mpi_gather" else 2
            _wire_user_comm(query, n.call_args[operands] if len(n.call_args) > operands else None, before)
            nproc.append(bind_symbol("__mpi_nproc", f"{scalar}[0]"))
        return nproc[0]

    nproc: list[str] = []

    def element_actual_subset(name: str, start: str, count: str) -> str:
        """The subset an element actual ``buf(i, j)`` passes by sequence association: ``count`` elements from that
        element on, for a start at the lower bound of every dimension but the last and a count of whole leading slabs.
        ``start`` is the 0-based index in the last dimension. Start and count may be runtime values, so they are bound to fresh symbols on the edge into this state."""
        shape = ctx.sdfg.arrays[name].shape
        start_sym = bind_symbol("__mpi_start", start)
        count_sym = bind_symbol("__mpi_count", count)
        slab = " * ".join(f"({d})" for d in shape[:-1]) or "1"
        leading = [f"0:{d}" for d in shape[:-1]]
        # Max: an empty slab (``ndim2tot = 0``) has count 0, and int_ceil(0, 0) would be NaN.
        return ", ".join([*leading, f"{start_sym}:{start_sym} + int_ceil({count_sym}, Max(1, {slab}))"])

    def element_subset(sub: str, into: SDFGState | None = None) -> str:
        """The bridge's element subset ``sub`` as memlet bounds of the state ``into``."""
        return ", ".join(bind_symbol("__mpi_start", c.strip(), into) for c in sub.split(","))

    def operand_memlet(name: str, idx: int) -> Memlet:
        """Memlet of an integer operand (partner, tag, root, color, key): the one element the call names."""
        sub = _subsets[idx] if idx < len(_subsets) else ""
        if not sub:
            return Memlet.from_array(name, ctx.sdfg.arrays[name])
        return Memlet(f"{name}[{element_subset(sub)}]")

    def output_subset(query: QueryTarget, idx: int) -> str:
        """The element an integer result (rank, size, newcomm) goes to."""
        sub = _subsets[idx] if idx < len(_subsets) else ""
        return element_subset(sub) if sub and query.symbol is None else "0"

    def rank_operand(name: str) -> str:
        """A rank or tag a branch promoted to a symbol has no descriptor: stage it for the library node's connector."""
        if name in ctx.sdfg.arrays or name not in ctx.sdfg.symbols:
            return name
        staged, _ = ctx.sdfg.add_array(f"__{name}_stage", [1], dace.int32, transient=True, find_new_name=True)
        stage = state.add_tasklet(f"stage_{staged}", {}, {"_o_out": None}, f"_o_out = {name}")
        state.add_edge(stage, "_o_out", acc(builder, state, staged), None, Memlet(f"{staged}[0]"))
        return staged

    def _trailing_comm(operands: int) -> str | None:
        """The user communicator the bridge appends after the call's ``operands`` fixed arguments, or ``None`` for
        the default ``MPI_COMM_WORLD``."""
        return n.call_args[operands] if len(n.call_args) > operands else None

    def _wire_user_comm(node: Node, comm: str | None, target: SDFGState | None = None) -> None:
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
        where = state if target is None else target
        from dace.libraries.comm.nodes.comm_f2c import CommF2c

        sd = ctx.sdfg
        cname = f"__mpicomm_{builder.nid()}"
        sd.add_scalar(cname, dace.int64, transient=True)
        f2c = CommF2c(f"_mpi_commf2c_{builder.nid()}")
        where.add_node(f2c)
        element = element_subset(_opts["mpi_comm_subset"], where) if "mpi_comm_subset" in _opts else "0"
        where.add_edge(acc(builder, where, comm), None, f2c, "_fcomm", Memlet(data=comm, subset=element))
        cw = where.add_access(cname)
        where.add_edge(f2c, "_handle", cw, None, Memlet(data=cname, subset="0"))
        node.add_in_connector("_comm", dace.int64)
        where.add_edge(cw, None, node, "_comm", Memlet(data=cname, subset="0"))

    if datatype := _opts.get("mpi_datatype"):
        raise NotImplementedError(
            f"MPI {n.callee}: {datatype.upper()} is unsupported, a count is taken as elements of the buffer"
        )
    if "mpi_status" in _opts:
        raise NotImplementedError(
            f"MPI {n.callee}: the program reads the status {_opts['mpi_status']!r}, which this version does not set; "
            "pass MPI_STATUS_IGNORE or MPI_STATUSES_IGNORE"
        )

    def unpaired_reduce_op(opname: str) -> str:
        op = resolve_mpi_op(opname)
        if op in ("MPI_MAXLOC", "MPI_MINLOC"):
            raise NotImplementedError(f"MPI {n.callee}: {op} needs an MPI pair datatype, which is unsupported")
        return op

    node: LibraryNode  # each MPI branch below binds its own library-node class
    if n.callee == "mpi_wait":
        (req,) = n.call_args
        slot = _opts.get("mpi_req_slot", "1")
        wait_on(req, f"({bind_symbol('__mpi_slot', slot)}) - 1", "1", (f"({slot}) - 1", "1"))
        return

    if n.callee == "mpi_waitall":
        (req,) = n.call_args
        first = bind_symbol("__mpi_slot", _opts["mpi_req_first"])
        written = (_opts["mpi_req_first"], _opts["mpi_req_count"])
        wait_on(req, first, bind_symbol("__mpi_nreq", _opts["mpi_req_count"]), written)
        return

    if n.callee == "mpi_alltoall":
        # ``call_args``: [sendbuf, recvbuf] + optional comm.  The Alltoall
        # library node has fixed ``_inbuffer`` / ``_outbuffer`` connectors
        # and derives the count from the buffer memlets.
        from dace.libraries.comm.nodes.alltoall import Alltoall

        sendbuf = n.call_args[0]
        recvbuf = n.call_args[1]
        node = Alltoall(f"_mpi_alltoall_{builder.nid()}")
        state.add_node(node)
        send, send_memlet = buffer_memlet(sendbuf, 0)
        state.add_edge(read_buffer(send), None, node, "_inbuffer", send_memlet)
        recv, recv_memlet = buffer_memlet(recvbuf, 1)
        state.add_edge(node, "_outbuffer", write_buffer(recv), None, recv_memlet)
        # Thread the trailing user communicator (a non-default ``comm`` the
        # bridge appended at ``call_args[2]``); default ``MPI_COMM_WORLD`` runs
        # on the node's implicit world comm.
        _wire_user_comm(node, _trailing_comm(operands=2))
        return

    if n.callee == "mpi_barrier":
        # ``call_args``: [] or [comm].  Pure synchronisation, no data buffers --
        # the node carries side effects so it is not pruned.
        from dace.libraries.comm.nodes.barrier import Barrier

        node = Barrier(f"_mpi_barrier_{builder.nid()}")
        state.add_node(node)
        _wire_user_comm(node, n.call_args[0] if n.call_args else None)
        return

    if n.callee == "mpi_allreduce":
        # ``call_args``: [sendbuf, recvbuf, op] + optional comm.  ``op`` is the
        # Fortran reduction-op handle name (``mpi_sum`` / ``mpi_prod`` /
        # ``mpi_maxloc`` / ...); ``resolve_mpi_op`` maps it to the exact
        # ``MPI_Op`` and raises on an unrecognised / identity-lost op instead of
        # silently reducing with ``MPI_SUM``.
        from dace.libraries.comm.nodes.allreduce import Allreduce

        sendbuf, recvbuf, opname = n.call_args[0], n.call_args[1], n.call_args[2]
        op = unpaired_reduce_op(opname)
        node = Allreduce(f"_mpi_allreduce_{builder.nid()}", op=op)
        state.add_node(node)
        send, send_memlet = buffer_memlet(sendbuf, 0)
        state.add_edge(read_buffer(send), None, node, "_inbuffer", send_memlet)
        recv, recv_memlet = buffer_memlet(recvbuf, 1)
        state.add_edge(node, "_outbuffer", write_buffer(recv), None, recv_memlet)
        _wire_user_comm(node, _trailing_comm(operands=3))
        return

    if n.callee == "mpi_bcast":
        # ``call_args``: [buffer, root] + optional comm.  Broadcast in place
        # (the same buffer is read on root and written on the others).
        from dace.libraries.comm.nodes.bcast import Bcast

        buffer, root = n.call_args[0], rank_operand(n.call_args[1])
        node = Bcast(f"_mpi_bcast_{builder.nid()}")
        state.add_node(node)
        data, memlet = buffer_memlet(buffer, 0)
        state.add_edge(read_buffer(data), None, node, "_inbuffer", copy.deepcopy(memlet))
        state.add_edge(acc(builder, state, root), None, node, "_root", operand_memlet(root, 1))
        state.add_edge(node, "_outbuffer", write_buffer(data), None, memlet)
        _wire_user_comm(node, _trailing_comm(operands=2))
        return

    if n.callee == "mpi_comm_rank":
        # ``call_args``: [rank] + optional comm.  Query-only: writes this
        # process's rank to the Fortran integer scalar via ``_rank`` (no data
        # inputs -- the communicator threads in through ``_comm``).
        from dace.libraries.comm.nodes.comm_rank import CommRank

        query = query_target(builder, ctx, n.call_args[0])
        node = CommRank(f"_mpi_comm_rank_{builder.nid()}")
        state.add_node(node)
        element = Memlet(data=query.data, subset=output_subset(query, 0))
        state.add_memlet_path(node, acc(builder, state, query.data), src_conn="_rank", memlet=element)
        _wire_user_comm(node, _trailing_comm(operands=1))
        bind_query_symbol(builder, ctx, region, query.data, query.symbol)
        return

    if n.callee == "mpi_comm_size":
        # ``call_args``: [size] + optional comm.  Query-only: writes the
        # communicator's rank count to the Fortran integer scalar via ``_size``.
        from dace.libraries.comm.nodes.comm_size import CommSize

        query = query_target(builder, ctx, n.call_args[0])
        node = CommSize(f"_mpi_comm_size_{builder.nid()}")
        state.add_node(node)
        element = Memlet(data=query.data, subset=output_subset(query, 0))
        state.add_memlet_path(node, acc(builder, state, query.data), src_conn="_size", memlet=element)
        _wire_user_comm(node, _trailing_comm(operands=1))
        bind_query_symbol(builder, ctx, region, query.data, query.symbol)
        return

    if n.callee == "mpi_comm_split":
        # ``call_args``: [color, key, newcomm] + optional comm.  CommSplit writes a C handle, converted back to the
        # Fortran integer that later calls pass through ``_wire_user_comm``.
        from dace.libraries.comm.nodes.comm_split import CommSplit

        color, key, newcomm = rank_operand(n.call_args[0]), rank_operand(n.call_args[1]), n.call_args[2]
        node = CommSplit(f"_mpi_comm_split_{builder.nid()}")
        state.add_node(node)
        state.add_edge(acc(builder, state, color), None, node, "_color", operand_memlet(color, 0))
        state.add_edge(acc(builder, state, key), None, node, "_key", operand_memlet(key, 1))
        cname = f"__newcomm_{newcomm}_{builder.nid()}"
        ctx.sdfg.add_scalar(cname, dace.int64, transient=True)
        state.add_edge(node, "_newcomm", state.add_write(cname), None, Memlet(data=cname, subset="0"))
        _wire_user_comm(node, _trailing_comm(operands=3))
        query = query_target(builder, ctx, newcomm)
        element = Memlet(data=query.data, subset=output_subset(query, 2))
        converted = ctx.new_state(builder, region)
        c2f = converted.add_tasklet(
            f"_mpi_comm_c2f_{builder.nid()}",
            cast(Any, {"_c": dace.int64}),
            {"_f": ctx.sdfg.arrays[query.data].dtype},
            "_f = MPI_Comm_c2f((MPI_Comm)_c);",
            language=dace.dtypes.Language.CPP,
        )
        c2f.environments = set(mpi_env)
        converted.add_edge(converted.add_read(cname), None, c2f, "_c", Memlet(data=cname, subset="0"))
        converted.add_edge(c2f, "_f", converted.add_write(query.data), None, element)
        bind_query_symbol(builder, ctx, region, query.data, query.symbol)
        return

    if n.callee == "mpi_abort":
        # ``call_args``: [errorcode] + optional comm.  Side-effecting terminate;
        # no data outputs.  A literal errorcode (``mpi_abort(0, 1, ierr)``) has
        # no name -> the bridge stashed its value in ``mpi_errorcode`` and the
        # emitter materialises a scalar to feed ``_errorcode``.
        from dace.libraries.comm.nodes.abort import Abort

        errorcode = n.call_args[0]
        node = Abort(f"_mpi_abort_{builder.nid()}")
        state.add_node(node)
        lit = _opts.get("mpi_errorcode", "")
        if errorcode and not lit:
            state.add_edge(
                state.add_read(errorcode),
                None,
                node,
                "_errorcode",
                operand_memlet(errorcode, 0),
            )
        else:
            ename = f"_mpi_abort_code_{builder.nid()}"
            ctx.sdfg.add_scalar(ename, dace.int32, transient=True)
            seed = state.add_tasklet(f"_mpi_abort_code_t_{builder.nid()}", {}, {"_c": None}, f"_c = {lit or 1}")
            ew = acc(builder, state, ename)
            state.add_edge(seed, "_c", ew, None, Memlet(f"{ename}[0]"))
            state.add_edge(ew, None, node, "_errorcode", Memlet(f"{ename}[0]"))
        _wire_user_comm(node, _trailing_comm(operands=1))
        return

    if n.callee == "mpi_gatherv":
        # ``call_args``: [sendbuf, recvbuf, recvcounts, displs, root] + optional
        # comm.  Variable-count gather to ``root``: each rank contributes
        # ``recvcounts[rank]`` elements landing at ``displs[rank]`` in the root's
        # ``recvbuf``.  Counts / displs are whole int32 arrays.
        from dace.libraries.comm.nodes.gatherv import Gatherv

        sendbuf, recvbuf, recvcounts, displs, root = n.call_args[:5]
        node = Gatherv(f"_mpi_gatherv_{builder.nid()}")
        state.add_node(node)
        send, send_memlet = buffer_memlet(sendbuf, 0)
        state.add_edge(read_buffer(send), None, node, "_inbuffer", send_memlet)
        state.add_edge(
            acc(builder, state, recvcounts),
            None,
            node,
            "_recvcounts",
            Memlet.from_array(recvcounts, ctx.sdfg.arrays[recvcounts]),
        )
        state.add_edge(
            acc(builder, state, displs), None, node, "_displs", Memlet.from_array(displs, ctx.sdfg.arrays[displs])
        )
        state.add_edge(state.add_read(root), None, node, "_root", operand_memlet(root, 4))
        recv, recv_memlet = buffer_memlet(recvbuf, 1)
        state.add_edge(node, "_outbuffer", write_buffer(recv), None, recv_memlet)
        _wire_user_comm(node, _trailing_comm(operands=5))
        return

    if n.callee == "mpi_gather":
        # ``call_args``: [sendbuf, recvbuf, root] + optional comm.  Fixed-count
        # gather to ``root``; the node derives the per-rank count from the
        # buffers.
        from dace.libraries.comm.nodes.gather import Gather

        sendbuf, recvbuf, root = n.call_args[:3]
        node = Gather(f"_mpi_gather_{builder.nid()}")
        state.add_node(node)
        send, send_memlet = buffer_memlet(sendbuf, 0)
        state.add_edge(read_buffer(send), None, node, "_inbuffer", send_memlet)
        state.add_edge(state.add_read(root), None, node, "_root", operand_memlet(root, 2))
        recv, recv_memlet = buffer_memlet(recvbuf, 1)
        state.add_edge(node, "_outbuffer", write_buffer(recv), None, recv_memlet)
        _wire_user_comm(node, _trailing_comm(operands=3))
        return

    if n.callee == "mpi_reduce":
        # ``call_args``: [sendbuf, recvbuf, op, root] + optional comm.  Reduce to
        # ``root`` only (cf. allreduce's all-ranks result); ``op`` maps through
        # the exact ``resolve_mpi_op`` (raises on an identity-lost handle).
        from dace.libraries.comm.nodes.reduce import Reduce

        sendbuf, recvbuf, opname, root = n.call_args[:4]
        root = rank_operand(root)
        op = unpaired_reduce_op(opname)
        node = Reduce(f"_mpi_reduce_{builder.nid()}", op=op)
        state.add_node(node)
        send, send_memlet = buffer_memlet(sendbuf, 0)
        state.add_edge(read_buffer(send), None, node, "_inbuffer", send_memlet)
        state.add_edge(acc(builder, state, root), None, node, "_root", operand_memlet(root, 3))
        recv, recv_memlet = buffer_memlet(recvbuf, 1)
        state.add_edge(node, "_outbuffer", write_buffer(recv), None, recv_memlet)
        _wire_user_comm(node, _trailing_comm(operands=4))
        return

    buffer, partner, tag = n.call_args[0], rank_operand(n.call_args[1]), rank_operand(n.call_args[2])
    # An inlined dummy bound to a trivial section (``sbuf(:, k)``) has no descriptor: a whole-buffer use is its
    # source slab.
    slab = section_alias_slab(builder, ctx, buffer)
    if slab is not None:
        if (n.call_arg_subsets and n.call_arg_subsets[0]) or "mpi_buf_start" in _opts:
            raise NotImplementedError(f"indexed use of the section-alias dummy {buffer!r} as an MPI buffer")
        buffer = slab[0]
    # An indexed partner or tag (``neighbors(i)``) takes its element subset from ``call_arg_subsets``.
    partner_memlet = operand_memlet(partner, 1)
    tag_memlet = operand_memlet(tag, 2)
    data, buf_memlet = buffer_memlet(buffer, 0, slab[1] if slab is not None else "")
    bdesc = ctx.sdfg.arrays[data]
    # Fortran copy-in/copy-out: a non-contiguous section goes through a contiguous temporary,
    # so DaCe never needs an MPI derived datatype (MPI_Type_vector).
    empty = (cast(Range, buf_memlet.subset).num_elements_exact() == 0) == True  # noqa: E712 (symbolic comparison)
    if isinstance(bdesc, dace.data.Array) and empty:
        # Plain DaCe calls no empty subset contiguous and builds an MPI vector type from 0/0.  The message still has
        # to be posted, so its count is 0 only at run time: no pass folds a C++ tasklet of two statements.
        data = ctx.sdfg.add_array(f"__mpi_empty_{builder.nid()}", [1], bdesc.dtype, transient=True, find_new_name=True)[
            0
        ]
        bdesc = ctx.sdfg.arrays[data]
        zero = ctx.sdfg.add_array(f"__mpi_zero_{builder.nid()}", [1], dace.int32, transient=True, find_new_name=True)[0]
        before = region.add_state_before(state)
        tasklet = before.add_tasklet(f"set_{zero}", {}, {"_o"}, "int zero = 0; _o = zero;", language=dace.Language.CPP)
        before.add_edge(tasklet, "_o", before.add_write(zero), None, Memlet(f"{zero}[0]"))
        buf_memlet = Memlet(f"{data}[0:{bind_symbol('__mpi_zero', f'{zero}[0]')}]")

    contiguous = not isinstance(bdesc, dace.data.Array) or is_access_contiguous(buf_memlet, bdesc)
    dest, section = data, buf_memlet.subset
    reverse = False
    full: str | None = None  # whole range of the pack temporary of a non-contiguous buffer
    if not contiguous:
        if n.callee in ("mpi_isend", "mpi_irecv"):
            raise NotImplementedError(
                f"{n.callee} on non-contiguous buffer {data}[{section}]: the copy-in/copy-out temporary "
                "is freed before the request completes (Fortran passes such a temporary; MPI-3 needs "
                "MPI_SUBARRAYS_SUPPORTED for it)"
            )
        sizes = cast(Range, section).size()
        data = ctx.sdfg.add_array(
            f"__mpi_pack_{builder.nid()}",
            sizes,
            bdesc.dtype,
            transient=True,
            find_new_name=True,
            strides=[math.prod(sizes[:k]) for k in range(len(sizes))],  # column-major: Fortran order
        )[0]
        bdesc = ctx.sdfg.arrays[data]
        full = ", ".join(f"0:{s}" for s in sizes)
        buf_memlet = Memlet.from_array(data, bdesc)
        # A copy memlet counts the elements of a negative stride wrongly: such a section is copied by a map.
        reverse = any((cast(Any, step) < 0) == True for _, _, step in cast(Range, section).ranges)  # noqa: E712 (symbolic comparison)
        if n.callee == "mpi_send":
            if reverse:
                copy_section(acc(builder, state, dest), acc(builder, state, data), cast(Range, section), into_pack=True)
            else:
                state.add_edge(
                    acc(builder, state, dest),
                    None,
                    acc(builder, state, data),
                    None,
                    Memlet(data=dest, subset=section, other_subset=full),
                )
    bptr = dace.pointer(bdesc.dtype)

    # Optional trailing user communicator (the C++ bridge appends it only
    # when non-default; default ``MPI_COMM_WORLD`` adds nothing).  Base
    # ``call_args`` length is 3 for send/recv, 4 for isend/irecv (the
    # request); one extra entry is the comm.
    _comm_base = 4 if n.callee in ("mpi_isend", "mpi_irecv") else 3
    comm = n.call_args[_comm_base] if len(n.call_args) > _comm_base else None

    def _wire_grid(node: Node) -> None:
        """Wire the optional user communicator into the point-to-point node via a
        ``_comm`` connector (the integer handle ``CommF2c`` derives from the Fortran
        handle); shares ``_wire_user_comm`` with the collectives.  No-op for the
        default ``MPI_COMM_WORLD`` (``comm`` is ``None``)."""
        _wire_user_comm(node, comm)

    if n.callee == "mpi_send":
        from dace.libraries.comm.nodes.send import Send

        node = Send(f"_mpi_send_{builder.nid()}")
        node.in_connectors = {c: (bptr if c == "_buffer" else t) for c, t in node.in_connectors.items()}
        state.add_node(node)
        state.add_memlet_path(read_buffer(data), node, dst_conn="_buffer", memlet=buf_memlet)
        state.add_memlet_path(acc(builder, state, partner), node, dst_conn="_dest", memlet=partner_memlet)
        state.add_memlet_path(acc(builder, state, tag), node, dst_conn="_tag", memlet=tag_memlet)
        _wire_grid(node)
    elif n.callee == "mpi_recv":
        from dace.libraries.comm.nodes.recv import Recv

        node = Recv(f"_mpi_recv_{builder.nid()}")
        node.out_connectors = {c: (bptr if c == "_buffer" else t) for c, t in node.out_connectors.items()}
        state.add_node(node)
        state.add_memlet_path(acc(builder, state, partner), node, dst_conn="_src", memlet=partner_memlet)
        state.add_memlet_path(acc(builder, state, tag), node, dst_conn="_tag", memlet=tag_memlet)
        state.add_memlet_path(node, write_buffer(data), src_conn="_buffer", memlet=buf_memlet)
        _wire_grid(node)
    elif n.callee == "mpi_isend":
        from dace.libraries.comm.nodes.isend import Isend

        node = Isend(f"_mpi_isend_{builder.nid()}")
        node.in_connectors = {c: (bptr if c == "_buffer" else t) for c, t in node.in_connectors.items()}
        node.out_connectors = {
            c: (dace.pointer(dace.dtypes.opaque("MPI_Request")) if c == "_request" else t)
            for c, t in node.out_connectors.items()
        }
        state.add_node(node)
        state.add_memlet_path(read_buffer(data), node, dst_conn="_buffer", memlet=buf_memlet)
        state.add_memlet_path(acc(builder, state, partner), node, dst_conn="_dest", memlet=partner_memlet)
        state.add_memlet_path(acc(builder, state, tag), node, dst_conn="_tag", memlet=tag_memlet)
        store_request(node, n.call_args[3], _opts.get("mpi_req_slot", "1"))
        record_post(views.get(data, data), n.call_args[3])
        _wire_grid(node)
    elif n.callee == "mpi_irecv":
        from dace.libraries.comm.nodes.irecv import Irecv

        node = Irecv(f"_mpi_irecv_{builder.nid()}")
        node.out_connectors = {
            c: (bptr if c == "_buffer" else dace.pointer(dace.dtypes.opaque("MPI_Request")) if c == "_request" else t)
            for c, t in node.out_connectors.items()
        }
        state.add_node(node)
        state.add_memlet_path(acc(builder, state, partner), node, dst_conn="_src", memlet=partner_memlet)
        state.add_memlet_path(acc(builder, state, tag), node, dst_conn="_tag", memlet=tag_memlet)
        state.add_memlet_path(node, write_buffer(data), src_conn="_buffer", memlet=buf_memlet)
        store_request(node, n.call_args[3], _opts.get("mpi_req_slot", "1"))
        record_post(views.get(data, data), n.call_args[3])
        _wire_grid(node)
    else:
        raise NotImplementedError(f"MPI op {n.callee!r} not supported")
    if full is not None and n.callee == "mpi_recv":
        if reverse:
            copy_section(
                acc(builder, state, data), cast("AccessNode", write_buffer(dest)), cast(Range, section), into_pack=False
            )
        else:
            state.add_edge(
                acc(builder, state, data),
                None,
                write_buffer(dest),
                None,
                Memlet(data=data, subset=full, other_subset=section),
            )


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


def emit_blas(builder: SDFGBuilder, ctx: Ctx, n: NodeLike, region: ControlFlowRegion) -> None:
    """Lower a recognised Fortran BLAS call (``kind == 'blascall'``) to a
    :mod:`dace.libraries.blas` library node.

    Currently supported routines (real32 / real64; complex twins out of
    scope for the first wave), plus ``getrf`` / ``potrf`` through :func:`emit_lapack`:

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
        ctx.sdfg.add_symbol(name, dace.float64)
        return _ds.symbol(name)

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
        outer = {array: Memlet.from_array(array, ctx.sdfg.arrays[array]) for array in (op.name, name)}
        value = "std::conj(_in)" if conjugate else "_in"
        if scale is not None and scale.startswith("complex("):
            value = f"decltype(_in){scale[len('complex') :]} * {value}"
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

    def _wire_whole(node: LibraryNode, inputs: Sequence[tuple[str, str]], out_conn: str, output: str) -> None:
        for name, conn in inputs:
            state.add_edge(state.add_read(name), None, node, conn, whole_memlet(ctx, name))
        state.add_edge(node, out_conn, state.add_write(output), None, whole_memlet(ctx, output))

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
    extent_only_leaves = _value_record_companion_names(builder)
    # Per-``logical_terms``-position record for ``kind=ARRAY`` args
    # whose connected SDFG array carries a symbolic shape; consumed by
    # the body / decl-types builders when ``sig.dynamic_extents_abi`` is
    # true so each such pointer arg gets one ``int`` extent per dim
    # prepended (the C ABI :func:`emit_bind_c_shim` exports).  Maps the
    # logical-term position to ``(shape_tuple,)``.
    array_shape_at_term: dict = {}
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
                    # and the inner shim mints an ``_lb`` slot for it.  A
                    # value-record SoA leaf (``pnc_v1``) is a synthesised 1-based
                    # array: its offset folds to the constant 1, so it is NOT a
                    # free symbol and the inner shim emits no ``_lb`` slot for it.
                    # ``offset_<s>`` is transiently in ``sdfg.symbols`` for EVERY
                    # array before pruning, so the free-value test -- not mere
                    # symbol membership -- is the exact outer<->inner discriminator.
                    #
                    # Only a genuinely FREE offset (unknown caller bound, now the
                    # only sub-1 case since literal folding was removed for
                    # issue #26) forwards its ``_lb`` slot, via the free
                    # symbol the caller binds to the true lbound.  A
                    # value-record 1-based leaf (offset folds to constant
                    # ``1``) is extent-only.  Forwarding a folded literal
                    # here would reintroduce the silent wrong-bound bug:
                    # literals prove lbound <= N, never lbound == N.
                    for s in shape:
                        off = f"offset_{s}"
                        if off in builder.offset_values and not extent_only:
                            ov = builder.offset_values[off]
                            if ov is None:
                                call_args_c.append(f"(int)({off})")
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
            for k, (ct, nel, *_) in enumerate(mems)
        )
        body_lines.append(f"struct {{ {fields} }} {buf};")
        for k, (_ct, nel, slot_in, *_) in enumerate(mems):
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
        for k, (_ct, nel, _slot_in, slot_out, *_) in enumerate(mems):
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
                # member -- ``offset_<extent-sym>`` FREE (caller-supplied
                # true bound) -- and NOT a synthesised 1-based value-record
                # SoA field (offset folds to constant 1).  Same discriminator
                # as the body marshal, so the arg count matches the inner
                # shim's ``<flat>_lb<i>`` / ``<flat>_d<i>`` slot pair.
                for s in shape:
                    off = f"offset_{s}"
                    if off in builder.offset_values and not extent_only:
                        ov = builder.offset_values[off]
                        if ov is None:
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

    [target_subset] = symbolize_subset_indices(builder, ctx, region, [n.target_subset or ""])
    state = _state_for_whole_write(builder, ctx, region, n.target)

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
        state.add_edge(node, output_connector(cls), write_node(builder, state, n.target), None, out_memlet)
        return

    red = pin_sequential(state.add_reduce(n.reduce_wcr, None if src_subset else axes, identity_val))
    state.add_edge(input_node, None, red, None, input_memlet)
    state.add_edge(red, None, write_node(builder, state, n.target), None, out_memlet)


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
